use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

pub const BIN_COUNT: usize = 64;
pub const WORKGROUP_SIZE: u32 = 256;
pub const MAX_WEIGHT: u32 = u16::MAX as u32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Particle {
    pub bin: u32,
    pub weight: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Stats {
    pub counts: [u32; BIN_COUNT],
    pub sum_lo: [u32; BIN_COUNT],
    pub sum_hi: [u32; BIN_COUNT],
}

impl Stats {
    pub fn total_count(&self) -> u64 {
        self.counts.iter().map(|&count| u64::from(count)).sum()
    }

    pub fn sum(&self, bin: usize) -> u64 {
        u64::from(self.sum_lo[bin]) | (u64::from(self.sum_hi[bin]) << 32)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct NaiveStats {
    pub counts: [u32; BIN_COUNT],
    pub sum_bits: [u32; BIN_COUNT],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedStats {
    pub counts: [u32; BIN_COUNT],
    pub sums: [u64; BIN_COUNT],
}

impl ExpectedStats {
    pub fn total_count(&self) -> u64 {
        self.counts.iter().map(|&count| u64::from(count)).sum()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distribution {
    Spread,
    SingleBin,
}

pub fn generate_particles(
    count: u32,
    seed: u64,
    distribution: Distribution,
) -> Vec<Particle> {
    let mut state = seed;
    let mut particles = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let random = splitmix64(&mut state);
        let (bin, weight) = match distribution {
            Distribution::Spread => (
                (random % BIN_COUNT as u64) as u32,
                ((random >> 32) % (u64::from(MAX_WEIGHT) + 1)) as u32,
            ),
            Distribution::SingleBin => (0, MAX_WEIGHT),
        };
        particles.push(Particle { bin, weight });
    }
    particles
}

pub fn expected_stats(particles: &[Particle]) -> ExpectedStats {
    let mut counts = [0u32; BIN_COUNT];
    let mut sums = [0u64; BIN_COUNT];
    for particle in particles {
        assert!(particle.bin < BIN_COUNT as u32);
        assert!(particle.weight <= MAX_WEIGHT);
        counts[particle.bin as usize] += 1;
        sums[particle.bin as usize] += u64::from(particle.weight);
    }
    ExpectedStats { counts, sums }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

pub struct ParticleStats {
    pub adapter_info: wgpu::AdapterInfo,
    pub supports_timestamps: bool,
    pub particle_count: u32,
    pub workgroup_count: u32,
    device: wgpu::Device,
    queue: wgpu::Queue,
    particles: wgpu::Buffer,
    stats_output: wgpu::Buffer,
    naive_counts: wgpu::Buffer,
    naive_sums: wgpu::Buffer,
    readback: wgpu::Buffer,
    reduce_pipeline: wgpu::ComputePipeline,
    finalize_pipeline: wgpu::ComputePipeline,
    naive_pipeline: wgpu::ComputePipeline,
    reduce_bind_group: wgpu::BindGroup,
    finalize_bind_group: wgpu::BindGroup,
    naive_bind_group: wgpu::BindGroup,
}

impl ParticleStats {
    pub fn new(particles: &[Particle]) -> Option<Self> {
        assert!(!particles.is_empty());
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions::default(),
        ))
        .ok()?;

        let supports_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if supports_timestamps {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("particle statistics device"),
            required_features,
            required_limits: wgpu::Limits::downlevel_defaults(),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .ok()?;

        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let particle_count = particles.len() as u32;
        let workgroup_count = particle_count.div_ceil(WORKGROUP_SIZE);
        let partial_len = u64::from(workgroup_count) * BIN_COUNT as u64 * 4;
        let stats_len = BIN_COUNT as u64 * 4;

        let particles = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("particle input"),
            contents: bytemuck::cast_slice(particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let partial_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("partial counts"),
            size: partial_len,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let partial_sums = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("partial fixed-point sums"),
            size: partial_len,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let stats_output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("final statistics"),
            size: stats_len * 3,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let naive_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("naive counts"),
            size: stats_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let naive_sums = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("naive f32 sums"),
            size: stats_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("statistics readback"),
            size: stats_len * 3,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let reduce_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("deterministic reduce"),
            layout: None,
            module: &shader,
            entry_point: Some("reduce_particles"),
            compilation_options: Default::default(),
            cache: None,
        });
        let finalize_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("deterministic finalize"),
            layout: None,
            module: &shader,
            entry_point: Some("finalize_stats"),
            compilation_options: Default::default(),
            cache: None,
        });
        let naive_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("naive float atomics"),
            layout: None,
            module: &shader,
            entry_point: Some("naive_float_stats"),
            compilation_options: Default::default(),
            cache: None,
        });

        let reduce_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("deterministic reduce bind group"),
            layout: &reduce_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: partial_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: partial_sums.as_entire_binding(),
                },
            ],
        });
        let finalize_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("deterministic finalize bind group"),
            layout: &finalize_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: partial_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: partial_sums.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: stats_output.as_entire_binding(),
                },
            ],
        });
        let naive_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("naive bind group"),
            layout: &naive_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: particles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: naive_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: naive_sums.as_entire_binding(),
                },
            ],
        });

        Some(Self {
            adapter_info: adapter.get_info(),
            supports_timestamps,
            particle_count,
            workgroup_count,
            device,
            queue,
            particles,
            stats_output,
            naive_counts,
            naive_sums,
            readback,
            reduce_pipeline,
            finalize_pipeline,
            naive_pipeline,
            reduce_bind_group,
            finalize_bind_group,
            naive_bind_group,
        })
    }

    pub fn overwrite_particles(&self, particles: &[Particle]) {
        assert_eq!(particles.len(), self.particle_count as usize);
        self.queue
            .write_buffer(&self.particles, 0, bytemuck::cast_slice(particles));
    }

    pub fn run_deterministic(&self) -> Stats {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("deterministic statistics"),
            });
        self.encode_deterministic(&mut encoder, None);
        encoder.copy_buffer_to_buffer(
            &self.stats_output,
            0,
            &self.readback,
            0,
            BIN_COUNT as u64 * 12,
        );
        self.queue.submit(Some(encoder.finish()));

        let data = self.read_back(3);
        let mut stats = Stats::zeroed();
        stats.counts.copy_from_slice(bytemuck::cast_slice(&data[..BIN_COUNT * 4]));
        stats.sum_lo.copy_from_slice(bytemuck::cast_slice(
            &data[BIN_COUNT * 4..BIN_COUNT * 8],
        ));
        stats.sum_hi.copy_from_slice(bytemuck::cast_slice(
            &data[BIN_COUNT * 8..BIN_COUNT * 12],
        ));
        stats
    }

    pub fn run_naive(&self) -> NaiveStats {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("naive statistics"),
            });
        self.encode_naive(&mut encoder, None);
        self.encode_readback_naive(&mut encoder);
        self.queue.submit(Some(encoder.finish()));

        let data = self.read_back(2);
        let mut stats = NaiveStats::zeroed();
        stats.counts.copy_from_slice(bytemuck::cast_slice(&data[..BIN_COUNT * 4]));
        stats.sum_bits.copy_from_slice(bytemuck::cast_slice(
            &data[BIN_COUNT * 4..BIN_COUNT * 8],
        ));
        stats
    }

    pub(crate) fn encode_deterministic(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        let reduce_timestamp_writes = timestamps.map(|(query_set, begin, _)| {
            wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(begin),
                end_of_pass_write_index: None,
            }
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("deterministic reduce pass"),
                timestamp_writes: reduce_timestamp_writes,
            });
            pass.set_pipeline(&self.reduce_pipeline);
            pass.set_bind_group(0, &self.reduce_bind_group, &[]);
            pass.dispatch_workgroups(self.workgroup_count, 1, 1);
        }

        let finalize_timestamp_writes = timestamps.map(|(query_set, _, end)| {
            wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(end),
            }
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("deterministic finalize pass"),
            timestamp_writes: finalize_timestamp_writes,
        });
        pass.set_pipeline(&self.finalize_pipeline);
        pass.set_bind_group(0, &self.finalize_bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub(crate) fn encode_naive(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        timestamps: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        encoder.clear_buffer(&self.naive_counts, 0, None);
        encoder.clear_buffer(&self.naive_sums, 0, None);
        let timestamp_writes = timestamps.map(|(query_set, begin, end)| {
            wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(begin),
                end_of_pass_write_index: Some(end),
            }
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("naive statistics pass"),
            timestamp_writes,
        });
        pass.set_pipeline(&self.naive_pipeline);
        pass.set_bind_group(0, &self.naive_bind_group, &[]);
        pass.dispatch_workgroups(self.workgroup_count, 1, 1);
    }

    fn encode_readback_naive(&self, encoder: &mut wgpu::CommandEncoder) {
        let len = BIN_COUNT as u64 * 4;
        encoder.copy_buffer_to_buffer(&self.naive_counts, 0, &self.readback, 0, len);
        encoder.copy_buffer_to_buffer(&self.naive_sums, 0, &self.readback, len, len);
    }

    fn read_back(&self, words: usize) -> Vec<u8> {
        let len = BIN_COUNT as u64 * 4 * words as u64;
        let slice = self.readback.slice(..len);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = slice.get_mapped_range().unwrap().to_vec();
        self.readback.unmap();
        data
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub(crate) fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

impl NaiveStats {
    pub fn total_count(&self) -> u64 {
        self.counts.iter().map(|&count| u64::from(count)).sum()
    }

    pub fn sum_bits(&self) -> [u32; BIN_COUNT] {
        self.sum_bits
    }

    pub fn sums(&self) -> [f32; BIN_COUNT] {
        self.sum_bits.map(f32::from_bits)
    }
}

pub fn reconstruct_stats(data: &[u8]) -> Stats {
    assert_eq!(data.len(), BIN_COUNT * 12);
    let mut stats = Stats::zeroed();
    stats.counts.copy_from_slice(bytemuck::cast_slice(&data[..BIN_COUNT * 4]));
    stats.sum_lo.copy_from_slice(bytemuck::cast_slice(&data[BIN_COUNT * 4..BIN_COUNT * 8]));
    stats.sum_hi.copy_from_slice(bytemuck::cast_slice(&data[BIN_COUNT * 8..BIN_COUNT * 12]));
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_bin_reference_exceeds_u32() {
        let particles = generate_particles(1_000_000, 0x5eed, Distribution::SingleBin);
        let expected = expected_stats(&particles);
        assert_eq!(expected.counts[0], 1_000_000);
        assert!(expected.sums[0] > u64::from(u32::MAX));
    }

    #[test]
    fn spread_reference_counts_every_particle() {
        let particles = generate_particles(1_000_000, 0x5eed, Distribution::Spread);
        let expected = expected_stats(&particles);
        assert_eq!(expected.total_count(), 1_000_000);
        assert_eq!(expected.counts.iter().sum::<u32>(), 1_000_000);
    }
}
