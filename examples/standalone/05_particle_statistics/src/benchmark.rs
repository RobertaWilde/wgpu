use std::time::Instant;

use crate::stats::{BIN_COUNT, ParticleStats};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Baseline,
    Deterministic,
}

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub baseline_ns: f64,
    pub deterministic_ns: f64,
    pub iterations: u32,
    pub measured_with_timestamps: bool,
}

impl BenchmarkReport {
    pub fn ratio(&self) -> f64 {
        self.deterministic_ns / self.baseline_ns
    }

    pub fn passes_budget(&self) -> bool {
        self.ratio() <= 1.1
    }
}

pub fn benchmark(stats: &ParticleStats, iterations: u32) -> BenchmarkReport {
    let iterations = iterations.max(1);
    warm_up(stats);
    let measured_with_timestamps = stats.supports_timestamps;
    let (baseline_ns, deterministic_ns) = if measured_with_timestamps {
        (
            measure_with_timestamps(stats, Variant::Baseline, iterations),
            measure_with_timestamps(stats, Variant::Deterministic, iterations),
        )
    } else {
        (
            measure_with_wall_clock(stats, Variant::Baseline, iterations),
            measure_with_wall_clock(stats, Variant::Deterministic, iterations),
        )
    };
    BenchmarkReport {
        baseline_ns,
        deterministic_ns,
        iterations,
        measured_with_timestamps,
    }
}

fn warm_up(stats: &ParticleStats) {
    let mut encoder = stats
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle statistics warm up"),
        });
    stats.encode_naive(&mut encoder, None);
    stats.encode_deterministic(&mut encoder, None);
    stats.queue().submit(Some(encoder.finish()));
    stats
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
}

fn measure_with_wall_clock(stats: &ParticleStats, variant: Variant, iterations: u32) -> f64 {
    let mut encoder = stats
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle statistics benchmark"),
        });
    for _ in 0..iterations {
        match variant {
            Variant::Baseline => stats.encode_naive(&mut encoder, None),
            Variant::Deterministic => stats.encode_deterministic(&mut encoder, None),
        }
    }
    let command_buffer = encoder.finish();
    let start = Instant::now();
    stats.queue().submit(Some(command_buffer));
    stats
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    start.elapsed().as_nanos() as f64 / f64::from(iterations)
}

fn measure_with_timestamps(stats: &ParticleStats, variant: Variant, iterations: u32) -> f64 {
    let query_count = iterations * 2;
    let query_set = stats.device().create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("particle statistics timestamps"),
        ty: wgpu::QueryType::Timestamp,
        count: query_count,
    });
    let resolve_buffer = stats.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("particle statistics timestamp resolve"),
        size: u64::from(query_count) * 8,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = stats.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("particle statistics timestamp readback"),
        size: u64::from(query_count) * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = stats
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("particle statistics timestamped benchmark"),
        });
    for iteration in 0..iterations {
        let begin = iteration * 2;
        let end = begin + 1;
        let timestamps = Some((&query_set, begin, end));
        match variant {
            Variant::Baseline => stats.encode_naive(&mut encoder, timestamps),
            Variant::Deterministic => stats.encode_deterministic(&mut encoder, timestamps),
        }
    }
    encoder.resolve_query_set(&query_set, 0..query_count, &resolve_buffer, 0);
    encoder.copy_buffer_to_buffer(
        &resolve_buffer,
        0,
        &readback,
        0,
        u64::from(query_count) * 8,
    );
    stats.queue().submit(Some(encoder.finish()));

    let slice = readback.slice(..u64::from(query_count) * 8);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    stats
        .device()
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let timestamps: Vec<u64> =
        bytemuck::allocation::pod_collect_to_vec(&slice.get_mapped_range().unwrap());
    readback.unmap();

    let period = f64::from(stats.queue().get_timestamp_period());
    let mut total = 0.0;
    for iteration in 0..iterations as usize {
        let start = timestamps[iteration * 2];
        let end = timestamps[iteration * 2 + 1];
        total += end.wrapping_sub(start) as f64 * period;
    }
    total / f64::from(iterations)
}

#[allow(dead_code)]
fn _assert_layout() {
    const _: () = assert!(BIN_COUNT == 64);
}
