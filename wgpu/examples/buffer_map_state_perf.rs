//! Compares the bounded buffer mapping validator with the legacy MapContext
//! view validation algorithm.
//!
//! Run with:
//! `RUSTUP_HOME=/home/dev/.rustup CARGO_HOME=/home/dev/.cargo \
//!  PATH=/home/dev/.cargo/bin:$PATH cargo run -p wgpu --example \
//!  buffer_map_state_perf --release`

use std::hint::black_box;
use std::time::{Duration, Instant};

use wgpu::util::{BufferMapAccess, BufferMapStateValidator};
use wgpu_sync::Mutex;

const BUFFER_SIZE: u64 = 4_096;
const ITERATIONS: u64 = 2_000_000;
const WARMUP: u64 = 100_000;
const PERSISTENT_VIEW_COUNTS: [usize; 4] = [0, 1, 8, 64];
const SAMPLES: usize = 9;

#[derive(Clone, Copy)]
struct LegacyRange {
    start: u64,
    end: u64,
}

#[derive(Clone, Copy)]
struct LegacySubrange {
    range: LegacyRange,
    mutable: bool,
}

struct LegacyMapContext {
    mapped: Option<LegacyRange>,
    sub_ranges: Vec<LegacySubrange>,
}

impl LegacyMapContext {
    fn new_mapped() -> Self {
        Self {
            mapped: Some(LegacyRange {
                start: 0,
                end: BUFFER_SIZE,
            }),
            sub_ranges: Vec::new(),
        }
    }

    fn add_read_view(&mut self, offset: u64, length: u64) -> Result<(), &'static str> {
        let mapped = self.mapped.ok_or("unmapped")?;
        let requested = LegacyRange {
            start: offset,
            end: offset + length,
        };
        if mapped.start > requested.start || requested.end > mapped.end {
            return Err("range outside mapping");
        }
        for existing in &self.sub_ranges {
            let overlaps =
                existing.range.start < requested.end && requested.start < existing.range.end;
            if overlaps && existing.mutable {
                return Err("view conflict");
            }
        }
        self.sub_ranges.push(LegacySubrange {
            range: requested,
            mutable: false,
        });
        Ok(())
    }

    fn remove_range(&mut self, offset: u64, length: u64) {
        let end = offset + length;
        let position = self
            .sub_ranges
            .iter()
            .position(|subrange| subrange.range.start == offset && subrange.range.end == end)
            .expect("benchmark view was registered");
        self.sub_ranges.swap_remove(position);
    }

    fn add_persistent_read_views(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let stride = BUFFER_SIZE / count as u64;
        for index in 0..count {
            let offset = index as u64 * stride;
            let length = if index + 1 == count {
                BUFFER_SIZE - offset
            } else {
                stride
            };
            self.add_read_view(offset, length).unwrap();
        }
    }
}

fn warmup<F: FnMut()>(mut operation: F) {
    for _ in 0..WARMUP {
        operation();
    }
}

fn timed<F: FnMut()>(mut operation: F, iterations: u64) -> Duration {
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    start.elapsed()
}

fn median_duration(mut samples: Vec<Duration>) -> Duration {
    samples.sort();
    samples[samples.len() / 2]
}

fn main() {
    println!(
        "buffer map state validation overhead (release, {ITERATIONS} cycles per sample, {SAMPLES} paired samples)"
    );

    for persistent_views in PERSISTENT_VIEW_COUNTS {
        let legacy = Mutex::new({
            let mut context = LegacyMapContext::new_mapped();
            context.add_persistent_read_views(persistent_views);
            context
        });
        let mut legacy_operation = || {
            {
                let mut context = legacy.lock();
                context.add_read_view(0, 1).unwrap();
            }
            {
                let mut context = legacy.lock();
                context.remove_range(0, 1);
            }
            black_box(());
        };

        let validator = BufferMapStateValidator::new_owned(BUFFER_SIZE);
        let ticket = validator
            .begin_map(BufferMapAccess::Read, 0..BUFFER_SIZE)
            .unwrap();
        validator.complete_map(ticket).unwrap();
        for index in 0..persistent_views {
            let stride = BUFFER_SIZE / persistent_views as u64;
            let offset = index as u64 * stride;
            let length = if index + 1 == persistent_views {
                BUFFER_SIZE - offset
            } else {
                stride
            };
            let token = validator
                .register_view(BufferMapAccess::Read, offset, length)
                .unwrap();
            black_box(token.id());
        }

        let mut component_operation = || {
            let token = validator
                .register_view(BufferMapAccess::Read, 0, 1)
                .unwrap();
            black_box(token.id());
            validator.release_view(token);
        };

        warmup(&mut legacy_operation);
        warmup(&mut component_operation);

        let mut legacy_samples = Vec::with_capacity(SAMPLES);
        let mut component_samples = Vec::with_capacity(SAMPLES);
        for sample in 0..SAMPLES {
            if sample % 2 == 0 {
                legacy_samples.push(timed(&mut legacy_operation, ITERATIONS));
                component_samples.push(timed(&mut component_operation, ITERATIONS));
            } else {
                component_samples.push(timed(&mut component_operation, ITERATIONS));
                legacy_samples.push(timed(&mut legacy_operation, ITERATIONS));
            }
        }

        let paired_ratios: Vec<f64> = legacy_samples
            .iter()
            .zip(component_samples.iter())
            .map(|(legacy_time, component_time)| {
                component_time.as_secs_f64() / legacy_time.as_secs_f64()
            })
            .collect();
        let min_ratio = paired_ratios.iter().copied().fold(f64::INFINITY, f64::min);

        let legacy_time = median_duration(legacy_samples);
        let component_time = median_duration(component_samples);
        let legacy_ns = legacy_time.as_nanos() as f64 / ITERATIONS as f64;
        let component_ns = component_time.as_nanos() as f64 / ITERATIONS as f64;
        let ratio = component_time.as_secs_f64() / legacy_time.as_secs_f64();
        println!(
            "persistent_views={persistent_views:2}: legacy={legacy_ns:7.2} ns/cycle, \
             component={component_ns:7.2} ns/cycle, median_ratio={ratio:.4}, \
             best_pair_ratio={min_ratio:.4} (limit 1.05)"
        );
    }
}
