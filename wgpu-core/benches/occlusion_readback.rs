//! Performance gate for asynchronous occlusion-query scheduling.
//!
//! Measures the required hot path: scheduling one frame containing 10 000
//! occlusion queries through [`wgpu_core::occlusion_readback::QueryFrameTable`].
//! The acceptance threshold is 0.5 ms per frame.
//!
//! Run with:
//! `cargo bench -p wgpu-core --bench occlusion_readback`

use std::time::{Duration, Instant};

use wgpu_core::occlusion_readback::{FrameNumber, QueryFrameTable, QueryRef};

const QUERY_COUNT: usize = 10_000;
const BUDGET: Duration = Duration::from_micros(500);
const WARMUP_FRAMES: u32 = 20;
const MEASURED_FRAMES: usize = 200;

fn main() {
    let mut table = QueryFrameTable::new();
    table.register_query_set(QUERY_COUNT as u32);
    let queries: Vec<QueryRef> = (0..QUERY_COUNT)
        .map(|index| QueryRef::new(0, index as u32))
        .collect();

    for frame in 0..WARMUP_FRAMES {
        let schedule = table
            .schedule_frame(FrameNumber::new(frame), &queries)
            .expect("warmup schedule");
        std::hint::black_box(schedule);
    }

    let mut samples = Vec::with_capacity(MEASURED_FRAMES);
    for frame in 0..MEASURED_FRAMES {
        let frame_number = FrameNumber::new(frame as u32);
        let start = Instant::now();
        let schedule = table
            .schedule_frame(frame_number, &queries)
            .expect("measured schedule");
        std::hint::black_box(&schedule);
        samples.push(start.elapsed());
    }

    samples.sort();
    let best = samples[0];
    let median = samples[MEASURED_FRAMES / 2];
    let p95 = samples[(MEASURED_FRAMES * 95) / 100];

    fn micros(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000_000.0
    }

    println!("occlusion scheduling gate: {QUERY_COUNT} queries/frame");
    println!("  best   : {:>8.1} us", micros(best));
    println!("  median : {:>8.1} us", micros(median));
    println!("  p95    : {:>8.1} us", micros(p95));
    println!("  budget : {:>8.1} us", micros(BUDGET));

    assert!(
        best <= BUDGET,
        "best scheduling time {best:?} exceeds the 500 us budget"
    );
    assert!(
        median <= BUDGET,
        "median scheduling time {median:?} exceeds the 500 us budget"
    );
    println!("PERF_GATE_OK: 10000-query frame scheduling within 0.5 ms");
}
