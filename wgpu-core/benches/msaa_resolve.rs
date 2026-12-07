//! Performance gate for multisample resolve adjudication.
//!
//! Builds a table with 1000 targets and times one full
//! [`wgpu_core::msaa_resolve::MsaaResolveTable::resolve_decisions`] pass.
//! The acceptance threshold is 1 ms for the whole 1000-target adjudication.
//!
//! Run with:
//! `cargo bench -p wgpu-core --bench msaa_resolve`

use std::time::{Duration, Instant};

use wgpu_core::msaa_resolve::{MsaaResolveTable, MsaaTargetId, TextureUsages};

const TARGET_COUNT: usize = 1_000;
const BUDGET: Duration = Duration::from_millis(1);
const WARMUP_RUNS: usize = 50;
const MEASURED_RUNS: usize = 500;

fn main() {
    let mut table = MsaaResolveTable::with_capacity(TARGET_COUNT);
    let usages = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    for index in 0..TARGET_COUNT {
        let sample_count = if index % 4 == 0 { 4 } else { 1 };
        table.register_target(MsaaTargetId::new(index as u32), sample_count, usages);
    }
    assert_eq!(table.len(), TARGET_COUNT);

    for _ in 0..WARMUP_RUNS {
        std::hint::black_box(table.resolve_decisions());
    }

    let mut samples = Vec::with_capacity(MEASURED_RUNS);
    for _ in 0..MEASURED_RUNS {
        let start = Instant::now();
        let decisions = table.resolve_decisions();
        std::hint::black_box(&decisions);
        samples.push(start.elapsed());
    }
    samples.sort();
    let best = samples[0];
    let median = samples[MEASURED_RUNS / 2];
    let p95 = samples[(MEASURED_RUNS * 95) / 100];

    fn millis(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }

    println!("MSAA resolve gate: {TARGET_COUNT} targets");
    println!("  best   : {:>8.3} ms", millis(best));
    println!("  median : {:>8.3} ms", millis(median));
    println!("  p95    : {:>8.3} ms", millis(p95));
    println!("  budget : {:>8.3} ms", millis(BUDGET));

    assert!(
        best <= BUDGET,
        "best resolve adjudication time {best:?} exceeds the 1 ms budget"
    );
    assert!(
        median <= BUDGET,
        "median resolve adjudication time {median:?} exceeds the 1 ms budget"
    );
    println!("PERF_GATE_OK: 1000-target resolve adjudication within 1 ms");
}
