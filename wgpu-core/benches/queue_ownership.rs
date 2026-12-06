//! Performance gate for queue ownership validation.
//!
//! Measures a submission containing 10 000 resource uses through
//! [`wgpu_core::queue_ownership::QueueOwnershipTable`]. The acceptance
//! threshold is 5 ms per submission.
//!
//! Run with:
//! `cargo bench -p wgpu-core --bench queue_ownership`

use std::time::{Duration, Instant};

use wgpu_core::queue_ownership::{
    QueueFamilyId, QueueId, QueueOwnershipTable, QueueSubmission, ResourceId, ResourceUse,
    SyncPoint,
};

const RESOURCE_COUNT: usize = 10_000;
const BUDGET: Duration = Duration::from_millis(5);
const WARMUP_RUNS: usize = 20;
const MEASURED_RUNS: usize = 200;

fn main() {
    let mut table = QueueOwnershipTable::new();
    let resources: Vec<ResourceId> = (0..RESOURCE_COUNT)
        .map(|index| ResourceId::new(index as u32))
        .collect();
    for &resource in &resources {
        table.create_resource(resource, QueueId::new(0), QueueFamilyId::new(0));
    }

    let uses: Vec<ResourceUse> = resources
        .iter()
        .map(|&resource| ResourceUse::write(resource))
        .collect();
    let waits = [SyncPoint::at(QueueId::new(0), 1)];

    for run in 0..WARMUP_RUNS {
        table
            .submit(QueueSubmission::new(
                QueueId::new(1),
                QueueFamilyId::new(0),
                SyncPoint::at(QueueId::new(1), run as u64 + 1),
                &waits,
                &uses,
            ))
            .expect("warmup validation");
    }

    let mut samples = Vec::with_capacity(MEASURED_RUNS);
    for run in 0..MEASURED_RUNS {
        let start = Instant::now();
        table
            .submit(QueueSubmission::new(
                QueueId::new(1),
                QueueFamilyId::new(0),
                SyncPoint::at(QueueId::new(1), 100 + run as u64),
                &waits,
                &uses,
            ))
            .expect("measured validation");
        samples.push(start.elapsed());
    }

    samples.sort();
    let best = samples[0];
    let median = samples[MEASURED_RUNS / 2];
    let p95 = samples[(MEASURED_RUNS * 95) / 100];

    fn millis(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1_000.0
    }

    println!("queue ownership gate: {RESOURCE_COUNT} resources/submission");
    println!("  best   : {:>8.3} ms", millis(best));
    println!("  median : {:>8.3} ms", millis(median));
    println!("  p95    : {:>8.3} ms", millis(p95));
    println!("  budget : {:>8.3} ms", millis(BUDGET));

    assert!(
        best <= BUDGET,
        "best validation time {best:?} exceeds the 5 ms budget"
    );
    assert!(
        median <= BUDGET,
        "median validation time {median:?} exceeds the 5 ms budget"
    );
    println!("PERF_GATE_OK: 10000-resource queue ownership validation within 5 ms");
}
