//! Performance gate for automatic workgroup partitioning.
//!
//! Builds a batch of 10,000 compute tasks (including the four boundary
//! cases: empty work, work smaller than one group, partial trailing groups
//! and over-limit requested group sizes) and times one full
//! [`wgpu_core::workgroup_plan::WorkgroupPlanner::plan_table`] pass.
//! The acceptance threshold is 20 ms for the whole 10,000-dispatch plan.
//!
//! Run with:
//! `cargo bench -p wgpu-core --bench workgroup_plan`

use std::hint::black_box;
use std::time::{Duration, Instant};

use wgpu_core::workgroup_plan::{TaskId, TaskSpec, WorkgroupHardware, WorkgroupPlanner, Workload};

const DISPATCH_COUNT: usize = 10_000;
const BUDGET: Duration = Duration::from_millis(20);
const WARMUP_RUNS: usize = 50;
const MEASURED_RUNS: usize = 300;

fn build_tasks() -> Vec<TaskSpec> {
    let mut tasks = Vec::with_capacity(DISPATCH_COUNT + 4);

    // The four boundary cases are pinned up front so every measured batch
    // exercises them.
    tasks.push(TaskSpec::new(
        TaskId::new(u64::MAX - 3),
        Workload::new(0, 0, 0),
    ));
    tasks.push(TaskSpec::linear(u64::MAX - 2, 10).with_requested_size([64, 1, 1]));
    tasks.push(TaskSpec::linear(u64::MAX - 1, 1000).with_requested_size([128, 1, 1]));
    tasks.push(TaskSpec::linear(u64::MAX, 4096).with_requested_size([2048, 1, 1]));

    for index in 0..DISPATCH_COUNT {
        let id = TaskId::new(index as u64);
        let task = match index % 8 {
            0 => TaskSpec::new(id, Workload::linear(1024)),
            1 => TaskSpec::new(id, Workload::linear(4_000_000 + (index as u64) * 7)),
            2 => TaskSpec::new(id, Workload::plane(1920 + index as u64, 1080)),
            3 => TaskSpec::new(id, Workload::new(64, 64, 16)),
            4 => TaskSpec::new(id, Workload::linear(1)),
            5 => TaskSpec::new(id, Workload::linear(10_000)),
            6 => TaskSpec::new(id, Workload::new(256, 256, 1)),
            _ => TaskSpec::new(id, Workload::linear(123_456 + index as u64)),
        };
        tasks.push(task);
    }
    tasks
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn main() {
    let hardware = WorkgroupHardware::webgpu_default();
    let planner = WorkgroupPlanner::new(hardware);
    let tasks = build_tasks();

    let table = planner
        .plan_table(&tasks)
        .expect("every benchmark task must plan");
    assert_eq!(table.len(), DISPATCH_COUNT + 4);

    let mut guarded = 0usize;
    let mut clamped = 0usize;
    let mut skipped = 0usize;
    for plan in table.plans() {
        assert!(
            hardware.is_legal_shape(plan.workgroup_size) || plan.is_skipped(),
            "row {:?} produced illegal shape {:?}",
            plan.task.id,
            plan.workgroup_size
        );
        for axis in wgpu_core::workgroup_plan::Axis::all() {
            let index = axis.index();
            let expected = plan
                .task
                .workload
                .axis(axis)
                .div_ceil(plan.workgroup_size[index] as u64);
            assert_eq!(plan.group_count[index] as u64, expected);
        }
        if plan.boundary.method == wgpu_core::workgroup_plan::BoundaryMethod::GuardedDispatch {
            guarded += 1;
        }
        if plan
            .boundary
            .flags
            .contains(wgpu_core::workgroup_plan::BoundaryFlags::SIZE_CLAMPED)
        {
            clamped += 1;
        }
        if plan.is_skipped() {
            skipped += 1;
        }
    }
    assert_eq!(skipped, 1, "the zero-work boundary task must be skipped");
    assert_eq!(clamped, 1, "the over-limit request must be clamped");
    assert!(guarded >= 3, "small/partial boundary rows must be guarded");

    for _ in 0..WARMUP_RUNS {
        black_box(planner.plan_table(&tasks).unwrap());
    }

    let mut samples = Vec::with_capacity(MEASURED_RUNS);
    for _ in 0..MEASURED_RUNS {
        let start = Instant::now();
        let table = planner.plan_table(&tasks).unwrap();
        black_box(&table);
        samples.push(start.elapsed());
    }
    samples.sort();
    let best = samples[0];
    let median = samples[MEASURED_RUNS / 2];
    let p95 = samples[(MEASURED_RUNS * 95) / 100];

    println!("Workgroup plan gate: {DISPATCH_COUNT} dispatches (+4 boundary cases)");
    println!("  best   : {:>8.3} ms", millis(best));
    println!("  median : {:>8.3} ms", millis(median));
    println!("  p95    : {:>8.3} ms", millis(p95));
    println!("  budget : {:>8.3} ms", millis(BUDGET));
    println!("  guarded rows: {guarded}, clamped rows: {clamped}, skipped rows: {skipped}");

    assert!(
        best <= BUDGET,
        "best planning time {best:?} exceeds the 20 ms budget for {DISPATCH_COUNT} dispatches"
    );
    assert!(
        median <= BUDGET,
        "median planning time {median:?} exceeds the 20 ms budget for {DISPATCH_COUNT} dispatches"
    );
    println!("PERF_GATE_OK: {DISPATCH_COUNT}-dispatch planning within 20 ms");
}
