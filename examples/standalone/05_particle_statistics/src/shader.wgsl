const BIN_COUNT: u32 = 64u;
const WORKGROUP_SIZE: u32 = 256u;

struct Particle {
    bin: u32,
    weight: u32,
}

@group(0) @binding(0)
var<storage, read> particles: array<Particle>;

@group(0) @binding(1)
var<storage, read_write> partial_counts: array<u32>;

@group(0) @binding(2)
var<storage, read_write> partial_sums: array<u32>;

var<workgroup> local_counts: array<atomic<u32>, BIN_COUNT>;
var<workgroup> local_sums: array<atomic<u32>, BIN_COUNT>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn reduce_particles(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    if global_id.x < arrayLength(&particles) {
        let particle = particles[global_id.x];
        atomicAdd(&local_counts[particle.bin], 1u);
        atomicAdd(&local_sums[particle.bin], particle.weight);
    }

    // Every invocation must reach the barrier, including the tail workgroup.
    workgroupBarrier();

    if local_id.x < BIN_COUNT {
        let index = workgroup_id.x * BIN_COUNT + local_id.x;
        partial_counts[index] = atomicLoad(&local_counts[local_id.x]);
        partial_sums[index] = atomicLoad(&local_sums[local_id.x]);
    }
}

@group(0) @binding(0)
var<storage, read> final_counts: array<u32>;

@group(0) @binding(1)
var<storage, read> final_sums: array<u32>;

@group(0) @binding(2)
var<storage, read_write> stats: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn finalize_stats(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let bin = local_id.x;
    if bin >= BIN_COUNT {
        return;
    }

    let workgroup_count = arrayLength(&final_counts) / BIN_COUNT;
    var count: u32 = 0u;
    var sum_lo: u32 = 0u;
    var sum_hi: u32 = 0u;

    // This fixed-index fold is the key to reproducibility. The order does not
    // depend on which workgroup the scheduler runs first.
    for (var workgroup = 0u; workgroup < workgroup_count; workgroup += 1u) {
        let index = workgroup * BIN_COUNT + bin;
        count += final_counts[index];

        let part = final_sums[index];
        let next = sum_lo + part;
        if next < sum_lo {
            sum_hi += 1u;
        }
        sum_lo = next;
    }

    stats[bin] = count;
    stats[BIN_COUNT + bin] = sum_lo;
    stats[2u * BIN_COUNT + bin] = sum_hi;
}

@group(0) @binding(0)
var<storage, read> naive_particles: array<Particle>;

@group(0) @binding(1)
var<storage, read_write> naive_counts: array<atomic<u32>>;

@group(0) @binding(2)
var<storage, read_write> naive_sums: array<atomic<u32>>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn naive_float_stats(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if global_id.x >= arrayLength(&naive_particles) {
        return;
    }

    let particle = naive_particles[global_id.x];
    atomicAdd(&naive_counts[particle.bin], 1u);

    // This is the intentionally non-deterministic baseline: f32 atomicAdd
    // expressed as a compare-exchange loop, so it works without float32 atomics.
    var old = atomicLoad(&naive_sums[particle.bin]);
    loop {
        let next = bitcast<f32>(old) + f32(particle.weight);
        let result =
            atomicCompareExchangeWeak(&naive_sums[particle.bin], old, bitcast<u32>(next));
        if result.exchanged {
            break;
        }
        old = result.old_value;
    }
}
