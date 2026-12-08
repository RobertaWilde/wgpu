# Deterministic particle statistics

This example shows how to aggregate one million particles in a compute shader
without run-to-run variation.

The common non-deterministic pattern is `atomicAdd` on an `f32` accumulator.
Floating-point addition is not associative, so the result depends on the order
in which workgroups happen to arrive. The naive baseline in `shader.wgsl`
reproduces that behavior with a compare-exchange loop over `atomic<u32>` bits.

The deterministic path instead:

- counts with integer atomics only,
- quantizes particle weights to `u32` fixed point,
- keeps per-workgroup partial counts and sums in workgroup storage,
- synchronizes with `workgroupBarrier()` before writing those partials,
- folds partials in a fixed workgroup-index order in a second pass,
- carries the fixed-point sum into a high `u32` word on overflow.

The 64-bin layout gives deterministic count and sum results for the same input.
At one million particles, bin counts fit in `u32`, per-workgroup sums fit in
`u32` because each workgroup processes 256 particles with weights up to 65535,
and the finalized 64-bit sum is stored as `sum_lo` / `sum_hi`.

## Run

```sh
cargo run -p wgpu-example-05-particle-statistics -- check
cargo run -p wgpu-example-05-particle-statistics -- check 1000000 8 --bench
cargo run -p wgpu-example-05-particle-statistics -- bench 1000000 16
```

`check` runs the deterministic path repeatedly, compares every run bit-for-bit,
checks every bin against a CPU reference, checks that all one million particles
are counted, and exercises a single-bin input whose fixed-point sum exceeds
`u32::MAX`. It also samples the naive float baseline to show how many distinct
sum results occur.

`bench` compares the deterministic two-pass path against the naive float-atomic
baseline. It uses GPU timestamp queries when available and falls back to
wall-clock timing. The command fails if the deterministic path exceeds 1.1x the
baseline.
