# Verification evidence

This file summarizes the final checks for UID 80371. The raw command logs are in `verification/`.

Requirements covered by the committed test target:

- Same input produces the same canonical bytes, FNV hash, cached `Arc`, and rendered pixel hash.
- A second `ResourceLoader` with separate cache and vertex buffer renders byte-identical pixels.
- The readback contains the description's clear color at all four corners and 648 exact fill-colored pixels for the 64×64 triangle.
- Changing the resource color/ID changes the rendered image and the canonical key.
- 512 repeated loads of one description leave one cache entry, 512 cache hits, and 84 tracked vertex bytes (`3 × size_of::<Vertex>()`).
- The paired timing gate asserts `loader_median * 10 <= baseline_median * 11`.

Commands and raw outputs:

- `cargo test -p wgpu-example-04-resource-description-loader --test resource_loader --release -- --nocapture`: `verification/release-test.log`
- `WGPU_BACKEND=vulkan cargo run -p wgpu-example-04-resource-description-loader --release`: `verification/release-run.log`
- `cargo clippy -p wgpu-example-04-resource-description-loader --all-targets -- -D warnings`: `verification/clippy.log`
- `cargo fmt -p wgpu-example-04-resource-description-loader -- --check`: `verification/fmt-check.log`

Final release metrics from the archived run:

- Tests: 6 passed, 0 failed.
- Pixel hashes for the two loads: `0x0005c5145ea9da45` both; an independent loader produced the same bytes.
- Description fidelity: four clear-color corners match; 648 pixels match the triangle fill; the changed description also produces 648 matching pixels and a different image.
- Memory repeat: 512 retained load handles all point to the same cached `Arc<LoadedResource>`; cache entries stay at 1, hits at 512, and tracked vertex bytes stay at 84.
- RSS sampling: `116024 KiB -> 116028 KiB`, growth 4 KiB during the repeat loop.
- Timing medians: direct per-description baseline `3,913,847 ns`; deterministic loader cold miss `62,432 ns`; warm cache load `180 ns`.
- Exact performance gate: `62,432 * 10 <= 3,913,847 * 11`; reported ratio `0.0160`, below the required `1.1000`.
- Strict clippy with `-D warnings` and `cargo fmt --check` both pass.
