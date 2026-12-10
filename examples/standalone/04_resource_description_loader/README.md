# Resource Description Loader

This standalone example reproduces the failure mode where one load of the same resource description renders correctly and a second load renders black. It implements a deterministic description loader on top of the real `wgpu` API and checks the rendered pixels, retained memory, and load-time budget.

The example is headless. It creates a Vulkan adapter and device, renders a 64×64 triangle into an offscreen texture, copies the texture to a mapped buffer, and compares the resulting RGBA bytes. The machine used for the recorded run exposes `llvmpipe (LLVM 21.1.8, 256 bits)` through Vulkan.

## What the loader guarantees

- `ResourceDescription` is versioned and validated before GPU work. Dimensions, finite coordinates and colors, vertex count, triangle-list count, and output format are checked.
- `encode_canonical` writes a fixed little-endian representation. No map iteration order, process random state, pointer address, or timestamp participates in the key.
- `content_hash` is a deterministic FNV-1a hash of those canonical bytes. The cache buckets by hash and then compares the complete description, so a hash collision cannot reuse the wrong resource.
- `ResourceLoader::load` returns an `Arc<LoadedResource>` for an exact description. Repeated loads reuse the prepared vertex buffer and the shared shader/pipeline state.
- The GPU path uses `#[repr(C)]` `Vertex` data passed with `bytemuck::cast_slice`, with an explicit `VertexBufferLayout` matching the WGSL locations and stride.
- The verification renders both load results and an independent loader result, then checks pixel equality and that the clear color and triangle color from the description are present in the readback.

The performance comparison uses `load_direct` in `src/gpu.rs` as the reference per-description path. That function creates the shader module, pipeline layout, render pipeline, and vertex buffer for every description. The deterministic loader performs validation and canonical hashing, creates only the description-specific vertex buffer on a miss, and reuses the immutable shader and pipelines. The gate is an exact integer comparison over median round times:

```text
deterministic_loader_median_ns * 10 <= baseline_full_load_median_ns * 11
```

This is the code-level assertion for the required 1.1× limit. The CLI and the GPU integration test both fail when the gate fails.

## Run the checks

From the repository root:

```sh
cargo test -p wgpu-example-04-resource-description-loader --test resource_loader -- --nocapture
WGPU_BACKEND=vulkan cargo run -p wgpu-example-04-resource-description-loader --release
cargo clippy -p wgpu-example-04-resource-description-loader --all-targets -- -D warnings
cargo fmt -p wgpu-example-04-resource-description-loader
```

The test binary contains five CPU/cache tests and one end-to-end GPU test. The GPU test calls the same `run_verification` function as the CLI, so the committed test target covers correctness, memory accounting, and the performance gate.

On the development container, the pinned toolchain can be invoked directly when the default `cargo` shim tries to refresh `rustup`:

```sh
export RUSTUP_HOME=/home/dev/.rustup
export CARGO_HOME=/home/dev/.cargo
export PATH=/home/dev/.rustup/toolchains/1.97.1-x86_64-unknown-linux-gnu/bin:$PATH
```

## Recorded release result

The final release CLI run with `WGPU_BACKEND=vulkan` produced:

```text
pixels: first=0x0005c5145ea9da45 second=0x0005c5145ea9da45 identical=true
independent load identical: true
changed description differs: true
description fidelity: clear_corners=true fill_pixels=648 changed_fill_pixels=648
repeat loads: count=512 cache_entries=1 cache_hits=512 tracked_vertex_bytes=84
RSS KiB: before=116024 after=116028 growth=4
timing median ns: baseline_full_load=3913847 deterministic_loader_cold=62432 warm_cache=180
time ratio deterministic/baseline=0.0160 (limit 1.1000)
gates: correctness=true memory=true performance=true
VERIFICATION_PASS
```

The release test target reports `6 passed; 0 failed`, including the GPU gate. Raw logs and the clippy/fmt/changelog checks are in `verification/`; the final metrics are summarized in `VERIFICATION.md`.

The earlier debug run also passed with zero RSS growth and the same pixel hash.

<details><summary>Debug run metrics</summary>

```text
pixels: first=0x0005c5145ea9da45 second=0x0005c5145ea9da45 identical=true
independent load identical: true
changed description differs: true
description fidelity: clear_corners=true fill_pixels=648 changed_fill_pixels=648
repeat loads: count=512 cache_entries=1 cache_hits=512 tracked_vertex_bytes=84
RSS KiB: before=124228 after=124228 growth=0
timing median ns: baseline_full_load=24099083 deterministic_loader_cold=453581 warm_cache=1760
time ratio deterministic/baseline=0.0188 (limit 1.1000)
gates: correctness=true memory=true performance=true
VERIFICATION_PASS
```

</details>
