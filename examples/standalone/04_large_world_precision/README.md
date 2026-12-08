# Large-world camera-relative precision checker

This standalone crate reproduces and checks the large-world rendering failure where a camera at roughly 10 km from the world origin makes nearby and distant vertices jitter by more than a pixel.

The reference fix is camera-relative rendering:

1. Keep the authoritative camera and world transforms in `f64`. Integrate camera motion with a fixed time step in `f64`; do not accumulate camera positions in `f32` over a long session.
2. Choose a render origin near the camera every frame, or snap a chunk origin to a small grid with hysteresis.
3. Subtract that origin from the camera, object positions, and chunk origins in `f64`.
4. Build the view-projection matrix in `f64` and cast only the final matrix to `f32` for the WGPU uniform.
5. Upload camera-relative vertex positions or per-chunk model translations as `f32`. Keep baked vertices local to their chunk; do not subtract a large `f32` origin inside the vertex shader.

The checker compares a scalar emulation of the `f32` GPU matrix/vertex path against an independent `f64` pinhole projection using the WGPU/RH depth convention. It also measures frame-to-frame residual and a deterministic 60 Hz one-hour trajectory.

## Run

```sh
cargo test -p wgpu-example-04-large-world-precision
cargo run -p wgpu-example-04-large-world-precision -- check
cargo run --release -p wgpu-example-04-large-world-precision -- bench 4000 10000
```

The `check` command exits non-zero if the camera-relative path exceeds 0.5 pixel projection error or frame-to-frame residual, or if the one-hour `f64` camera drift exceeds one micrometre.

## Measured result

On the development container (1920x1080, 60 degree vertical FOV, deterministic CPU emulation):

- 7 unit/integration tests pass.
- `cargo clippy --all-targets -- -D warnings` is clean for this crate.
- Static adversarial cases cover coordinates from 0 to 1,000,000 m and depths from 0.5 to 10 m near the screen edge.
- Camera-relative `f64` path: maximum static error below `1e-6` px when the origin follows the camera; 64 m grid origin maximum error about `0.0022` px.
- Camera-relative temporal residual: maximum about `0.0014` px over 300 frames.
- One-hour simulation: 216,000 frames at 60 Hz and 3 m/s. `f64` position drift is about `1.7e-8` m; maximum projection error is about `4.7e-5` px and maximum residual about `9.0e-5` px.
- The absolute-`f32` baseline reproduces the reported boundary: a 10 km camera coordinate with a 0.5 m deep edge vertex has large projection error, and the 10 km moving-camera sequence has a maximum frame residual above 0.5 px. The same one-hour `f32` fixed-step accumulation drifts about 23.4 m at 3 m/s.
- Release CPU frame-preparation benchmark with 10,000 draw calls per frame reports camera-relative/naive ratios around `0.94-0.98` in repeated runs; a 50,000 draw-call run reports about `1.02`. This is CPU matrix and per-draw translation preparation, not a full GPU frame measurement; the technique adds no render pass or GPU resource.

## WGPU integration shape

`shader/camera_relative.wgsl` expects already camera-relative positions and a column-major `mat4x4<f32>` view-projection uniform.

```rust
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    view_projection: [f32; 16],
}

let camera = large_world_precision::precision::Camera::new(
    camera_eye_f64,
    camera_target_f64,
    width,
    height,
    fov_y_radians,
    near,
    far,
);
let frame = large_world_precision::precision::RenderFrame::follow_camera(camera);
let uniform = CameraUniform {
    view_projection: frame.view_projection_f32(),
};
```

For streamed world chunks, create a `GridOrigin` and use the selected origin in `RenderFrame::new`. Each chunk's model translation is `chunk_world_origin - frame.origin`, computed in `f64` before conversion to `f32`.

Camera-relative coordinates remove the common large translation but do not replace depth-buffer precision management for extreme near/far ratios. Use a suitable near plane, reversed depth, or logarithmic depth when depth fighting remains.
