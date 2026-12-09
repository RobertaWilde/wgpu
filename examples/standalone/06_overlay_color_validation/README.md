# Overlay color validation

Semi-transparent UI layers composited over a 3D scene can look darker and muddier than the design when the renderer blends sRGB-encoded values as if they were linear, or when it keeps compositing into last frame's result. This standalone crate provides a validated overlay color component plus an acceptance checker.

The component has three jobs:

1. Decode design colors from sRGB to linear once, composite with premultiplied source-over in linear space, and encode the final result once.
2. Validate every color, alpha value, blend component, and color target when it enters the component, then keep an O(1) validity guard for each frame. Invalid input returns `OverlayError`; it never panics.
3. Keep all intermediate state bounded and stateless per frame, so repeated frames cannot accumulate extra darkening.

Two stacking orders are supported and checked:

- `BottomToTop` uses the standard premultiplied source-over blend state and draws bottom layers first.
- `TopToBottom` accumulates the top layers first with premultiplied destination-over in a bounded transparent overlay texture, then composites that texture over the scene once.

CPU compositing is fold-direction independent: both orders produce the same premultiplied source-over result. The GPU passes exercise the two pipeline blend states and compare the readback against an independent `f64` reference.

## Run

```sh
cargo test -p wgpu-example-06-overlay-color-validation
cargo run -p wgpu-example-06-overlay-color-validation -- check
cargo run --release -p wgpu-example-06-overlay-color-validation -- check 200000 --bench
cargo run --release -p wgpu-example-06-overlay-color-validation -- bench 500000
```

`check` covers one, five, and ten layers in both orders, compares CPU and GPU output against the reference, feeds out-of-range colors, NaN alpha, negative alpha, infinite colors, missing blend state, missing blend components, wrong blend equations, an overflowing stack, and invalid color targets through the validator, then runs 10,000 CPU frames and 10,000 GPU submissions on eight threads. Every frame digest must be identical, luminance must not drift, and the GPU readbacks must match the reference.

`bench` measures the validated per-frame path against the same linear compositing path without input validation. It exits with status 1 when the validated path exceeds 1.1x the unvalidated baseline.

## Integration shape

```rust
use overlay_color_validation::{
    overlay_color_target, validate_color_target, OverlayError, OverlayOrder, OverlayStack, Srgba,
};

let mut stack = OverlayStack::new();
stack.push(Srgba::new(0.18, 0.32, 0.60, 0.35)?)?;
stack.push(Srgba::new(0.95, 0.75, 0.30, 0.20)?)?;

let order = OverlayOrder::BottomToTop;
let target = overlay_color_target(wgpu::TextureFormat::Rgba8UnormSrgb, order)?;

// Pass this target to FragmentState::targets.
validate_color_target(&target, order)?;

// BottomToTop draws layers in stack order with the source-over target.
// TopToBottom draws them in reverse into a transparent texture with the
// destination-over target, then composites that texture with source-over.
```

Layer colors are sRGB design values (`Srgba`) with straight alpha. The component converts them to linear premultiplied values for the GPU. Intermediate storage is a fixed `[OverlayLayer; 16]` array (512 bytes) and at most one full-size transparent overlay texture for `TopToBottom`.

## Measured result

On the development container with the llvmpipe Vulkan adapter:

- All six CPU cases and all six GPU cases match the `f64` reference. CPU error is zero at `f32` output; the largest GPU error is `0.008918` in the ten-layer `TopToBottom` case, below the `3/255` tolerance.
- Twelve malformed inputs are rejected with stable `E_*` codes.
- CPU scratch storage is 512 bytes. The GPU intermediate is one 1x1 RGBA texture (4 bytes) in this checker; in a full-size frame it is one target-sized transparent texture.
- 10,000 CPU frames on eight threads produce one digest and zero luminance drift. The earlier retained sRGB path converges to luminance `0.100080` from `0.307637`, showing the feedback darkening the stateless component avoids.
- 10,000 GPU submissions on eight threads produce one digest and a maximum error of `0.001074`.
- A 500,000-frame release benchmark reports a validated/unvalidated ratio around `0.98-1.01`, below the 1.1 gate.
