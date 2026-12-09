struct Color {
    value: vec4<f32>,
}

@group(0) @binding(0) var<uniform> color: Color;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_layer() -> @location(0) vec4<f32> {
    return color.value;
}

@fragment
fn fs_background() -> @location(0) vec4<f32> {
    return color.value;
}
