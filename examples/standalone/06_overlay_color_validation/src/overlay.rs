use std::fmt;

use wgpu::{
    BlendComponent, BlendFactor, BlendOperation, BlendState, ColorTargetState, ColorWrites,
    TextureFormat,
};

pub const MAX_LAYERS: usize = 16;
pub const MAX_INTERMEDIATE_BYTES: usize = MAX_LAYERS * std::mem::size_of::<OverlayLayer>();

const DST_OVER: BlendComponent = BlendComponent {
    src_factor: BlendFactor::OneMinusDstAlpha,
    dst_factor: BlendFactor::One,
    operation: BlendOperation::Add,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayOrder {
    BottomToTop,
    TopToBottom,
}

impl OverlayOrder {
    pub const ALL: [Self; 2] = [Self::BottomToTop, Self::TopToBottom];

    pub fn label(self) -> &'static str {
        match self {
            Self::BottomToTop => "bottom-to-top",
            Self::TopToBottom => "top-to-bottom",
        }
    }

    pub fn expected_blend(self) -> &'static str {
        match self {
            Self::BottomToTop => "premultiplied source-over",
            Self::TopToBottom => "premultiplied destination-over",
        }
    }

    pub fn required_blend(self) -> BlendState {
        match self {
            Self::BottomToTop => BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            Self::TopToBottom => BlendState {
                color: DST_OVER,
                alpha: DST_OVER,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum OverlayError {
    NonFinite {
        channel: &'static str,
    },
    OutOfRange {
        channel: &'static str,
        value: f32,
    },
    MissingBlendState,
    MissingBlendParameter {
        parameter: &'static str,
    },
    InvalidBlendState {
        expected: &'static str,
        actual: BlendState,
    },
    MissingAlphaWriteMask,
    UnsupportedOverlayFormat {
        format: TextureFormat,
    },
    GpuDeviceUnavailable,
    TooManyLayers {
        capacity: usize,
        requested: usize,
    },
}

impl OverlayError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::NonFinite { channel } if *channel == "alpha" => "E_ALPHA_NON_FINITE",
            Self::NonFinite { .. } => "E_COLOR_NON_FINITE",
            Self::OutOfRange { channel, .. } if *channel == "alpha" => "E_ALPHA_OUT_OF_RANGE",
            Self::OutOfRange { .. } => "E_COLOR_OUT_OF_RANGE",
            Self::MissingBlendState => "E_MISSING_BLEND_STATE",
            Self::MissingBlendParameter { .. } => "E_MISSING_BLEND_PARAMETER",
            Self::InvalidBlendState { .. } => "E_INVALID_BLEND_STATE",
            Self::MissingAlphaWriteMask => "E_MISSING_ALPHA_WRITE_MASK",
            Self::UnsupportedOverlayFormat { .. } => "E_UNSUPPORTED_OVERLAY_FORMAT",
            Self::GpuDeviceUnavailable => "E_GPU_DEVICE_UNAVAILABLE",
            Self::TooManyLayers { .. } => "E_TOO_MANY_LAYERS",
        }
    }
}

impl fmt::Display for OverlayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { channel } => {
                write!(formatter, "{}: {channel} is not finite", self.code())
            }
            Self::OutOfRange { channel, value } => {
                write!(
                    formatter,
                    "{}: {channel} is {value}, expected 0.0..=1.0",
                    self.code()
                )
            }
            Self::MissingBlendState => {
                write!(
                    formatter,
                    "{}: color target has no blend state",
                    self.code()
                )
            }
            Self::MissingBlendParameter { parameter } => {
                write!(
                    formatter,
                    "{}: blend {parameter} parameters are missing",
                    self.code()
                )
            }
            Self::InvalidBlendState { expected, actual } => {
                write!(
                    formatter,
                    "{}: expected {expected}, got {actual:?}",
                    self.code()
                )
            }
            Self::MissingAlphaWriteMask => {
                write!(formatter, "{}: alpha writes are disabled", self.code())
            }
            Self::UnsupportedOverlayFormat { format } => {
                write!(
                    formatter,
                    "{}: {format:?} has no alpha channel",
                    self.code()
                )
            }
            Self::GpuDeviceUnavailable => {
                write!(formatter, "{}: device creation failed", self.code())
            }
            Self::TooManyLayers {
                capacity,
                requested,
            } => {
                write!(
                    formatter,
                    "{}: requested {requested} layers, capacity is {capacity}",
                    self.code()
                )
            }
        }
    }
}

impl std::error::Error for OverlayError {}

#[inline(always)]
fn in_unit_interval(value: f32) -> bool {
    (0.0..=1.0).contains(&value)
}

#[inline(always)]
fn validate_channel(channel: &'static str, value: f32) -> Result<(), OverlayError> {
    if in_unit_interval(value) {
        return Ok(());
    }
    if !value.is_finite() {
        Err(OverlayError::NonFinite { channel })
    } else {
        Err(OverlayError::OutOfRange { channel, value })
    }
}

#[inline(always)]
fn validate_rgba(values: [f32; 4]) -> Result<(), OverlayError> {
    validate_channel("red", values[0])?;
    validate_channel("green", values[1])?;
    validate_channel("blue", values[2])?;
    validate_channel("alpha", values[3])
}

fn srgb_to_linear(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(channel: f32) -> f32 {
    let channel = channel.clamp(0.0, 1.0);
    if channel <= 0.003_130_8 {
        12.92 * channel
    } else {
        1.055 * channel.powf(1.0 / 2.4) - 0.055
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Srgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Srgba {
    pub const OPAQUE_BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };

    pub fn new(r: f32, g: f32, b: f32, a: f32) -> Result<Self, OverlayError> {
        let color = Self { r, g, b, a };
        color.validate()?;
        Ok(color)
    }

    pub fn validate(self) -> Result<(), OverlayError> {
        validate_rgba([self.r, self.g, self.b, self.a])
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    pub fn to_linear(self) -> Result<LinearRgba, OverlayError> {
        self.validate()?;
        Ok(LinearRgba {
            r: srgb_to_linear(self.r),
            g: srgb_to_linear(self.g),
            b: srgb_to_linear(self.b),
            a: self.a,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearRgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl LinearRgba {
    pub const TRANSPARENT: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
        a: 0.0,
    };

    pub fn new(r: f32, g: f32, b: f32, a: f32) -> Result<Self, OverlayError> {
        let color = Self { r, g, b, a };
        color.validate()?;
        Ok(color)
    }

    pub fn validate(self) -> Result<(), OverlayError> {
        validate_rgba([self.r, self.g, self.b, self.a])
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    pub fn to_srgb(self) -> [f32; 4] {
        [
            linear_to_srgb(self.r),
            linear_to_srgb(self.g),
            linear_to_srgb(self.b),
            self.a.clamp(0.0, 1.0),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlayLayer {
    source: Srgba,
    linear: LinearRgba,
}

impl OverlayLayer {
    pub const EMPTY: Self = Self {
        source: Srgba {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        },
        linear: LinearRgba::TRANSPARENT,
    };

    pub fn new(source: Srgba) -> Result<Self, OverlayError> {
        Ok(Self {
            source,
            linear: source.to_linear()?,
        })
    }

    pub fn source(self) -> Srgba {
        self.source
    }

    pub fn linear(self) -> LinearRgba {
        self.linear
    }

    pub fn validate(self) -> Result<(), OverlayError> {
        self.source.validate()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OverlayStack {
    layers: [OverlayLayer; MAX_LAYERS],
    len: usize,
    validated: bool,
}

impl Default for OverlayStack {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayStack {
    pub fn new() -> Self {
        Self {
            layers: [OverlayLayer::EMPTY; MAX_LAYERS],
            len: 0,
            validated: true,
        }
    }

    pub fn from_layers(layers: &[Srgba]) -> Result<Self, OverlayError> {
        if layers.len() > MAX_LAYERS {
            return Err(OverlayError::TooManyLayers {
                capacity: MAX_LAYERS,
                requested: layers.len(),
            });
        }
        let mut stack = Self::new();
        for &layer in layers {
            stack.push(layer)?;
        }
        Ok(stack)
    }

    pub fn push(&mut self, source: Srgba) -> Result<(), OverlayError> {
        if self.len == MAX_LAYERS {
            return Err(OverlayError::TooManyLayers {
                capacity: MAX_LAYERS,
                requested: self.len + 1,
            });
        }
        self.layers[self.len] = OverlayLayer::new(source)?;
        self.len += 1;
        self.validated = true;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        MAX_LAYERS
    }

    pub fn capacity_bytes(&self) -> usize {
        MAX_INTERMEDIATE_BYTES
    }

    pub fn layers(&self) -> &[OverlayLayer] {
        &self.layers[..self.len]
    }

    pub fn validate(&self) -> Result<(), OverlayError> {
        if self.validated {
            return Ok(());
        }
        self.revalidate()
    }

    pub fn revalidate(&self) -> Result<(), OverlayError> {
        for layer in self.layers() {
            layer.source.validate()?;
            layer.linear.validate()?;
        }
        Ok(())
    }

    pub fn composite(
        &self,
        background: LinearRgba,
        order: OverlayOrder,
    ) -> Result<LinearRgba, OverlayError> {
        background.validate()?;
        self.validate()?;
        Ok(self.composite_unchecked(background, order))
    }

    pub fn composite_srgb(
        &self,
        background: Srgba,
        order: OverlayOrder,
    ) -> Result<[f32; 4], OverlayError> {
        let background = background.to_linear()?;
        Ok(self.composite(background, order)?.to_srgb())
    }

    pub(crate) fn composite_unchecked(
        &self,
        background: LinearRgba,
        order: OverlayOrder,
    ) -> LinearRgba {
        match order {
            OverlayOrder::BottomToTop => {
                let mut destination = Premultiplied::from_straight(background);
                for layer in self.layers() {
                    destination = Premultiplied::from_straight(layer.linear).over(destination);
                }
                destination.into_straight()
            }
            OverlayOrder::TopToBottom => {
                let mut destination = Premultiplied::TRANSPARENT;
                for layer in self.layers().iter().rev() {
                    destination = destination.over(Premultiplied::from_straight(layer.linear));
                }
                destination
                    .over(Premultiplied::from_straight(background))
                    .into_straight()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Premultiplied {
    rgb: [f32; 3],
    a: f32,
}

impl Premultiplied {
    const TRANSPARENT: Self = Self {
        rgb: [0.0; 3],
        a: 0.0,
    };

    fn from_straight(color: LinearRgba) -> Self {
        Self {
            rgb: [color.r * color.a, color.g * color.a, color.b * color.a],
            a: color.a,
        }
    }

    fn over(self, destination: Self) -> Self {
        let remaining = 1.0 - self.a;
        Self {
            rgb: [
                self.rgb[0] + destination.rgb[0] * remaining,
                self.rgb[1] + destination.rgb[1] * remaining,
                self.rgb[2] + destination.rgb[2] * remaining,
            ],
            a: self.a + destination.a * remaining,
        }
    }

    fn into_straight(self) -> LinearRgba {
        if self.a <= 0.0 {
            return LinearRgba::TRANSPARENT;
        }
        LinearRgba {
            r: (self.rgb[0] / self.a).clamp(0.0, 1.0),
            g: (self.rgb[1] / self.a).clamp(0.0, 1.0),
            b: (self.rgb[2] / self.a).clamp(0.0, 1.0),
            a: self.a.clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlendRequest {
    pub color: Option<BlendComponent>,
    pub alpha: Option<BlendComponent>,
}

impl BlendRequest {
    pub const fn complete(color: BlendComponent, alpha: BlendComponent) -> Self {
        Self {
            color: Some(color),
            alpha: Some(alpha),
        }
    }
}

pub fn validate_blend_state(
    state: Option<BlendState>,
    order: OverlayOrder,
) -> Result<BlendState, OverlayError> {
    let Some(state) = state else {
        return Err(OverlayError::MissingBlendState);
    };
    let required = order.required_blend();
    if state != required {
        return Err(OverlayError::InvalidBlendState {
            expected: order.expected_blend(),
            actual: state,
        });
    }
    Ok(state)
}

pub fn validate_blend_request(
    request: BlendRequest,
    order: OverlayOrder,
) -> Result<BlendState, OverlayError> {
    let color = request
        .color
        .ok_or(OverlayError::MissingBlendParameter { parameter: "color" })?;
    let alpha = request
        .alpha
        .ok_or(OverlayError::MissingBlendParameter { parameter: "alpha" })?;
    validate_blend_state(Some(BlendState { color, alpha }), order)
}

pub fn validate_color_target(
    target: &ColorTargetState,
    order: OverlayOrder,
) -> Result<BlendState, OverlayError> {
    let blend = validate_blend_state(target.blend, order)?;
    if !target.write_mask.contains(ColorWrites::ALPHA) {
        return Err(OverlayError::MissingAlphaWriteMask);
    }
    if order == OverlayOrder::TopToBottom && !format_has_alpha(target.format) {
        return Err(OverlayError::UnsupportedOverlayFormat {
            format: target.format,
        });
    }
    Ok(blend)
}

pub fn overlay_color_target(
    format: TextureFormat,
    order: OverlayOrder,
) -> Result<ColorTargetState, OverlayError> {
    let target = ColorTargetState {
        format,
        blend: Some(order.required_blend()),
        write_mask: ColorWrites::ALL,
    };
    validate_color_target(&target, order)?;
    Ok(target)
}

fn format_has_alpha(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rgb10a2Uint
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::Rgba16Unorm
            | TextureFormat::Rgba16Snorm
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgba32Sint
            | TextureFormat::Rgba32Float
    )
}

fn srgb_to_linear_f64(channel: f64) -> f64 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_f64(channel: f64) -> f64 {
    let channel = channel.clamp(0.0, 1.0);
    if channel <= 0.003_130_8 {
        12.92 * channel
    } else {
        1.055 * channel.powf(1.0 / 2.4) - 0.055
    }
}

#[derive(Clone, Copy, Debug)]
struct PremultipliedF64 {
    rgb: [f64; 3],
    a: f64,
}

impl PremultipliedF64 {
    const TRANSPARENT: Self = Self {
        rgb: [0.0; 3],
        a: 0.0,
    };

    fn from_srgb(color: [f64; 4]) -> Self {
        let rgb = [
            srgb_to_linear_f64(color[0]) * color[3],
            srgb_to_linear_f64(color[1]) * color[3],
            srgb_to_linear_f64(color[2]) * color[3],
        ];
        Self { rgb, a: color[3] }
    }

    fn over(self, destination: Self) -> Self {
        let remaining = 1.0 - self.a;
        Self {
            rgb: [
                self.rgb[0] + destination.rgb[0] * remaining,
                self.rgb[1] + destination.rgb[1] * remaining,
                self.rgb[2] + destination.rgb[2] * remaining,
            ],
            a: self.a + destination.a * remaining,
        }
    }

    fn into_srgb(self) -> [f64; 4] {
        if self.a <= 0.0 {
            return [0.0; 4];
        }
        [
            linear_to_srgb_f64(self.rgb[0] / self.a),
            linear_to_srgb_f64(self.rgb[1] / self.a),
            linear_to_srgb_f64(self.rgb[2] / self.a),
            self.a.clamp(0.0, 1.0),
        ]
    }
}

pub fn reference_composite_srgb(
    background: [f32; 4],
    layers: &[[f32; 4]],
    order: OverlayOrder,
) -> [f64; 4] {
    let background = background.map(f64::from);
    let background = PremultipliedF64::from_srgb(background);
    match order {
        OverlayOrder::BottomToTop => {
            let mut destination = background;
            for layer in layers {
                destination = PremultipliedF64::from_srgb(layer.map(f64::from)).over(destination);
            }
            destination.into_srgb()
        }
        OverlayOrder::TopToBottom => {
            let mut destination = PremultipliedF64::TRANSPARENT;
            for layer in layers.iter().rev() {
                destination = destination.over(PremultipliedF64::from_srgb(layer.map(f64::from)));
            }
            destination.over(background).into_srgb()
        }
    }
}

pub fn legacy_composite_srgb(
    background: [f32; 4],
    layers: &[[f32; 4]],
    order: OverlayOrder,
) -> [f32; 4] {
    fn premultiply(color: [f32; 4]) -> [f32; 4] {
        [
            color[0] * color[3],
            color[1] * color[3],
            color[2] * color[3],
            color[3],
        ]
    }

    fn over(source: [f32; 4], destination: [f32; 4]) -> [f32; 4] {
        let remaining = 1.0 - source[3];
        [
            source[0] + destination[0] * remaining,
            source[1] + destination[1] * remaining,
            source[2] + destination[2] * remaining,
            source[3] + destination[3] * remaining,
        ]
    }

    fn into_straight(color: [f32; 4]) -> [f32; 4] {
        if color[3] <= 0.0 {
            return [0.0; 4];
        }
        [
            color[0] / color[3],
            color[1] / color[3],
            color[2] / color[3],
            color[3],
        ]
    }

    let background = premultiply(background);
    match order {
        OverlayOrder::BottomToTop => {
            let mut destination = background;
            for layer in layers {
                destination = over(premultiply(*layer), destination);
            }
            into_straight(destination)
        }
        OverlayOrder::TopToBottom => {
            let mut destination = [0.0; 4];
            for layer in layers.iter().rev() {
                destination = over(destination, premultiply(*layer));
            }
            into_straight(over(destination, background))
        }
    }
}
