use std::fmt;

pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_DIMENSION: u32 = 1024;
pub const MAX_VERTICES: usize = 1024;
pub const VERTEX_STRIDE: u32 = 28;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Rgba8Unorm,
    Bgra8Unorm,
}

impl OutputFormat {
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Rgba8Unorm => 0,
            Self::Bgra8Unorm => 1,
        }
    }

    pub fn from_u8(value: u8) -> Result<Self, DescriptorError> {
        match value {
            0 => Ok(Self::Rgba8Unorm),
            1 => Ok(Self::Bgra8Unorm),
            other => Err(DescriptorError::InvalidFormat(other)),
        }
    }

    pub fn logical_channel_order(self) -> [usize; 4] {
        match self {
            Self::Rgba8Unorm => [0, 1, 2, 3],
            Self::Bgra8Unorm => [2, 1, 0, 3],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceDescription {
    pub schema_version: u32,
    pub resource_id: u64,
    pub width: u32,
    pub height: u32,
    pub format: OutputFormat,
    pub clear_color: [f32; 4],
    pub vertices: Vec<Vertex>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescriptorError {
    UnsupportedVersion(u32),
    InvalidDimension { field: &'static str, value: u32 },
    InvalidFormat(u8),
    TooManyVertices(usize),
    VertexCountNotTriangleMultiple(usize),
    InvalidVertex { index: usize, reason: &'static str },
    InvalidColor { field: &'static str },
}

impl fmt::Display for DescriptorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(version) => {
                write!(
                    f,
                    "unsupported resource description schema version {version}"
                )
            }
            Self::InvalidDimension { field, value } => {
                write!(f, "{field}={value} is outside 1..={MAX_DIMENSION}")
            }
            Self::InvalidFormat(value) => write!(f, "unknown output format code {value}"),
            Self::TooManyVertices(count) => {
                write!(f, "{count} vertices exceed maximum {MAX_VERTICES}")
            }
            Self::VertexCountNotTriangleMultiple(count) => {
                write!(
                    f,
                    "triangle-list description needs a multiple of three vertices, got {count}"
                )
            }
            Self::InvalidVertex { index, reason } => {
                write!(f, "vertex {index} is invalid: {reason}")
            }
            Self::InvalidColor { field } => {
                write!(
                    f,
                    "{field} contains a non-finite component or a value outside 0..=1"
                )
            }
        }
    }
}

impl std::error::Error for DescriptorError {}

impl ResourceDescription {
    pub fn validate(&self) -> Result<(), DescriptorError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(DescriptorError::UnsupportedVersion(self.schema_version));
        }
        if !(1..=MAX_DIMENSION).contains(&self.width) {
            return Err(DescriptorError::InvalidDimension {
                field: "width",
                value: self.width,
            });
        }
        if !(1..=MAX_DIMENSION).contains(&self.height) {
            return Err(DescriptorError::InvalidDimension {
                field: "height",
                value: self.height,
            });
        }

        let vertex_count = self.vertices.len();
        if vertex_count < 3 {
            return Err(DescriptorError::VertexCountNotTriangleMultiple(
                vertex_count,
            ));
        }
        if vertex_count > MAX_VERTICES {
            return Err(DescriptorError::TooManyVertices(vertex_count));
        }
        if !vertex_count.is_multiple_of(3) {
            return Err(DescriptorError::VertexCountNotTriangleMultiple(
                vertex_count,
            ));
        }

        for (index, vertex) in self.vertices.iter().enumerate() {
            if !vertex.position.iter().all(|value| value.is_finite()) {
                return Err(DescriptorError::InvalidVertex {
                    index,
                    reason: "position contains NaN or infinity",
                });
            }
            if !(-1.0..=1.0).contains(&vertex.position[0])
                || !(-1.0..=1.0).contains(&vertex.position[1])
            {
                return Err(DescriptorError::InvalidVertex {
                    index,
                    reason: "x and y clip coordinates must be in -1..=1",
                });
            }
            if !(0.0..=1.0).contains(&vertex.position[2]) {
                return Err(DescriptorError::InvalidVertex {
                    index,
                    reason: "z clip coordinate must be in 0..=1",
                });
            }
            if !unit_color(&vertex.color) {
                return Err(DescriptorError::InvalidVertex {
                    index,
                    reason: "color components must be finite and in 0..=1",
                });
            }
        }

        if !unit_color(&self.clear_color) {
            return Err(DescriptorError::InvalidColor {
                field: "clear_color",
            });
        }

        Ok(())
    }

    pub fn vertex_bytes(&self) -> u64 {
        (self.vertices.len() * std::mem::size_of::<Vertex>()) as u64
    }

    pub fn encode_canonical(&self, output: &mut Vec<u8>) {
        output.extend_from_slice(b"WRDL");
        push_u32(output, self.schema_version);
        push_u64(output, self.resource_id);
        push_u32(output, self.width);
        push_u32(output, self.height);
        output.push(self.format.as_u8());
        output.extend_from_slice(&[0, 0, 0]);
        for component in self.clear_color {
            push_f32(output, component);
        }
        push_u32(output, self.vertices.len() as u32);
        for vertex in &self.vertices {
            for component in vertex.position {
                push_f32(output, component);
            }
            for component in vertex.color {
                push_f32(output, component);
            }
        }
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, DescriptorError> {
        self.validate()?;
        let mut output = Vec::with_capacity(64 + self.vertices.len() * VERTEX_STRIDE as usize);
        self.encode_canonical(&mut output);
        Ok(output)
    }

    pub fn content_hash(&self) -> Result<u64, DescriptorError> {
        Ok(fnv1a_64(&self.canonical_bytes()?))
    }
}

pub fn unit_color(color: &[f32; 4]) -> bool {
    color
        .iter()
        .all(|component| component.is_finite() && (0.0..=1.0).contains(component))
}

pub fn quantize_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub fn sample_description() -> ResourceDescription {
    let fill = [0.80_f32, 0.20, 0.40, 1.0];
    let vertices = vec![
        Vertex {
            position: [-0.55, -0.55, 0.0],
            color: fill,
        },
        Vertex {
            position: [0.55, -0.55, 0.0],
            color: fill,
        },
        Vertex {
            position: [0.0, 0.55, 0.0],
            color: fill,
        },
    ];
    ResourceDescription {
        schema_version: SCHEMA_VERSION,
        resource_id: 80_371,
        width: 64,
        height: 64,
        format: OutputFormat::Rgba8Unorm,
        clear_color: [0.02, 0.03, 0.06, 1.0],
        vertices,
    }
}

pub fn varied_description(index: u32) -> ResourceDescription {
    let mut description = sample_description();
    description.resource_id = 10_000 + u64::from(index);
    let channel = 0.10 + (index % 10) as f32 * 0.07;
    let fill = [channel, 0.35 + (index % 7) as f32 * 0.08, 0.75, 1.0];
    for vertex in &mut description.vertices {
        vertex.color = fill;
    }
    description
}

fn push_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(output: &mut Vec<u8>, value: f32) {
    output.extend_from_slice(&value.to_bits().to_le_bytes());
}
