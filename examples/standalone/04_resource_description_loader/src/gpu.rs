use std::sync::Arc;
use std::sync::mpsc;

use wgpu::util::DeviceExt;

use crate::cache::DescriptionCache;
use crate::descriptor::{
    DescriptorError, OutputFormat, ResourceDescription, VERTEX_STRIDE, Vertex, fnv1a_64,
    quantize_unorm8,
};

pub const SHADER_SOURCE: &str = include_str!("quad.wgsl");

#[derive(Debug)]
pub enum LoaderError {
    Descriptor(DescriptorError),
    Adapter(String),
    Device(String),
    Render(String),
}

impl std::fmt::Display for LoaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Descriptor(error) => write!(f, "{error}"),
            Self::Adapter(error) => write!(f, "adapter request failed: {error}"),
            Self::Device(error) => write!(f, "device request failed: {error}"),
            Self::Render(error) => write!(f, "GPU render/readback failed: {error}"),
        }
    }
}

impl std::error::Error for LoaderError {}

impl From<DescriptorError> for LoaderError {
    fn from(value: DescriptorError) -> Self {
        Self::Descriptor(value)
    }
}

#[derive(Clone)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
    pipeline_rgba8: wgpu::RenderPipeline,
    pipeline_bgra8: wgpu::RenderPipeline,
}

impl GpuContext {
    pub fn new() -> Result<Self, LoaderError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|error| LoaderError::Adapter(error.to_string()))?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("resource-description-loader"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|error| LoaderError::Device(error.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("deterministic-resource-quad"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SHADER_SOURCE)),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("deterministic-resource-quad-layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline_rgba8 = create_pipeline(
            &device,
            &shader,
            &pipeline_layout,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let pipeline_bgra8 = create_pipeline(
            &device,
            &shader,
            &pipeline_layout,
            wgpu::TextureFormat::Bgra8Unorm,
        );

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_name: format!("{:?}", adapter_info.name),
            backend: format!("{:?}", adapter_info.backend),
            pipeline_rgba8,
            pipeline_bgra8,
        })
    }

    fn pipeline(&self, format: OutputFormat) -> &wgpu::RenderPipeline {
        match format {
            OutputFormat::Rgba8Unorm => &self.pipeline_rgba8,
            OutputFormat::Bgra8Unorm => &self.pipeline_bgra8,
        }
    }
}

const VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 12,
        shader_location: 1,
    },
];

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: u64::from(VERTEX_STRIDE),
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_ATTRIBUTES,
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let vertex_layout = vertex_layout();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("deterministic-resource-quad-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vertex_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fragment_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

pub struct LoadedResource {
    pub description: ResourceDescription,
    pub hash: u64,
    pub vertex_buffer: wgpu::Buffer,
    pub vertex_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoaderStats {
    pub loads: u64,
    pub cached_entries: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub tracked_vertex_bytes: u64,
    pub canonical_bytes: u64,
}

pub struct ResourceLoader {
    context: GpuContext,
    cache: DescriptionCache<LoadedResource>,
    loads: u64,
    tracked_vertex_bytes: u64,
}

impl ResourceLoader {
    pub fn new(context: GpuContext) -> Self {
        Self {
            context,
            cache: DescriptionCache::new(),
            loads: 0,
            tracked_vertex_bytes: 0,
        }
    }

    pub fn context(&self) -> &GpuContext {
        &self.context
    }

    pub fn load(
        &mut self,
        description: &ResourceDescription,
    ) -> Result<Arc<LoadedResource>, LoaderError> {
        description.validate()?;

        if let Some(cached) = self.cache.get(description) {
            self.loads += 1;
            self.cache.record_hit();
            return Ok(cached);
        }

        let vertex_bytes = description.vertex_bytes();
        let vertex_buffer =
            self.context
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("resource-{}-vertices", description.resource_id)),
                    contents: bytemuck::cast_slice(&description.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
        let hash = description.content_hash()?;
        let loaded = Arc::new(LoadedResource {
            description: description.clone(),
            hash,
            vertex_buffer,
            vertex_bytes,
        });

        self.cache.insert(description.clone(), Arc::clone(&loaded));
        self.loads += 1;
        self.tracked_vertex_bytes += vertex_bytes;
        Ok(loaded)
    }

    pub fn stats(&self) -> LoaderStats {
        let cache_stats = self.cache.stats();
        LoaderStats {
            loads: self.loads,
            cached_entries: cache_stats.entries,
            cache_hits: cache_stats.hits,
            cache_misses: cache_stats.misses,
            tracked_vertex_bytes: self.tracked_vertex_bytes,
            canonical_bytes: cache_stats.canonical_bytes,
        }
    }
}

pub struct DirectLoad {
    pub vertex_buffer: wgpu::Buffer,
    pub pipeline: wgpu::RenderPipeline,
    pub shader: wgpu::ShaderModule,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub vertex_bytes: u64,
}

pub fn load_direct(
    context: &GpuContext,
    description: &ResourceDescription,
) -> Result<DirectLoad, LoaderError> {
    description.validate()?;

    let shader = context
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("baseline-resource-shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(SHADER_SOURCE)),
        });
    let pipeline_layout = context
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("baseline-resource-layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
    let format = match description.format {
        OutputFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        OutputFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
    };
    let pipeline = create_pipeline(&context.device, &shader, &pipeline_layout, format);
    let vertex_bytes = description.vertex_bytes();
    let vertex_buffer = context
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("baseline-resource-vertices"),
            contents: bytemuck::cast_slice(&description.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

    Ok(DirectLoad {
        vertex_buffer,
        pipeline,
        shader,
        pipeline_layout,
        vertex_bytes,
    })
}

#[derive(Debug, Clone)]
pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    pub format: OutputFormat,
    pub row_pitch: u32,
    pub pixels: Vec<u8>,
}

pub fn render_resource(
    context: &GpuContext,
    loaded: &LoadedResource,
) -> Result<RenderedImage, LoaderError> {
    let description = &loaded.description;
    let width = description.width;
    let height = description.height;
    let texture_format = match description.format {
        OutputFormat::Rgba8Unorm => wgpu::TextureFormat::Rgba8Unorm,
        OutputFormat::Bgra8Unorm => wgpu::TextureFormat::Bgra8Unorm,
    };
    let row_pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer_size = u64::from(row_pitch) * u64::from(height);

    let texture = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(&format!("resource-{}-target", description.resource_id)),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: texture_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("resource-readback"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("resource-render-encoder"),
        });
    {
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("resource-render-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: f64::from(description.clear_color[0]),
                        g: f64::from(description.clear_color[1]),
                        b: f64::from(description.clear_color[2]),
                        a: f64::from(description.clear_color[3]),
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        render_pass.set_pipeline(context.pipeline(description.format));
        render_pass.set_vertex_buffer(0, loaded.vertex_buffer.slice(..));
        render_pass.draw(0..description.vertices.len() as u32, 0..1);
    }

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_pitch),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    context.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    context
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| LoaderError::Render(error.to_string()))?;
    let map_result = receiver
        .recv()
        .map_err(|error| LoaderError::Render(error.to_string()))?;
    map_result.map_err(|error| LoaderError::Render(error.to_string()))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|error| LoaderError::Render(error.to_string()))?;
    let compact_row = (width * 4) as usize;
    let mut pixels = vec![0_u8; compact_row * height as usize];
    for row in 0..height as usize {
        let source_start = row * row_pitch as usize;
        let destination_start = row * compact_row;
        pixels[destination_start..destination_start + compact_row]
            .copy_from_slice(&mapped[source_start..source_start + compact_row]);
    }
    drop(mapped);
    readback.unmap();

    Ok(RenderedImage {
        width,
        height,
        format: description.format,
        row_pitch: compact_row as u32,
        pixels,
    })
}

pub fn image_hash(image: &RenderedImage) -> u64 {
    fnv1a_64(&image.pixels)
}

pub fn logical_pixel(image: &RenderedImage, x: u32, y: u32) -> [u8; 4] {
    let offset = ((y * image.width + x) * 4) as usize;
    let raw = [
        image.pixels[offset],
        image.pixels[offset + 1],
        image.pixels[offset + 2],
        image.pixels[offset + 3],
    ];
    let order = image.format.logical_channel_order();
    [raw[order[0]], raw[order[1]], raw[order[2]], raw[order[3]]]
}

pub fn quantized_color(color: [f32; 4]) -> [u8; 4] {
    [
        quantize_unorm8(color[0]),
        quantize_unorm8(color[1]),
        quantize_unorm8(color[2]),
        quantize_unorm8(color[3]),
    ]
}

pub fn raw_color_for_format(color: [u8; 4], format: OutputFormat) -> [u8; 4] {
    let order = format.logical_channel_order();
    [
        color[order[0]],
        color[order[1]],
        color[order[2]],
        color[order[3]],
    ]
}

pub fn count_logical_color(image: &RenderedImage, expected: [u8; 4]) -> usize {
    let mut count = 0;
    for y in 0..image.height {
        for x in 0..image.width {
            if logical_pixel(image, x, y) == expected {
                count += 1;
            }
        }
    }
    count
}

pub fn corners_match_clear(image: &RenderedImage, description: &ResourceDescription) -> bool {
    let expected_logical = quantized_color(description.clear_color);
    let expected_raw = raw_color_for_format(expected_logical, image.format);
    let corners = [
        (0, 0),
        (image.width - 1, 0),
        (0, image.height - 1),
        (image.width - 1, image.height - 1),
    ];
    corners.into_iter().all(|(x, y)| {
        let offset = ((y * image.width + x) * 4) as usize;
        image.pixels[offset..offset + 4] == expected_raw
    })
}

pub fn vertex_byte_slice(vertices: &[Vertex]) -> &[u8] {
    bytemuck::cast_slice(vertices)
}
