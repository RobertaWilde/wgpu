use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::overlay::{
    LinearRgba, OverlayError, OverlayOrder, OverlayStack, overlay_color_target,
    validate_color_target,
};

pub const OVERLAY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const TARGET_SIZE: u32 = 1;
const READBACK_BYTES: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ColorUniform {
    value: [f32; 4],
}

pub struct GpuOverlay {
    adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    layer_pipeline: wgpu::RenderPipeline,
    background_pipeline: wgpu::RenderPipeline,
    copy_pipeline: Option<wgpu::RenderPipeline>,
    background_bind_group: wgpu::BindGroup,
    layer_bind_groups: Vec<wgpu::BindGroup>,
    copy_bind_group: Option<wgpu::BindGroup>,
    _layer_buffers: Vec<wgpu::Buffer>,
    target: wgpu::Texture,
    target_view: wgpu::TextureView,
    _overlay: Option<wgpu::Texture>,
    order: OverlayOrder,
    _background_buffer: wgpu::Buffer,
}

impl std::fmt::Debug for GpuOverlay {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuOverlay")
            .field("adapter_info", &self.adapter_info)
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

impl GpuOverlay {
    pub fn new(
        stack: &OverlayStack,
        background: LinearRgba,
        order: OverlayOrder,
    ) -> Result<Option<Self>, OverlayError> {
        stack.validate()?;
        background.validate()?;
        let target_state = overlay_color_target(OVERLAY_FORMAT, order)?;
        validate_color_target(&target_state, order)?;

        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .ok()
        else {
            return Ok(None);
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("overlay color validation device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults(),
            default_queue: wgpu::QueueDescriptor { label: None },
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|_| OverlayError::GpuDeviceUnavailable)?;

        let shader = device.create_shader_module(wgpu::include_wgsl!("overlay.wgsl"));
        let copy_shader = device.create_shader_module(wgpu::include_wgsl!("copy.wgsl"));

        let layer_pipeline = create_pipeline(
            &device,
            "overlay layer pipeline",
            &shader,
            "fs_layer",
            &target_state,
        );
        let background_state = wgpu::ColorTargetState {
            format: OVERLAY_FORMAT,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let background_pipeline = create_pipeline(
            &device,
            "overlay background pipeline",
            &shader,
            "fs_background",
            &background_state,
        );
        let copy_pipeline = (order == OverlayOrder::TopToBottom).then(|| {
            let resolve_state = overlay_color_target(OVERLAY_FORMAT, OverlayOrder::BottomToTop)
                .expect("overlay resolve target is valid");
            create_pipeline(
                &device,
                "overlay resolve pipeline",
                &copy_shader,
                "fs_copy",
                &resolve_state,
            )
        });

        let background_buffer = color_buffer(&device, "overlay background", background.to_array());
        let background_bind_group = create_color_bind_group(
            &device,
            "overlay background bind group",
            &background_pipeline.get_bind_group_layout(0),
            &background_buffer,
        );

        let mut layer_buffers = Vec::with_capacity(stack.len());
        let mut layer_bind_groups = Vec::with_capacity(stack.len());
        let layer_layout = layer_pipeline.get_bind_group_layout(0);
        let ordered_layers: Vec<_> = match order {
            OverlayOrder::BottomToTop => stack.layers().iter().collect(),
            OverlayOrder::TopToBottom => stack.layers().iter().rev().collect(),
        };
        for (index, layer) in ordered_layers.iter().enumerate() {
            let linear = layer.linear();
            let buffer = color_buffer(
                &device,
                &format!("overlay layer {index}"),
                [
                    linear.r * linear.a,
                    linear.g * linear.a,
                    linear.b * linear.a,
                    linear.a,
                ],
            );
            let bind_group = create_color_bind_group(
                &device,
                &format!("overlay layer bind group {index}"),
                &layer_layout,
                &buffer,
            );
            layer_buffers.push(buffer);
            layer_bind_groups.push(bind_group);
        }

        let target = create_texture(
            &device,
            "overlay scene target",
            OVERLAY_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

        let overlay = (order == OverlayOrder::TopToBottom).then(|| {
            create_texture(
                &device,
                "bounded overlay intermediate",
                OVERLAY_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
        });
        let copy_bind_group = overlay.as_ref().map(|texture| {
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("overlay resolve bind group"),
                layout: &copy_pipeline.as_ref().unwrap().get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                }],
            })
        });

        Ok(Some(Self {
            adapter_info: adapter.get_info(),
            device,
            queue,
            layer_pipeline,
            background_pipeline,
            copy_pipeline,
            background_bind_group,
            layer_bind_groups,
            copy_bind_group,
            _layer_buffers: layer_buffers,
            target,
            target_view,
            _overlay: overlay,
            order,
            _background_buffer: background_buffer,
        }))
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    pub fn intermediate_bytes(&self) -> u64 {
        match self.order {
            OverlayOrder::BottomToTop => 0,
            OverlayOrder::TopToBottom => 4 * u64::from(TARGET_SIZE) * u64::from(TARGET_SIZE),
        }
    }

    pub fn render(&self) -> Vec<u8> {
        let readback = self.create_readback();
        self.render_with(&readback)
    }

    pub fn render_with(&self, readback: &wgpu::Buffer) -> Vec<u8> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay color validation frame"),
            });

        match self.order {
            OverlayOrder::BottomToTop => self.encode_bottom_to_top(&mut encoder),
            OverlayOrder::TopToBottom => self.encode_top_to_bottom(&mut encoder),
        }

        copy_target_to_buffer(&self.target, readback, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
        self.map_readback(readback)
    }

    pub fn submit_frame(&self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay color validation submission"),
            });
        match self.order {
            OverlayOrder::BottomToTop => self.encode_bottom_to_top(&mut encoder),
            OverlayOrder::TopToBottom => self.encode_top_to_bottom(&mut encoder),
        }
        self.queue.submit(Some(encoder.finish()));
    }

    pub fn read_target(&self, readback: &wgpu::Buffer) -> Vec<u8> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("overlay color validation readback"),
            });
        copy_target_to_buffer(&self.target, readback, &mut encoder);
        self.queue.submit(Some(encoder.finish()));
        self.map_readback(readback)
    }

    pub fn create_readback(&self) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay readback"),
            size: READBACK_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn map_readback(&self, readback: &wgpu::Buffer) -> Vec<u8> {
        let slice = readback.slice(0..4);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("failed to poll overlay readback");
        let data = slice
            .get_mapped_range()
            .expect("failed to map overlay readback")
            .to_vec();
        readback.unmap();
        data
    }

    fn encode_bottom_to_top(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("overlay bottom-to-top pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.background_pipeline);
        pass.set_bind_group(0, &self.background_bind_group, &[]);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&self.layer_pipeline);
        for bind_group in &self.layer_bind_groups {
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn encode_top_to_bottom(&self, encoder: &mut wgpu::CommandEncoder) {
        let overlay = self._overlay.as_ref().expect("missing overlay texture");
        let overlay_view = overlay.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay top-to-bottom accumulation"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &overlay_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.layer_pipeline);
            for bind_group in &self.layer_bind_groups {
                pass.set_bind_group(0, bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay top-to-bottom resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.background_pipeline);
            pass.set_bind_group(0, &self.background_bind_group, &[]);
            pass.draw(0..3, 0..1);
            pass.set_pipeline(self.copy_pipeline.as_ref().expect("missing copy pipeline"));
            pass.set_bind_group(
                0,
                self.copy_bind_group
                    .as_ref()
                    .expect("missing copy bind group"),
                &[],
            );
            pass.draw(0..3, 0..1);
        }
    }
}

fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    fragment_entry: &str,
    target: &wgpu::ColorTargetState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(target.clone())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn color_buffer(device: &wgpu::Device, label: &str, color: [f32; 4]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::bytes_of(&ColorUniform { value: color }),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn create_color_bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

fn create_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

fn copy_target_to_buffer(
    texture: &wgpu::Texture,
    buffer: &wgpu::Buffer,
    encoder: &mut wgpu::CommandEncoder,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
        },
        wgpu::Extent3d {
            width: TARGET_SIZE,
            height: TARGET_SIZE,
            depth_or_array_layers: 1,
        },
    );
}
