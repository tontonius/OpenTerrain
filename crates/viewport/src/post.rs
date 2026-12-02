//! After the terrain and sky are drawn: bloom, then tonemapping to the
//! screen (see `post.wgsl`).

/// Format of the HDR target the terrain and sky draw to.
pub(crate) const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The most halvings bloom goes through: the glare reaches about 1/32 of
/// the frame.
const MAX_LEVELS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PassUniform {
    texel: [f32; 4],
}

/// Targets and bind groups for one frame size.
struct Sized {
    size: (u32, u32),
    hdr: wgpu::TextureView,
    /// Each bloom level, half the size of the one before, the first half
    /// the frame's.
    levels: Vec<wgpu::TextureView>,
    /// Halving into each level (from the frame, then from the level above).
    down: Vec<wgpu::BindGroup>,
    /// Blurring each level up into the one above, from the smallest.
    up: Vec<wgpu::BindGroup>,
    composite: wgpu::BindGroup,
}

pub(crate) struct Post {
    downsample: wgpu::RenderPipeline,
    upsample: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    composite_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    sized: Option<Sized>,
}

/// How the HDR image is turned into screen colours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tonemap {
    /// None: masks shown flat, whose colours are values.
    None,
    /// Filmic (AgX): bright light rolls off smoothly to white.
    #[default]
    Filmic,
    /// The older ACES fit: punchier, but bright light clips.
    Aces,
}

impl Post {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, sampler: &wgpu::Sampler) -> Self {
        let module = device.create_shader_module(wgpu::include_wgsl!("post.wgsl"));
        let pipeline = |label, entry, format: wgpu::TextureFormat, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("fullscreen_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        Self {
            downsample: pipeline("bloom down", "downsample_fs", HDR_FORMAT, None),
            upsample: pipeline("bloom up", "upsample_fs", HDR_FORMAT, Some(add)),
            composite: pipeline("composite", "composite_fs", format, None),
            composite_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("composite"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: sampler.clone(),
            sized: None,
        }
    }

    /// The HDR target for a frame of `size`, made (with the bloom levels)
    /// when the size changes.
    pub fn hdr_view(&mut self, device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            self.sized = Some(self.make(device, size));
        }
        self.sized.as_ref().expect("made above").hdr.clone()
    }

    fn make(&self, device: &wgpu::Device, size: (u32, u32)) -> Sized {
        let texture = |label, (w, h): (u32, u32), mips| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let hdr = texture("hdr", size, 1).create_view(&Default::default());
        let half = ((size.0 / 2).max(1), (size.1 / 2).max(1));
        let mut count = 1;
        while count < MAX_LEVELS && (half.0 >> count) >= 8 && (half.1 >> count) >= 8 {
            count += 1;
        }
        let bloom = texture("bloom", half, count);
        let levels: Vec<wgpu::TextureView> = (0..count)
            .map(|level| {
                bloom.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let level_size = |level: u32| ((half.0 >> level).max(1), (half.1 >> level).max(1));
        let group = |pipeline: &wgpu::RenderPipeline, src: &wgpu::TextureView, texel: [f32; 4]| {
            use wgpu::util::DeviceExt as _;
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bloom pass"),
                contents: bytemuck::bytes_of(&PassUniform { texel }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom pass"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            })
        };
        let down = (0..count)
            .map(|level| {
                let (src, src_size, first) =
                    if level == 0 { (&hdr, size, 1.0) } else { (&levels[level as usize - 1], level_size(level - 1), 0.0) };
                group(
                    &self.downsample,
                    src,
                    [1.0 / src_size.0.max(1) as f32, 1.0 / src_size.1.max(1) as f32, first, 0.0],
                )
            })
            .collect();
        let up = (1..count)
            .rev()
            .map(|level| {
                let s = level_size(level);
                group(&self.upsample, &levels[level as usize], [1.0 / s.0 as f32, 1.0 / s.1 as f32, 0.0, 1.0])
            })
            .collect();
        let composite = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("composite"),
            layout: &self.composite.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hdr) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&levels[0]) },
                wgpu::BindGroupEntry { binding: 5, resource: self.composite_buffer.as_entire_binding() },
            ],
        });
        Sized { size, hdr, levels, down, up, composite }
    }

    /// Bloom (at `bloom` strength, 0 for none) and tonemap the HDR target
    /// into `target`. Call [`Post::hdr_view`] for the frame first.
    pub fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        bloom: f32,
        tonemap: Tonemap,
    ) {
        let Some(s) = &self.sized else { return };
        let pass = |encoder: &mut wgpu::CommandEncoder,
                    label,
                    view: &wgpu::TextureView,
                    load,
                    pipeline: &wgpu::RenderPipeline,
                    group: &wgpu::BindGroup| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        let bloom = if tonemap == Tonemap::None { 0.0 } else { bloom.max(0.0) };
        if bloom > 0.0 {
            let clear = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
            for (level, group) in s.down.iter().enumerate() {
                pass(encoder, "bloom down", &s.levels[level], clear, &self.downsample, group);
            }
            let count = s.levels.len();
            for (i, group) in s.up.iter().enumerate() {
                // From the smallest level into the one above it.
                let into = count - 2 - i;
                pass(encoder, "bloom up", &s.levels[into], wgpu::LoadOp::Load, &self.upsample, group);
            }
        }
        let mode = match tonemap {
            Tonemap::None => 0.0,
            Tonemap::Filmic => 1.0,
            Tonemap::Aces => 2.0,
        };
        queue.write_buffer(
            &self.composite_buffer,
            0,
            bytemuck::cast_slice(&[bloom, mode, s.levels.len() as f32, 0.0]),
        );
        pass(encoder, "composite", target, wgpu::LoadOp::Clear(wgpu::Color::BLACK), &self.composite, &s.composite);
    }
}
