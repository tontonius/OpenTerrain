//! wgpu terrain renderer drawing straight into an `NSView`'s Metal layer.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::time::{Duration, Instant};

use glam::{Mat4, Vec3};
use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle, RawDisplayHandle, RawWindowHandle};

/// A heightfield ready for upload: square, `res` × `res` samples.
pub struct Heightfield {
    pub res: u32,
    pub heights: Vec<f32>,
    /// World width in the same unit as the heights.
    pub size: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { yaw: 0.8, pitch: 0.55, distance: 2.6 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Lighting {
    pub sun_azimuth_deg: f32,
    pub sun_elevation_deg: f32,
    pub exaggeration: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// CPU time to acquire, encode, submit and present the last frame.
    pub cpu: Duration,
    /// Time between the last two frames.
    pub interval: Duration,
    pub size: (u32, u32),
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    params: [f32; 4],
}

struct TerrainGpu {
    bind_group: wgpu::BindGroup,
    shadow_bind_group: wgpu::BindGroup,
    /// Sun direction and vertical scale the shadow map was computed for.
    shadow_key: Option<[f32; 4]>,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    res: u32,
    /// Heights to world units at exaggeration 1.
    vertical_scale: f32,
    min: f32,
    max: f32,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    depth: Option<wgpu::TextureView>,
    terrain_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    shadow_layout: wgpu::BindGroupLayout,
    uniform_buffer: wgpu::Buffer,
    terrain: Option<TerrainGpu>,
    last_frame: Option<Instant>,
    /// How many times the shadow map was recomputed.
    pub stats_shadow_passes: u64,
    pub stats: FrameStats,
    pub adapter_name: String,
}

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

impl Renderer {
    /// # Safety
    /// `ns_view` must be a live `NSView` that outlives the renderer.
    pub unsafe fn new(ns_view: NonNull<c_void>) -> anyhow::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(RawDisplayHandle::AppKit(AppKitDisplayHandle::new())),
            raw_window_handle: RawWindowHandle::AppKit(AppKitWindowHandle::new(ns_view)),
        };
        // SAFETY: the caller keeps the view alive for the renderer's lifetime.
        let surface = unsafe { instance.create_surface_unsafe(target)? };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("openterrain"),
            ..Default::default()
        }))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Bgra8UnormSrgb)
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: Default::default(),
        };

        let shader = device.create_shader_module(wgpu::include_wgsl!("terrain.wgsl"));
        let texture_entry = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                texture_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let shadow_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let shadow_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &[Some(&shadow_layout)],
                ..Default::default()
            })),
            module: &shader,
            entry_point: Some("shadow_cs"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            ..Default::default()
        });
        let depth_state = |write: bool, compare| wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(compare),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let terrain_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("terrain_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("terrain_fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(depth_state(true, wgpu::CompareFunction::Less)),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("sky_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("sky_fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(depth_state(false, wgpu::CompareFunction::LessEqual)),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            surface,
            device,
            queue,
            config,
            depth: None,
            terrain_pipeline,
            sky_pipeline,
            shadow_pipeline,
            bind_group_layout,
            shadow_layout,
            uniform_buffer,
            terrain: None,
            last_frame: None,
            stats_shadow_passes: 0,
            stats: FrameStats::default(),
            adapter_name,
        })
    }

    pub fn set_heightfield(&mut self, field: &Heightfield) {
        let res = field.res;
        let texture_descriptor = |res| wgpu::TextureDescriptor {
            label: Some("heights"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let texture = self.device.create_texture(&texture_descriptor(res));
        self.queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&field.heights),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(res * 4),
                rows_per_image: Some(res),
            },
            texture.size(),
        );
        let view = texture.create_view(&Default::default());
        let shadow = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            ..texture_descriptor(res)
        });
        let shadow_view = shadow.create_view(&Default::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            ],
        });
        let shadow_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &self.shadow_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&shadow_view) },
            ],
        });

        // One vertex per heightmap sample, up to 1024 per side.
        let n = res.min(1024);
        let mut vertices = Vec::with_capacity((n * n) as usize);
        for y in 0..n {
            for x in 0..n {
                vertices.push([x as f32 / (n - 1) as f32, y as f32 / (n - 1) as f32]);
            }
        }
        let mut indices = Vec::with_capacity(((n - 1) * (n - 1) * 6) as usize);
        for y in 0..n - 1 {
            for x in 0..n - 1 {
                let i = y * n + x;
                indices.extend_from_slice(&[i, i + n, i + 1, i + 1, i + n, i + n + 1]);
            }
        }
        use wgpu::util::DeviceExt as _;
        let vertex_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grid indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let (min, max) = field
            .heights
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &h| (lo.min(h), hi.max(h)));
        self.terrain = Some(TerrainGpu {
            bind_group,
            shadow_bind_group,
            shadow_key: None,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            res,
            vertical_scale: 2.0 / field.size,
            min,
            max,
        });
    }

    fn resize(&mut self, width: u32, height: u32) {
        if (self.config.width, self.config.height) == (width, height) && self.depth.is_some() {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth = Some(depth.create_view(&Default::default()));
    }

    /// Render one frame at `width` × `height` device pixels and present it.
    pub fn render(&mut self, width: u32, height: u32, camera: Camera, lighting: Lighting) -> anyhow::Result<()> {
        let start = Instant::now();
        let (width, height) = (width.max(1), height.max(1));
        self.resize(width, height);
        let Some(terrain) = &mut self.terrain else { return Ok(()) };

        let eye = Vec3::new(
            camera.distance * camera.pitch.cos() * camera.yaw.cos(),
            camera.distance * camera.pitch.sin(),
            camera.distance * camera.pitch.cos() * camera.yaw.sin(),
        );
        let view = Mat4::look_at_rh(eye, Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(45f32.to_radians(), width as f32 / height as f32, 0.01, 50.0);
        let view_proj = proj * view;
        let (az, el) = (lighting.sun_azimuth_deg.to_radians(), lighting.sun_elevation_deg.to_radians());
        let sun = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize();
        let uniforms = Uniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            cam_pos: eye.extend(1.0).to_array(),
            sun_dir: sun.extend(if std::env::var_os("OT_NO_SHADOWS").is_some() { 0.0 } else { 1.0 }).to_array(),
            params: [
                terrain.vertical_scale * lighting.exaggeration,
                terrain.res as f32,
                terrain.min,
                terrain.max,
            ],
        };
        self.queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            other => {
                // Outdated or lost: reconfigure and skip this frame.
                self.surface.configure(&self.device, &self.config);
                anyhow::bail!("surface not ready: {other:?}");
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let shadow_key = [uniforms.sun_dir[0], uniforms.sun_dir[1], uniforms.sun_dir[2], uniforms.params[0]];
        if terrain.shadow_key != Some(shadow_key) {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &terrain.shadow_bind_group, &[]);
            pass.dispatch_workgroups(terrain.res.div_ceil(8), terrain.res.div_ceil(8), 1);
            terrain.shadow_key = Some(shadow_key);
            self.stats_shadow_passes += 1;
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("terrain"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth.as_ref().expect("resized above"),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_bind_group(0, &terrain.bind_group, &[]);
            pass.set_pipeline(&self.terrain_pipeline);
            pass.set_vertex_buffer(0, terrain.vertex_buffer.slice(..));
            pass.set_index_buffer(terrain.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..terrain.index_count, 0, 0..1);
            pass.set_pipeline(&self.sky_pipeline);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);

        let now = Instant::now();
        self.stats = FrameStats {
            cpu: now - start,
            interval: self.last_frame.map_or(Duration::ZERO, |t| now - t),
            size: (width, height),
        };
        self.last_frame = Some(now);
        Ok(())
    }
}
