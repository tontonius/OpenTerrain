//! Real-time terrain viewport on wgpu.
//!
//! [`Viewport`] draws a heightfield with geometry-clipmap LOD (see
//! [`clipmap`]), a slope- and height-based material (or a colour map from the
//! graph), a soft sun shadow map, sky and aerial haze. It records into a
//! caller's command encoder and renders to any texture view, so a UI host
//! (GPUI, egui, a test harness) only provides the target.
//!
//! The device must support [`REQUIRED_FEATURES`]. Heights can come from the
//! CPU ([`Viewport::set_heightfield`]) or straight from a GPU buffer on the
//! same device ([`Viewport::set_heightfield_from_buffer`]), e.g. a result of
//! `terrain-wgpu`, with no CPU round trip.

mod atmosphere;
pub mod clipmap;
mod post;

pub use glam;
pub use post::Tonemap;

use glam::{Mat4, Vec3};

use clipmap::{ClipmapMesh, Level, MAX_LEVELS};

/// Features the device must be opened with: filtering of 32-bit float
/// textures (height and shadow maps).
pub const REQUIRED_FEATURES: wgpu::Features = wgpu::Features::FLOAT32_FILTERABLE;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Largest shadow map side; bigger heightfields get a downscaled one.
const MAX_SHADOW_SIZE: u32 = 2048;
/// Largest sky visibility map side (it is smooth, and costly to compute).
const MAX_SKY_SIZE: u32 = 1024;

/// The default [`Lighting::haze`]: clear mountain air, so terrain seen from a
/// few kilometres keeps its colour.
pub const DEFAULT_HAZE: f32 = 0.4;

/// The default [`Lighting::bloom`].
pub const DEFAULT_BLOOM: f32 = 0.02;

/// Half the height of a full-frame sensor, in millimetres.
const FRAME_HALF_HEIGHT_MM: f32 = 12.0;

/// An orbit camera, in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: Vec3,
    /// Around the vertical axis, radians.
    pub yaw: f32,
    /// Above the horizon, radians.
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    /// Orthographic: no perspective, the view `distance × tan(fov/2)` metres
    /// half-high.
    pub ortho: bool,
}

impl Camera {
    /// Right, up and forward (towards the target) unit vectors. Right comes
    /// from the yaw alone, so looking straight down or up is well defined.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = (self.target - self.eye()).normalize_or(Vec3::NEG_Y);
        let right = Vec3::new(self.yaw.sin(), 0.0, -self.yaw.cos());
        (right, right.cross(forward).normalize(), forward)
    }

    pub fn eye(&self) -> Vec3 {
        self.target
            + self.distance
                * Vec3::new(
                    self.pitch.cos() * self.yaw.cos(),
                    self.pitch.sin(),
                    self.pitch.cos() * self.yaw.sin(),
                )
    }

    /// Orbit by a drag of `dx`, `dy` (radians).
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw += dx;
        self.pitch = (self.pitch + dy).clamp(-0.05, 1.55);
    }

    /// The lens, as a focal length in millimetres on a full-frame (36 × 24
    /// mm) camera: 29 mm is the 45° default, 100 mm and up a telephoto.
    pub fn focal_length_mm(&self) -> f32 {
        FRAME_HALF_HEIGHT_MM / (self.fov_y_deg.to_radians() * 0.5).tan()
    }

    /// Change the lens, moving the camera along its line of sight so the
    /// target stays the same size on screen: a longer lens steps back and
    /// flattens the view, a shorter one steps in and widens it.
    pub fn set_focal_length_mm(&mut self, mm: f32) {
        let before = self.half_height_m();
        self.fov_y_deg = (2.0 * (FRAME_HALF_HEIGHT_MM / mm.max(1.0)).atan()).to_degrees();
        self.distance = before / (self.fov_y_deg.to_radians() * 0.5).tan();
    }

    /// Half the height of the view at the target, in metres.
    pub fn half_height_m(&self) -> f32 {
        self.distance * (self.fov_y_deg.to_radians() * 0.5).tan()
    }

    /// Zoom by a factor (< 1 moves closer).
    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).clamp(5.0, 1.0e6);
    }

    /// Move the target across the ground by `right`, `forward` metres.
    pub fn pan(&mut self, right: f32, forward: f32) {
        let fwd = Vec3::new(-self.yaw.cos(), 0.0, -self.yaw.sin());
        let side = Vec3::new(-fwd.z, 0.0, fwd.x);
        self.target += side * right + fwd * forward;
    }
}

/// How terrain without a colour map is coloured.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Material {
    /// Neutral grey clay, to judge the shape.
    #[default]
    Clay,
    /// Grass, rock and snow by height and slope, or banded rock and
    /// sediment from erosion masks.
    Natural,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    pub sun_azimuth_deg: f32,
    /// Above the horizon; a few degrees below gives twilight, with the
    /// last sunlight on the peaks. The sky, sunlight, haze and the light
    /// in shadows all follow from it through a physical atmosphere.
    pub sun_elevation_deg: f32,
    pub vertical_exaggeration: f32,
    pub shadows: bool,
    /// Snow above this share of the world's height range (0..1); 1 or more
    /// for none.
    pub snow_line: f32,
    /// Colouring of terrain without a colour map.
    pub material: Material,
    /// Strength of cavity shading (hollows see less sky), 0..1.
    pub cavity: f32,
    /// Depth-based tint of the water surface.
    pub water_appearance: terrain_core::WaterAppearance,
    /// Water reflects the terrain (a heightfield ray march per water pixel),
    /// not just the sky.
    pub water_reflections: bool,
    /// Ripples on water: 0 for a mirror, 1 normal, up to about 2.
    pub ripples: f32,
    /// Darkening of valleys that see little sky, 0..1.
    pub sky_occlusion: f32,
    /// How much air the terrain is seen through: 0 for a perfectly clear
    /// view, 1 Earth's air on an average day (0.4 default: clear mountain air),
    /// more for a hazy one. In the
    /// sky it sets the aerosols (dust and moisture) only, so the sky stays
    /// blue at 0.
    pub haze: f32,
    /// Fog that settles in the valleys: 0 for none, 1 normal.
    pub fog: f32,
    /// How high the fog reaches, as a share of the world's height range.
    pub fog_height: f32,
    /// Sunlight through the haze and fog shadowed by the terrain (a ray
    /// march per pixel).
    pub light_shafts: bool,
    /// Warm light bounced from sunlit ground onto slopes facing it: 0 for
    /// none, 1 normal, up to about 2.
    pub bounce: f32,
    /// Sparkles on snow from the snow nodes: 0 for none, 1 normal.
    pub sparkle: f32,
    /// Soft glare around bright light (the sun, glints), as a camera lens
    /// gives: the share of the image that is glare, 0 for none.
    pub bloom: f32,
    /// Draw the sun's disc in the sky (its glow stays: that is the air).
    pub sun_disc: bool,
    /// How light is turned into screen colours.
    pub tonemap: Tonemap,
    /// Set the exposure from the light falling on the scene (sun and sky),
    /// so noon and dusk both read well; `exposure_ev` then adjusts it.
    pub auto_exposure: bool,
    /// Exposure in stops: +1 is twice as bright, −1 half. With auto
    /// exposure, a correction to it.
    pub exposure_ev: f32,
}

impl Default for Lighting {
    fn default() -> Self {
        Self {
            sun_azimuth_deg: 300.0,
            sun_elevation_deg: 25.0,
            vertical_exaggeration: 1.0,
            shadows: true,
            snow_line: 0.78,
            material: Material::Clay,
            cavity: 1.0,
            water_appearance: terrain_core::WaterAppearance::default(),
            water_reflections: true,
            ripples: 1.0,
            sky_occlusion: 1.0,
            haze: DEFAULT_HAZE,
            fog: 0.5,
            fog_height: 0.12,
            light_shafts: true,
            bounce: 1.0,
            sparkle: 1.0,
            bloom: DEFAULT_BLOOM,
            sun_disc: true,
            tonemap: Tonemap::Filmic,
            auto_exposure: true,
            exposure_ev: 0.0,
        }
    }
}

impl Lighting {
    /// The light multiplier the exposure gives, before tonemapping.
    fn exposure(&self) -> f32 {
        2f32.powf(self.exposure_ev.clamp(-10.0, 10.0))
    }

    /// Exposure, whether to meter, and where (see `Frame.camera`).
    fn camera_uniform(&self, camera: &Camera) -> [f32; 4] {
        [
            self.exposure(),
            if self.auto_exposure { 1.0 } else { 0.0 },
            camera.target.y,
            if self.sun_disc { 1.0 } else { 0.0 },
        ]
    }

    fn sun_dir(&self) -> Vec3 {
        let (az, el) = (self.sun_azimuth_deg.to_radians(), self.sun_elevation_deg.to_radians());
        Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize()
    }
}

/// Describes a heightfield: square, `res` × `res` samples covering
/// `size_m` metres, heights in metres within `height_range_m` (used for the
/// material and to bound shadow rays).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerrainInfo {
    pub res: u32,
    pub size_m: f32,
    pub height_range_m: [f32; 2],
}

/// What the last frame did.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderStats {
    pub levels: usize,
    pub triangles: u64,
    /// Whether the shadow map was recomputed this frame.
    pub shadow_pass: bool,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
    terrain: [f32; 4],
    heights: [f32; 4],
    material: [f32; 4],
    water_shallow: [f32; 4],
    water_deep: [f32; 4],
    look: [f32; 4],
    fog: [f32; 4],
    snow: [f32; 4],
    camera: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    src: [u32; 2],
    dst: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowParams {
    sun_dir: [f32; 4],
    terrain: [f32; 4],
    size: [f32; 4],
}

struct Terrain {
    info: TerrainInfo,
    heights: wgpu::Texture,
    mips: u32,
    shadow: wgpu::Texture,
    shadow_size: u32,
    bind_group: wgpu::BindGroup,
    shadow_bind_group: wgpu::BindGroup,
    shadow_params: Option<ShadowParams>,
    /// Sky visibility (see `sky_cs`): recomputed when heights or the
    /// vertical exaggeration change.
    sky: wgpu::Texture,
    sky_size: u32,
    sky_bind_group: wgpu::BindGroup,
    sky_params: Option<ShadowParams>,
    has_albedo: bool,
}

pub struct Viewport {
    device: wgpu::Device,
    queue: wgpu::Queue,
    mesh: ClipmapMesh,
    terrain_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    render_layout: wgpu::BindGroupLayout,
    copy_pipeline: wgpu::ComputePipeline,
    downsample_pipeline: wgpu::ComputePipeline,
    shadow_pipeline: wgpu::ComputePipeline,
    sky_pipeline_cs: wgpu::ComputePipeline,
    frame_buffer: wgpu::Buffer,
    levels_buffer: wgpu::Buffer,
    shadow_buffer: wgpu::Buffer,
    sky_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    depth: Option<(wgpu::TextureView, (u32, u32))>,
    terrain: Option<Terrain>,
    albedo: Option<wgpu::TextureView>,
    /// Show the albedo with flat, mild shading (for masks, where the colour
    /// is a value to read), rather than lit like a material.
    albedo_flat: bool,
    masks: Option<wgpu::TextureView>,
    /// Water depth (see [`Viewport::set_water`]).
    water: Option<wgpu::TextureView>,
    /// Snow cover (see [`Viewport::set_snow`]).
    snow: Option<wgpu::TextureView>,
    pack_pipeline: wgpu::ComputePipeline,
    atmosphere: atmosphere::Atmosphere,
    post: post::Post,
}

/// Erosion masks on the GPU, each `res` × `res` `f32`s in 0..1 (see
/// [`Viewport::set_masks_from_buffers`]).
#[derive(Clone, Copy, Default)]
pub struct MaskBuffers<'a> {
    /// Drained area (river channels and water).
    pub flow: Option<&'a wgpu::Buffer>,
    /// Sediment laid down (valley floors, fans).
    pub deposition: Option<&'a wgpu::Buffer>,
    /// Rock layer, for banded colours.
    pub strata: Option<&'a wgpu::Buffer>,
    /// Rock hardness at the surface (where rock shows).
    pub rock: Option<&'a wgpu::Buffer>,
}

/// The same masks on the CPU.
#[derive(Clone, Copy, Default)]
pub struct Masks<'a> {
    pub flow: Option<&'a [f32]>,
    pub deposition: Option<&'a [f32]>,
    pub strata: Option<&'a [f32]>,
    pub rock: Option<&'a [f32]>,
}

impl Viewport {
    /// A viewport rendering to targets of `format` on `device`, which must
    /// support [`REQUIRED_FEATURES`].
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        // The terrain shader reads the atmosphere's tables, so it shares its
        // functions.
        let render_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}\n{}", include_str!("atmosphere_common.wgsl"), include_str!("terrain.wgsl")).into(),
            ),
        });
        let compute_module = device.create_shader_module(wgpu::include_wgsl!("compute.wgsl"));

        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewport"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(2),
                texture_entry(3),
                texture_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(6),
                texture_entry(7),
                texture_entry(8),
                texture_entry(9),
                texture_entry(10),
                texture_entry(11),
                texture_entry(12),
                texture_entry(13),
                texture_entry(14),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport"),
            bind_group_layouts: &[Some(&render_layout)],
            immediate_size: 0,
        });
        // Reversed depth: near is 1, far is 0, cleared to 0.
        let depth = |write: bool| wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(write),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        };
        let render = |label, vs, fs, write| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &render_module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(post::HDR_FORMAT.into())],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(depth(write)),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let terrain_pipeline = render("terrain", "terrain_vs", "terrain_fs", true);
        let sky_pipeline = render("sky", "sky_vs", "sky_fs", false);

        let compute = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &compute_module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let blank = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            mesh: ClipmapMesh::new(device),
            terrain_pipeline,
            sky_pipeline,
            render_layout,
            copy_pipeline: compute("copy_cs"),
            downsample_pipeline: compute("downsample_cs"),
            shadow_pipeline: compute("shadow_cs"),
            sky_pipeline_cs: compute("sky_cs"),
            frame_buffer: buffer("frame", size_of::<FrameUniforms>() as u64, wgpu::BufferUsages::UNIFORM),
            levels_buffer: buffer(
                "levels",
                (size_of::<Level>() * MAX_LEVELS) as u64,
                wgpu::BufferUsages::STORAGE,
            ),
            shadow_buffer: buffer("shadow params", size_of::<ShadowParams>() as u64, wgpu::BufferUsages::UNIFORM),
            sky_buffer: buffer("sky params", size_of::<ShadowParams>() as u64, wgpu::BufferUsages::UNIFORM),
            atmosphere: atmosphere::Atmosphere::new(device, &sampler),
            post: post::Post::new(device, format, &sampler),
            sampler,
            blank,
            depth: None,
            terrain: None,
            albedo: None,
            albedo_flat: false,
            masks: None,
            water: None,
            snow: None,
            pack_pipeline: compute("pack_cs"),
        }
    }

    /// Colour the terrain from erosion masks on the CPU (`res` × `res` each);
    /// all `None` goes back to the built-in material.
    pub fn set_masks(&mut self, masks: Masks, res: u32) {
        use wgpu::util::DeviceExt as _;
        let upload = |data: Option<&[f32]>| {
            data.map(|d| {
                assert_eq!(d.len(), (res * res) as usize, "mask size");
                self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mask upload"),
                    contents: bytemuck::cast_slice(d),
                    usage: wgpu::BufferUsages::STORAGE,
                })
            })
        };
        let (f, d, s, r) = (upload(masks.flow), upload(masks.deposition), upload(masks.strata), upload(masks.rock));
        self.set_masks_from_buffers(
            MaskBuffers {
                flow: f.as_ref(),
                deposition: d.as_ref(),
                strata: s.as_ref(),
                rock: r.as_ref(),
            },
            res,
        );
    }

    /// Colour the terrain from erosion masks already on this device, e.g.
    /// `terrain-wgpu` results; all `None` goes back to the built-in material.
    pub fn set_masks_from_buffers(&mut self, masks: MaskBuffers, res: u32) {
        let sources = [masks.flow, masks.deposition, masks.strata, masks.rock];
        if sources.iter().all(Option::is_none) {
            self.masks = None;
            self.rebuild_bind_group();
            return;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("erosion masks"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        use wgpu::util::DeviceExt as _;
        let present = sources
            .iter()
            .enumerate()
            .fold(0u32, |bits, (i, s)| bits | ((s.is_some() as u32) << i));
        let params = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pack params"),
            contents: bytemuck::cast_slice(&[res, res, present, 0u32]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dummy = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("no mask"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }];
        for (i, s) in sources.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: s.unwrap_or(&dummy).as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&view) });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pack masks"),
            layout: &self.pack_pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pack_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(res.div_ceil(8), res.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        self.masks = Some(view);
        self.rebuild_bind_group();
    }

    fn rebuild_bind_group(&mut self) {
        if let Some(t) = &self.terrain {
            let heights_view = t.heights.create_view(&Default::default());
            let shadow_view = t.shadow.create_view(&Default::default());
            let sky_view = t.sky.create_view(&Default::default());
            let bind_group = self.render_bind_group(&heights_view, &shadow_view, &sky_view);
            let t = self.terrain.as_mut().expect("checked above");
            t.bind_group = bind_group;
            t.has_albedo = self.albedo.is_some();
        }
    }

    pub fn terrain(&self) -> Option<TerrainInfo> {
        self.terrain.as_ref().map(|t| t.info)
    }

    /// A camera looking at the whole terrain from the south-east.
    pub fn default_camera(&self) -> Camera {
        let (size, mid) = self
            .terrain
            .as_ref()
            .map_or((1000.0, 0.0), |t| {
                (t.info.size_m, (t.info.height_range_m[0] + t.info.height_range_m[1]) * 0.3)
            });
        Camera {
            target: Vec3::new(size * 0.5, mid, size * 0.5),
            yaw: 0.8,
            pitch: 0.5,
            distance: size * 1.1,
            fov_y_deg: 45.0,
            ortho: false,
        }
    }

    /// Upload heights from the CPU: `res` × `res` samples, row-major.
    pub fn set_heightfield(&mut self, heights: &[f32], info: TerrainInfo) {
        assert_eq!(heights.len(), (info.res * info.res) as usize, "heightfield size");
        use wgpu::util::DeviceExt as _;
        let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("heights upload"),
            contents: bytemuck::cast_slice(heights),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.set_heightfield_from_buffer(&buffer, info);
    }

    /// Take heights from a storage buffer of `res` × `res` `f32`s on this
    /// device, e.g. a `terrain-wgpu` result. Nothing goes through the CPU.
    pub fn set_heightfield_from_buffer(&mut self, buffer: &wgpu::Buffer, info: TerrainInfo) {
        let res = info.res;
        let mips = 32 - res.leading_zeros();
        let heights = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("heights"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let mip_view = |m| {
            heights.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut size = res;
        for m in 0..mips {
            let dims = if m == 0 {
                Dims { src: [res, res], dst: [res, res] }
            } else {
                let next = (size / 2).max(1);
                let d = Dims { src: [size, size], dst: [next, next] };
                size = next;
                d
            };
            use wgpu::util::DeviceExt as _;
            let dims_buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let (pipeline, source) = if m == 0 {
                (&self.copy_pipeline, buffer.as_entire_binding())
            } else {
                (&self.downsample_pipeline, wgpu::BindingResource::TextureView(&mip_view(m - 1)))
            };
            let dst = mip_view(m);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dims_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: source },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&dst) },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(dims.dst[0].div_ceil(8), dims.dst[1].div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);

        let shadow_size = res.min(MAX_SHADOW_SIZE);
        let shadow = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow"),
            size: wgpu::Extent3d { width: shadow_size, height: shadow_size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let heights_view = heights.create_view(&Default::default());
        let shadow_view = shadow.create_view(&Default::default());
        let shadow_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow"),
            layout: &self.shadow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.shadow_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&heights_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let sky_size = res.min(MAX_SKY_SIZE);
        let sky = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sky visibility"),
            size: wgpu::Extent3d { width: sky_size, height: sky_size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let sky_view = sky.create_view(&Default::default());
        let sky_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky visibility"),
            layout: &self.sky_pipeline_cs.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.sky_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&heights_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sky_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        let has_albedo = self.albedo.is_some();
        let bind_group = self.render_bind_group(&heights_view, &shadow_view, &sky_view);
        self.terrain = Some(Terrain {
            info,
            heights,
            mips,
            shadow,
            shadow_size,
            bind_group,
            shadow_bind_group,
            shadow_params: None,
            sky,
            sky_size,
            sky_bind_group,
            sky_params: None,
            has_albedo,
        });
    }

    /// Colour the terrain from an RGBA map (values 0..1, display colours),
    /// `res` × `res` samples; `None` goes back to the built-in material.
    pub fn set_albedo(&mut self, rgba: Option<(&[f32], u32)>) {
        self.albedo = rgba.map(|(data, res)| {
            assert_eq!(data.len(), (res * res * 4) as usize, "albedo size");
            let bytes: Vec<u8> = data.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
            use wgpu::util::DeviceExt as _;
            self.device
                .create_texture_with_data(
                    &self.queue,
                    &wgpu::TextureDescriptor {
                        label: Some("albedo"),
                        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8UnormSrgb,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &bytes,
                )
                .create_view(&Default::default())
        });
        self.rebuild_bind_group();
    }

    /// Draw water: `depth` metres of water above the heightfield at each of
    /// `res` × `res` samples (0 = dry), so the heightfield should be the water
    /// surface where there is water. `None` removes the water.
    pub fn set_water(&mut self, depth: Option<(&[f32], u32)>) {
        self.water = depth.map(|(data, res)| {
            assert_eq!(data.len(), (res * res) as usize, "water size");
            // r: depth over 4 m (shores), g: over 64 m (deep water), b: wet.
            let bytes: Vec<u8> = data
                .iter()
                .flat_map(|&d| {
                    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    [q(d / 4.0), q(d / 64.0), if d > 0.02 { 255 } else { 0 }, 255]
                })
                .collect();
            use wgpu::util::DeviceExt as _;
            self.device
                .create_texture_with_data(
                    &self.queue,
                    &wgpu::TextureDescriptor {
                        label: Some("water"),
                        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &bytes,
                )
                .create_view(&Default::default())
        });
        self.rebuild_bind_group();
    }

    /// Draw snow: how fully snow covers each of `res` × `res` samples
    /// (0..1), from the Snow and Snowfield nodes. It replaces the built-in snow
    /// line. `None` removes it.
    pub fn set_snow(&mut self, cover: Option<(&[f32], u32)>) {
        self.snow = cover.map(|(data, res)| {
            assert_eq!(data.len(), (res * res) as usize, "snow size");
            let bytes: Vec<u8> = data.iter().map(|&c| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
            use wgpu::util::DeviceExt as _;
            self.device
                .create_texture_with_data(
                    &self.queue,
                    &wgpu::TextureDescriptor {
                        label: Some("snow"),
                        size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::R8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &bytes,
                )
                .create_view(&Default::default())
        });
        self.rebuild_bind_group();
    }

    /// Show the albedo flat (mild shading, no tonemapping or haze), so its
    /// colours read as values; for masks. Off: lit like a material.
    pub fn set_albedo_flat(&mut self, flat: bool) {
        self.albedo_flat = flat;
    }

    fn render_bind_group(
        &self,
        heights: &wgpu::TextureView,
        shadow: &wgpu::TextureView,
        sky: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport"),
            layout: &self.render_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.frame_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.levels_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(heights) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(shadow) },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(self.albedo.as_ref().unwrap_or(&self.blank)),
                },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(self.masks.as_ref().unwrap_or(&self.blank)),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(self.water.as_ref().unwrap_or(&self.blank)),
                },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(sky) },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(self.snow.as_ref().unwrap_or(&self.blank)),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&self.atmosphere.transmittance),
                },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&self.atmosphere.multi) },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&self.atmosphere.sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&self.atmosphere.irradiance),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&self.atmosphere.sky_mie),
                },
            ],
        })
    }

    fn depth_view(&mut self, size: (u32, u32)) -> wgpu::TextureView {
        if let Some((view, s)) = &self.depth
            && *s == size
        {
            return view.clone();
        }
        let view = self
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        self.depth = Some((view.clone(), size));
        view
    }

    /// Record one frame into `encoder`, drawing to `target` (`size` pixels).
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        camera: &Camera,
        lighting: &Lighting,
    ) -> RenderStats {
        let size = (size.0.max(1), size.1.max(1));
        let depth = self.depth_view(size);
        let mut stats = RenderStats::default();

        let eye = camera.eye();
        let (_, up, _) = camera.basis();
        let view = Mat4::look_at_rh(eye, camera.target, up);
        let aspect = size.0 as f32 / size.1 as f32;
        let proj = if camera.ortho {
            let half_h = camera.distance * (camera.fov_y_deg.to_radians() * 0.5).tan();
            let half_w = half_h * aspect;
            // Depth range around the target generous enough for the whole
            // terrain; reversed (near is 1) by swapping near and far.
            let reach = self.terrain.as_ref().map_or(1.0e4, |t| t.info.size_m * 2.0).max(camera.distance);
            Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, camera.distance + reach, -reach)
        } else {
            let near = (camera.distance * 0.001).clamp(0.1, 10.0);
            Mat4::perspective_infinite_reverse_rh(camera.fov_y_deg.to_radians(), aspect, near)
        };
        let view_proj = proj * view;
        let sun = lighting.sun_dir();
        self.atmosphere.update(&self.queue, encoder, sun, eye.y, lighting.haze.max(0.0));

        let Some(terrain) = &mut self.terrain else {
            // Sky only.
            self.queue.write_buffer(
                &self.frame_buffer,
                0,
                bytemuck::bytes_of(&FrameUniforms {
                    view_proj: view_proj.to_cols_array_2d(),
                    inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                    cam_pos: eye.extend(1.0).to_array(),
                    sun_dir: sun.extend(0.0).to_array(),
                    terrain: [1.0, 1.0, 1.0, 1.0],
                    heights: [0.0, 1.0, 0.0, 1.0],
                    material: [0.0; 4],
                    water_shallow: [0.0; 4],
                    water_deep: [0.0; 4],
                    look: [lighting.haze.max(0.0), 0.0, 0.0, 0.0],
                    fog: [0.0; 4],
                    snow: [0.0; 4],
                    camera: lighting.camera_uniform(camera),
                }),
            );
            clear(encoder, target, &depth);
            return stats;
        };
        let info = terrain.info;
        let texel_m = info.size_m / (info.res - 1) as f32;
        let ex = lighting.vertical_exaggeration;

        // Shadow map: only when the sun, heights or exaggeration change.
        let shadow_params = ShadowParams {
            sun_dir: sun.extend(0.0).to_array(),
            terrain: [info.res as f32, texel_m, ex, terrain.mips as f32],
            size: [
                terrain.shadow_size as f32,
                terrain.shadow_size as f32,
                (info.height_range_m[1].max(info.height_range_m[0] + 1.0)) * ex * 1.5 + 1.0,
                0.0,
            ],
        };
        if lighting.shadows && terrain.shadow_params != Some(shadow_params) {
            self.queue.write_buffer(&self.shadow_buffer, 0, bytemuck::bytes_of(&shadow_params));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shadow"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &terrain.shadow_bind_group, &[]);
            pass.dispatch_workgroups(terrain.shadow_size.div_ceil(8), terrain.shadow_size.div_ceil(8), 1);
            terrain.shadow_params = Some(shadow_params);
            stats.shadow_pass = true;
        }

        // Sky visibility: only when the heights or exaggeration change.
        let sky_params = ShadowParams {
            sun_dir: [0.0; 4],
            terrain: shadow_params.terrain,
            size: [terrain.sky_size as f32, terrain.sky_size as f32, 0.0, 0.0],
        };
        if terrain.sky_params != Some(sky_params) {
            self.queue.write_buffer(&self.sky_buffer, 0, bytemuck::bytes_of(&sky_params));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sky visibility"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.sky_pipeline_cs);
            pass.set_bind_group(0, &terrain.sky_bind_group, &[]);
            pass.dispatch_workgroups(terrain.sky_size.div_ceil(8), terrain.sky_size.div_ceil(8), 1);
            terrain.sky_params = Some(sky_params);
        }

        // Clipmap levels around the point of the terrain under the camera.
        let focus = [
            (eye.x / texel_m).clamp(0.0, (info.res - 1) as f32),
            (eye.z / texel_m).clamp(0.0, (info.res - 1) as f32),
        ];
        let count = clipmap::level_count(info.res);
        let (levels, variants) = clipmap::place(focus, count);
        self.queue.write_buffer(&self.levels_buffer, 0, bytemuck::cast_slice(&levels));
        let water = lighting.water_appearance.clamped();
        self.queue.write_buffer(
            &self.frame_buffer,
            0,
            bytemuck::bytes_of(&FrameUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                cam_pos: eye.extend(1.0).to_array(),
                sun_dir: sun.extend(if lighting.shadows { 1.0 } else { 0.0 }).to_array(),
                terrain: [info.res as f32, texel_m, ex, terrain.mips as f32],
                heights: [
                    info.height_range_m[0],
                    info.height_range_m[1],
                    match (terrain.has_albedo, self.albedo_flat) {
                        (false, _) => 0.0,
                        (true, false) => 1.0,
                        (true, true) => 2.0,
                    },
                    info.size_m,
                ],
                material: [
                    if self.masks.is_some() { 1.0 } else { 0.0 },
                    // Snow from the snow nodes replaces the snow line.
                    if self.snow.is_some() { 10.0 } else { lighting.snow_line },
                    if lighting.material == Material::Natural { 1.0 } else { 0.0 },
                    lighting.cavity,
                ],
                water_shallow: [water.shallow[0], water.shallow[1], water.shallow[2], water.transition_m],
                water_deep: [
                    water.deep[0],
                    water.deep[1],
                    water.deep[2],
                    if lighting.water_reflections { 1.0 } else { 0.0 },
                ],
                look: [
                    lighting.haze.max(0.0),
                    lighting.ripples.max(0.0),
                    lighting.sky_occlusion.clamp(0.0, 1.0),
                    if lighting.light_shafts { 1.0 } else { 0.0 },
                ],
                fog: {
                    let range = (info.height_range_m[1] - info.height_range_m[0]).max(1.0);
                    [
                        lighting.fog.max(0.0),
                        lighting.fog_height.max(0.001) * range * ex,
                        info.height_range_m[0] * ex,
                        lighting.bounce.max(0.0),
                    ]
                },
                snow: [if self.snow.is_some() { 1.0 } else { 0.0 }, lighting.sparkle.max(0.0), 0.0, 0.0],
                camera: lighting.camera_uniform(camera),
            }),
        );

        // Terrain and sky to the HDR target, then bloom and tonemapping.
        let hdr = self.post.hdr_view(&self.device, size);
        let mut pass = begin(encoder, &hdr, &depth);
        pass.set_bind_group(0, &terrain.bind_group, &[]);
        pass.set_pipeline(&self.terrain_pipeline);
        for (l, &variant) in variants.iter().enumerate() {
            let (buffer, count) = if l == 0 {
                (&self.mesh.full, self.mesh.full_count)
            } else {
                (&self.mesh.rings[variant], self.mesh.ring_counts[variant])
            };
            pass.set_index_buffer(buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..count, 0, l as u32..l as u32 + 1);
            stats.triangles += count as u64 / 3;
        }
        pass.set_pipeline(&self.sky_pipeline);
        pass.draw(0..3, 0..1);
        drop(pass);
        let tonemap = if terrain.has_albedo && self.albedo_flat { Tonemap::None } else { lighting.tonemap };
        self.post.run(encoder, &self.queue, target, lighting.bloom, tonemap);
        stats.levels = count;
        stats
    }
}

fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    depth: &wgpu::TextureView,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("viewport"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

fn clear(encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, depth: &wgpu::TextureView) {
    drop(begin(encoder, target, depth));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera { target: Vec3::ZERO, yaw: 0.8, pitch: 0.5, distance: 1000.0, fov_y_deg: 45.0, ortho: false }
    }

    #[test]
    fn the_default_view_is_a_29mm_lens() {
        assert!((camera().focal_length_mm() - 28.97).abs() < 0.01);
    }

    #[test]
    fn a_longer_lens_steps_back_and_keeps_the_framing() {
        let mut c = camera();
        let framing = c.half_height_m();
        c.set_focal_length_mm(135.0);
        assert!((c.focal_length_mm() - 135.0).abs() < 0.01);
        assert!((c.half_height_m() - framing).abs() < 0.01);
        assert!((c.distance - 1000.0 * 135.0 / 28.97).abs() < 2.0);
        assert_eq!(c.target, Vec3::ZERO);
    }
}
