//! The window's wgpu side: a surface on an `NSView`, one device shared by
//! the engine's GPU nodes (`terrain-wgpu`) and the viewport (`viewport`).

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use raw_window_handle::{AppKitDisplayHandle, AppKitWindowHandle, RawDisplayHandle, RawWindowHandle};
use terrain_core::Gpu;
use terrain_wgpu::WgpuDevice;
use viewport::{Camera, Lighting, RenderStats, Viewport};

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    /// CPU time to acquire, encode, submit and present the last frame.
    pub cpu: Duration,
    /// Time between the last two frames.
    pub interval: Duration,
    pub size: (u32, u32),
    pub render: RenderStats,
}

pub struct Renderer {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pub viewport: Viewport,
    pub compute: Arc<WgpuDevice>,
    pub gpu: Gpu,
    last_frame: Option<Instant>,
    pub stats: FrameStats,
    pub adapter_name: String,
}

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
        let mut desc = WgpuDevice::device_descriptor(&adapter);
        desc.required_features |= viewport::REQUIRED_FEATURES;
        let (device, queue) = pollster::block_on(adapter.request_device(&desc))?;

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
        let compute = Arc::new(WgpuDevice::from_device(device.clone(), queue.clone(), adapter_name.clone()));
        let gpu = Gpu::new(compute.clone());
        let viewport = Viewport::new(&device, &queue, format);
        Ok(Self {
            surface,
            device,
            queue,
            config,
            viewport,
            compute,
            gpu,
            last_frame: None,
            stats: FrameStats::default(),
            adapter_name,
        })
    }

    /// Render one frame at `width` × `height` device pixels and present it.
    pub fn render(&mut self, width: u32, height: u32, camera: &Camera, lighting: &Lighting) -> anyhow::Result<()> {
        let start = Instant::now();
        let (width, height) = (width.max(1), height.max(1));
        if (self.config.width, self.config.height) != (width, height) {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
            other => {
                self.surface.configure(&self.device, &self.config);
                anyhow::bail!("surface not ready: {other:?}");
            }
        };
        let target = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let render = self.viewport.render(&mut encoder, &target, (width, height), camera, lighting);
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);

        let now = Instant::now();
        self.stats = FrameStats {
            cpu: now - start,
            interval: self.last_frame.map_or(Duration::ZERO, |t| now - t),
            size: (width, height),
            render,
        };
        self.last_frame = Some(now);
        Ok(())
    }
}
