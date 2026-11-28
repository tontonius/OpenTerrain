//! GPU compute on wgpu (Metal on macOS).
//!
//! [`WgpuDevice`] implements [`terrain_core::GpuDevice`], so the engine's GPU
//! nodes run on wgpu instead of Godot's RenderingDevice:
//!
//! - Kernels are the engine's GLSL sources, parsed by naga's GLSL frontend.
//!   Their storage-buffer bindings are read from naga's IR, so each pipeline's
//!   bind group layout matches its kernel exactly.
//! - The 128-byte parameter block is a push-constant block in GLSL, which wgpu
//!   calls immediate data.
//! - Dispatches are recorded into one command encoder and submitted at
//!   [`flush`](GpuDevice::flush), at a download, or every
//!   [`DISPATCHES_PER_SUBMIT`] dispatches. wgpu orders and synchronises
//!   buffer accesses between dispatches.
//! - [`WgpuDevice::from_device`] takes an existing device, so compute results
//!   can stay on the GPU for a viewport using the same device.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use terrain_core::CoreError;
use terrain_core::gpu::{BufferId, GpuDevice, Kernel, Params};
use wgpu::naga;

type Result<T> = std::result::Result<T, CoreError>;

/// Submit recorded work after this many dispatches, without waiting, so a
/// long simulation doesn't build one enormous command buffer.
pub const DISPATCHES_PER_SUBMIT: usize = 256;

/// Size of [`Params`] in bytes.
const PARAMS_SIZE: u32 = 128;

fn gpu_err(message: impl Into<String>) -> CoreError {
    CoreError::Gpu(message.into())
}

struct Pipeline {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Storage-buffer binding numbers in set 0, in increasing order.
    bindings: Vec<u32>,
}

#[derive(Default)]
struct State {
    next_id: BufferId,
    buffers: HashMap<BufferId, (wgpu::Buffer, usize)>,
    pipelines: HashMap<&'static str, Arc<Pipeline>>,
    encoder: Option<wgpu::CommandEncoder>,
    recorded: usize,
}

/// A wgpu device usable as the engine's GPU.
pub struct WgpuDevice {
    device: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    state: Mutex<State>,
}

impl WgpuDevice {
    /// A new device on the best adapter (Metal on macOS), with no window.
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| gpu_err(format!("no GPU adapter: {e}")))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&Self::device_descriptor(&adapter)))
            .map_err(|e| gpu_err(format!("could not open the GPU: {e}")))?;
        let info = adapter.get_info();
        Ok(Self::from_device(device, queue, format!("{} ({:?})", info.name, info.backend)))
    }

    /// What a device for [`from_device`](Self::from_device) must be opened
    /// with: immediate data for the kernels' parameters, and the adapter's
    /// buffer limits so large grids fit.
    pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
        let supported = adapter.limits();
        wgpu::DeviceDescriptor {
            label: Some("terrain-wgpu"),
            required_features: wgpu::Features::IMMEDIATES,
            required_limits: wgpu::Limits {
                max_immediate_size: PARAMS_SIZE,
                max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
                max_buffer_size: supported.max_buffer_size,
                max_storage_buffers_per_shader_stage: supported.max_storage_buffers_per_shader_stage,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        }
    }

    /// Use an already-open device, e.g. one shared with a viewport. It must
    /// have been opened with [`device_descriptor`](Self::device_descriptor).
    pub fn from_device(device: wgpu::Device, queue: wgpu::Queue, name: String) -> Self {
        Self {
            device,
            queue,
            name,
            state: Mutex::new(State {
                next_id: 1,
                ..Default::default()
            }),
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The wgpu buffer behind `id`, to use it outside the engine (e.g. to
    /// copy a heightfield into a viewport texture without a CPU round trip).
    pub fn raw_buffer(&self, id: BufferId) -> Option<wgpu::Buffer> {
        self.lock().buffers.get(&id).map(|(b, _)| b.clone())
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run `f`, turning any wgpu validation or out-of-memory error into a
    /// `CoreError` instead of wgpu's default panic.
    fn checked<T>(&self, what: &str, f: impl FnOnce() -> T) -> Result<T> {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        let validation = pollster::block_on(validation.pop());
        let oom = pollster::block_on(oom.pop());
        match validation.or(oom) {
            Some(e) => Err(gpu_err(format!("{what}: {e}"))),
            None => Ok(value),
        }
    }

    /// Compile `kernel` now rather than at its first dispatch (e.g. to warm
    /// up at start-up, or to check that every kernel compiles).
    pub fn prepare(&self, kernel: &Kernel) -> Result<()> {
        let mut state = self.lock();
        self.pipeline(&mut state, kernel).map(|_| ())
    }

    fn pipeline(&self, state: &mut State, kernel: &Kernel) -> Result<Arc<Pipeline>> {
        if let Some(p) = state.pipelines.get(kernel.name) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.compile(kernel)?);
        state.pipelines.insert(kernel.name, p.clone());
        Ok(p)
    }

    fn compile(&self, kernel: &Kernel) -> Result<Pipeline> {
        // naga's GLSL frontend doesn't know `precise`. Metal compiles without
        // reassociating float maths by default, and the parity tests check
        // the Kahan sums that relied on it.
        // Kernels named `wgsl.*` are WGSL (for features GLSL through naga
        // lacks, such as atomics); their parameters are `var<immediate>`.
        let mut module = if kernel.name.starts_with("wgsl.") {
            let source = kernel.parts.concat();
            naga::front::wgsl::parse_str(&source)
                .map_err(|e| gpu_err(format!("kernel {}: {}", kernel.name, e.emit_to_string(&source))))?
        } else {
            let source = kernel.source().replace("precise ", "");
            naga::front::glsl::Frontend::default()
                .parse(&naga::front::glsl::Options::from(naga::ShaderStage::Compute), &source)
                .map_err(|e| gpu_err(format!("kernel {}: {}", kernel.name, e.emit_to_string(&source))))?
        };

        // WebGPU has no write-only storage buffers: GLSL `writeonly buffer`
        // becomes read-write, which changes nothing for a kernel that only writes.
        for (_, var) in module.global_variables.iter_mut() {
            if let naga::AddressSpace::Storage { access } = &mut var.space
                && !access.contains(naga::StorageAccess::LOAD)
            {
                *access |= naga::StorageAccess::LOAD;
            }
        }

        let mut bindings = Vec::new();
        let mut entries = Vec::new();
        for (_, var) in module.global_variables.iter() {
            let (Some(binding), naga::AddressSpace::Storage { access }) = (&var.binding, var.space) else {
                continue;
            };
            if binding.group != 0 {
                return Err(gpu_err(format!("kernel {}: only set 0 is supported", kernel.name)));
            }
            bindings.push(binding.binding);
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: binding.binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: !access.contains(naga::StorageAccess::STORE),
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        entries.sort_by_key(|e| e.binding);
        bindings.sort_unstable();

        self.checked(&format!("kernel {}", kernel.name), || {
            let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(kernel.name),
                source: wgpu::ShaderSource::Naga(Cow::Owned(module)),
            });
            let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(kernel.name),
                entries: &entries,
            });
            let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(kernel.name),
                layout: Some(&self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(kernel.name),
                    bind_group_layouts: &[Some(&layout)],
                    immediate_size: PARAMS_SIZE,
                })),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            Pipeline {
                pipeline,
                layout,
                bindings,
            }
        })
    }

    fn submit(&self, state: &mut State) -> Option<wgpu::SubmissionIndex> {
        let encoder = state.encoder.take()?;
        state.recorded = 0;
        Some(self.queue.submit([encoder.finish()]))
    }

    fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map(|_| ())
            .map_err(|e| gpu_err(format!("waiting for the GPU: {e}")))
    }

    fn add_buffer(&self, buffer: wgpu::Buffer, len: usize) -> BufferId {
        let mut state = self.lock();
        let id = state.next_id;
        state.next_id += 1;
        state.buffers.insert(id, (buffer, len));
        id
    }

    const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
        .union(wgpu::BufferUsages::COPY_SRC)
        .union(wgpu::BufferUsages::COPY_DST);
}

impl GpuDevice for WgpuDevice {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn upload(&self, data: &[f32]) -> Result<BufferId> {
        use wgpu::util::DeviceExt as _;
        let bytes: &[u8] = if data.is_empty() { &[0; 4] } else { as_bytes(data) };
        let buffer = self.checked("upload", || {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage: Self::USAGE,
            })
        })?;
        Ok(self.add_buffer(buffer, data.len()))
    }

    fn alloc(&self, len: usize) -> Result<BufferId> {
        let buffer = self.checked("allocating a buffer", || {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (len.max(1) * 4) as u64,
                usage: Self::USAGE,
                mapped_at_creation: false,
            })
        })?;
        Ok(self.add_buffer(buffer, len))
    }

    fn download(&self, id: BufferId) -> Result<Vec<f32>> {
        let mut state = self.lock();
        let (buffer, len) = state
            .buffers
            .get(&id)
            .cloned()
            .ok_or_else(|| gpu_err(format!("no buffer #{id}")))?;
        let size = (len * 4) as u64;
        if size == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("download"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let encoder = state
            .encoder
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        encoder.copy_buffer_to_buffer(&buffer, 0, &staging, 0, size);
        self.submit(&mut state);
        drop(state);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|_| gpu_err("download never completed"))?
            .map_err(|e| gpu_err(format!("reading a buffer back: {e}")))?;
        let data = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| gpu_err(format!("reading a buffer back: {e}")))?;
            to_floats(&view)
        };
        staging.unmap();
        Ok(data)
    }

    fn free(&self, id: BufferId) {
        // wgpu keeps the buffer alive until work already recorded is done.
        self.lock().buffers.remove(&id);
    }

    fn dispatch(&self, kernel: &Kernel, buffers: &[BufferId], params: &Params, groups: [u32; 3]) -> Result<()> {
        let mut state = self.lock();
        let pipeline = self.pipeline(&mut state, kernel)?;
        let mut entries = Vec::with_capacity(pipeline.bindings.len());
        for &binding in &pipeline.bindings {
            let id = *buffers.get(binding as usize).ok_or_else(|| {
                gpu_err(format!(
                    "kernel {} binds buffer {binding}, but only {} were given",
                    kernel.name,
                    buffers.len()
                ))
            })?;
            let (buffer, _) = state
                .buffers
                .get(&id)
                .ok_or_else(|| gpu_err(format!("no buffer #{id}")))?;
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
        }
        let bind_group = self.checked(&format!("binding buffers for {}", kernel.name), || {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(kernel.name),
                layout: &pipeline.layout,
                entries: &entries,
            })
        })?;

        let encoder = state
            .encoder
            .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(kernel.name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_immediates(0, &params.bytes());
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        }
        state.recorded += 1;
        if state.recorded >= DISPATCHES_PER_SUBMIT {
            self.submit(&mut state);
        }
        Ok(())
    }

    fn flush(&self) -> Result<()> {
        let mut state = self.lock();
        self.submit(&mut state);
        drop(state);
        self.wait()
    }
}

fn as_bytes(data: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and any byte pattern is a valid u8.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

fn to_floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
