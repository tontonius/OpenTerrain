//! Background evaluation: the editor never evaluates on the UI thread.
//!
//! A [`Job`] evaluates the viewed node's heightfield (and, for a colour or
//! mask output, the colours to drape over it) on its own thread, optionally a
//! quick low-resolution preview first, and hands finished results to the UI
//! thread, which polls it. Starting a new job cancels the previous one.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use terrain_core::{ColorGrid, EvalCache, Gpu, Graph, GridSpec, NodeRegistry, Value, World};
use viewport::TerrainInfo;

/// A node output: (node id, port key).
pub type Port = (String, String);

/// What to evaluate.
#[derive(Clone)]
pub struct Target {
    pub graph: Graph,
    pub world: World,
    /// The viewed node.
    pub node: String,
    /// The heightfield shown: the node's own, or the one a colour node is
    /// built on.
    pub height: Port,
    /// The output draped over it: a colour map, or a mask shown through
    /// `mask_ramp`.
    pub colour: Option<Port>,
    /// Colours for a draped mask.
    pub mask_ramp: crate::mask_view::MaskRamp,
    /// Show a draped mask flat (its colours read as values), not lit.
    pub mask_flat: bool,
    /// Only the colour changed (a gradient drag): skip the heightfield.
    pub colour_only: bool,
    /// Draw the water of Lakes, Rivers and Sea nodes upstream (not over a
    /// mask, whose colours read as values).
    pub water: bool,
    /// The project file's folder, which relative file settings (a File
    /// node's heightmap) are resolved from. `None` for an unsaved project.
    pub base_dir: Option<std::path::PathBuf>,
}

/// One evaluation, ready for the viewport.
pub struct Evaluated {
    /// The heightfield; `None` when only the colour was evaluated.
    pub value: Option<Value>,
    /// The colour map to drape, or `None` to clear the albedo.
    pub colour: Option<Arc<ColorGrid>>,
    /// Show the drape flat: a mask, whose colours read as values.
    pub flat: bool,
    /// Water over the heightfield, drawn with it; `None` when dry, off, or
    /// only the colour was evaluated.
    pub water: Option<terrain_core::Water>,
    /// Snow cover from the Snow and Snowfield nodes upstream, drawn with the
    /// heightfield; `None` when there is none or only the colour was evaluated.
    pub snow: Option<terrain_core::Snow>,
    pub info: TerrainInfo,
    pub took: Duration,
}

fn output(
    target: &Target,
    (node, port): &Port,
    spec: GridSpec,
    registry: &NodeRegistry,
    options: &terrain_core::EvalOptions,
) -> anyhow::Result<Value> {
    let mut outputs = terrain_core::evaluate_node(&target.graph, registry, &target.world, spec, node, options)?;
    outputs.remove(port).ok_or_else(|| anyhow::anyhow!("{node} has no output {port}"))
}

/// Evaluate `target` at `res` (any thread).
pub fn evaluate(
    target: &Target,
    res: u32,
    registry: &NodeRegistry,
    gpu: Option<&Gpu>,
    cache: Option<&EvalCache>,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(f32) + Sync)>,
    on_node: Option<&(dyn Fn(&str, f32) + Sync)>,
) -> anyhow::Result<Evaluated> {
    let spec = GridSpec::full_world(&target.world, res)?;
    let base_dir = target.base_dir.as_deref();
    let start = Instant::now();
    // The colour node is downstream of its heightfield, so evaluating it
    // first reports progress for the whole chain and leaves the heightfield
    // in the cache.
    let colour = match &target.colour {
        Some(port) => {
            let options = terrain_core::EvalOptions { gpu, cache, cancel, progress, on_node, base_dir };
            let value = output(target, port, spec, registry, &options)?;
            let colour = match value.color() {
                Some(colour) => colour.clone(),
                None => Arc::new(target.mask_ramp.colourise(value.grid())),
            };
            anyhow::ensure!(colour.spec.width == colour.spec.height, "colour map is not square");
            Some((colour, value.color().is_none()))
        }
        None => None,
    };
    let mask = colour.as_ref().is_some_and(|(_, mask)| *mask);
    let flat = target.mask_flat && mask;
    let colour = colour.map(|(c, _)| c);
    // Water nodes are upstream of the shown terrain, so they come from the
    // cache; without one (the first, synchronous preview) use a fresh one so
    // the shared upstream is evaluated once.
    let own_cache;
    let cache = match cache {
        Some(c) => Some(c),
        None if !mask => {
            own_cache = EvalCache::new(256 << 20);
            Some(&own_cache)
        }
        None => None,
    };
    let value = if target.colour_only {
        None
    } else {
        let progress = if colour.is_some() { None } else { progress };
        let options = terrain_core::EvalOptions { gpu, cache, cancel, progress, on_node, base_dir };
        Some(output(target, &target.height, spec, registry, &options)?)
    };
    let water = match &value {
        Some(shown) if target.water && !mask => {
            let options = terrain_core::EvalOptions { gpu, cache, cancel, on_node, base_dir, ..Default::default() };
            terrain_core::water_over(&target.graph, registry, &target.world, spec, &target.height.0, shown, &options)?
        }
        _ => None,
    };
    let snow = match &value {
        Some(_) if !mask => {
            let options = terrain_core::EvalOptions { gpu, cache, cancel, on_node, base_dir, ..Default::default() };
            terrain_core::snow_over(&target.graph, registry, &target.world, spec, &target.height.0, spec.len(), &options)?
        }
        _ => None,
    };
    // Submit the queued GPU work here, off the UI thread.
    if let Some(gpu) = gpu {
        gpu.flush()?;
    }
    let info = TerrainInfo {
        res,
        size_m: target.world.size_m[0] as f32,
        height_range_m: target.world.height_range_m,
    };
    Ok(Evaluated { value, colour, flat, water, snow, info, took: start.elapsed() })
}

/// Run `f`, turning a panic (wgpu panics on validation errors) into an error.
pub fn catching<T>(f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|panic| {
        let text = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic");
        Err(anyhow::anyhow!("evaluation panicked: {text}"))
    })
}

/// Shared pieces every job needs.
#[derive(Clone)]
pub struct Engine {
    pub registry: Arc<NodeRegistry>,
    pub cache: Arc<EvalCache>,
    pub gpu: Option<Gpu>,
}

/// An evaluation running on a background thread.
pub struct Job {
    pub node: String,
    /// Resolutions evaluated in order (a preview first, then the full one).
    pub resolutions: Vec<u32>,
    pub started: Instant,
    pub cancel: Arc<AtomicBool>,
    /// Progress of the last pass, 0..1, as `f32` bits.
    progress: Arc<AtomicU32>,
    /// The node being computed right now and its own progress 0..1; `None`
    /// between nodes that come from the cache and while the GPU finishes.
    activity: Arc<Mutex<Option<(String, f32)>>>,
    /// Finished evaluations, in order, waiting for the UI thread.
    pub results: Arc<Mutex<Vec<anyhow::Result<Evaluated>>>>,
    /// The thread has nothing more to send.
    pub finished: Arc<AtomicBool>,
}

impl Job {
    pub fn start(target: Target, resolutions: Vec<u32>, engine: Engine) -> Self {
        let job = Self {
            node: target.node.clone(),
            resolutions: resolutions.clone(),
            started: Instant::now(),
            cancel: Arc::default(),
            progress: Arc::default(),
            activity: Arc::default(),
            results: Arc::default(),
            finished: Arc::default(),
        };
        let (cancel, progress, activity, results, finished) = (
            job.cancel.clone(),
            job.progress.clone(),
            job.activity.clone(),
            job.results.clone(),
            job.finished.clone(),
        );
        std::thread::spawn(move || {
            let last = resolutions.len().saturating_sub(1);
            for (i, res) in resolutions.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let report = |p: f32| progress.store(p.to_bits(), Ordering::Relaxed);
                let report: Option<&(dyn Fn(f32) + Sync)> = (i == last).then_some(&report);
                let on_node = |id: &str, f: f32| *activity.lock().unwrap() = Some((id.to_string(), f));
                let result = catching(|| {
                    evaluate(
                        &target,
                        res,
                        &engine.registry,
                        engine.gpu.as_ref(),
                        Some(&engine.cache),
                        Some(&cancel),
                        report,
                        Some(&on_node),
                    )
                });
                *activity.lock().unwrap() = None;
                results.lock().unwrap().push(result);
            }
            finished.store(true, Ordering::Release);
        });
        job
    }

    pub fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed))
    }

    /// The node being computed and its own progress, if any.
    pub fn activity(&self) -> Option<(String, f32)> {
        self.activity.lock().unwrap().clone()
    }

    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    pub fn take_results(&self) -> Vec<anyhow::Result<Evaluated>> {
        self.results.lock().unwrap().drain(..).collect()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
