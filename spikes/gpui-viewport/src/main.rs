//! OpenTerrain editor (M3): the `viewport` crate and a node graph inside a
//! GPUI window on macOS.
//!
//! wgpu renders into a plain `NSView` that GPUI hosts with `NativeView`.
//! GPUI composites its own content over that view, so the transparent layer
//! on top takes mouse input for the camera and draws the stats overlay. One
//! wgpu device serves the window, the engine's GPU nodes and the viewport.
//!
//! The engine's project (graph, parameters, undo history) is the source of
//! truth. The graph pane (vendored `gpui-node-graph`) shows it and sends
//! edits back; the settings panel edits the selected node's parameters.
//! Evaluation always runs on a background thread (see [`job`]).
//!
//! Benchmark: `OT_BENCH_SECS=N` spins for N seconds, prints frame timings
//! and quits. `OT_RES=4096` and `OT_CPU=1` pick the start-up resolution and
//! evaluation device.

mod curve_edit;
mod graph_view;
mod job;
mod renderer;
mod settings;

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::*;
use gpui_node_graph::core::{GraphEvent, GraphState, PortDirection, Viewport as GraphViewport};
use gpui_node_graph::{NodeGraph, NodeGraphTheme};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly as _};
use objc2_app_kit::NSView;
use objc2_foundation::{NSPoint, NSRect, NSSize};
use terrain_core::gpu::GpuDevice as _;
use terrain_core::node::PortType;
use terrain_core::{EditState, EvalCache, History, NodeRegistry, ParamDef, ParamKind, ParamValue, Project};
use viewport::{Camera, Lighting};

use graph_view::Kind;
use job::{Engine, Evaluated, Job, Target};
use renderer::Renderer;
use settings::Scale;

/// Projects the editor can open: (label, file relative to the repository).
const PROJECTS: &[(&str, &str)] = &[
    ("Mesa", "assets/samples/mesa.jlterrain"),
    ("Cone", "assets/samples/cone.jlterrain"),
    ("Steep range", "assets/samples/steep_range.jlterrain"),
    ("Canyonlands", "assets/samples/canyonlands.jlterrain"),
    ("Alpine valleys", "assets/samples/alpine_valleys.jlterrain"),
    ("River coast", "tests/format/v1/river_coast.lterrain"),
    ("Asterfall crown", "tests/format/v1/asterfall_crown.lterrain"),
    ("Alpine range", "tests/format/v1/alpine_range.lterrain"),
];
const RESOLUTIONS: [u32; 3] = [1024, 2048, 4096];
/// Quick preview evaluated before a larger resolution.
const PREVIEW_RES: u32 = 512;
/// Resolution evaluated while a slider is being dragged.
const DRAG_RES: u32 = 256;
/// Memory for cached node results (upstream nodes aren't recomputed when a
/// downstream setting changes).
const CACHE_BYTES: usize = 3 << 30;
/// Column spacing and vertical gap for the automatic graph layout.
const LAYOUT_DX: f32 = 240.0;
const LAYOUT_GAP: f32 = 30.0;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// How the shown heightfield was produced, for the overlay.
struct Loaded {
    node: String,
    res: u32,
    took: Duration,
    on_gpu: bool,
    /// The result stayed on the GPU and went to the viewport directly.
    zero_copy: bool,
}

/// Hand an evaluation to the viewport (main thread): the heightfield, if it
/// was evaluated, and the colour map draped over it (or none, which clears
/// the albedo). `None` when only the colour changed.
fn upload(r: &mut Renderer, node: &str, e: &Evaluated) -> anyhow::Result<Option<Loaded>> {
    let loaded = match &e.value {
        Some(value) => {
            let zero_copy = match value {
                terrain_core::Value::Gpu(_, grid) => {
                    r.compute.flush()?;
                    let buffer = r
                        .compute
                        .raw_buffer(grid.buffer.id())
                        .ok_or_else(|| anyhow::anyhow!("GPU result buffer missing"))?;
                    r.viewport.set_heightfield_from_buffer(&buffer, e.info);
                    true
                }
                other => {
                    r.viewport.set_heightfield(&other.grid().data, e.info);
                    false
                }
            };
            Some(Loaded {
                node: node.into(),
                res: e.info.res,
                took: e.took,
                on_gpu: matches!(value, terrain_core::Value::Gpu(..)),
                zero_copy,
            })
        }
        None => None,
    };
    r.viewport.set_albedo(e.colour.as_ref().map(|c| (&c.data[..], c.spec.width)));
    Ok(loaded)
}

/// What a node shows in the viewport: its first heightfield output, or for a
/// colour node, the heightfield it is built on with its colour map draped
/// over it. `None` when it shows nothing, or when a required input isn't
/// connected yet (so selecting a freshly added node keeps the current view).
fn shown(registry: &NodeRegistry, project: &Project, node: &str) -> Option<(job::Port, Option<job::Port>)> {
    let n = project.graph.node(node)?;
    let schema = registry.schema(&n.type_id)?;
    let inputs = project.graph.input_ports(registry, node).ok()?;
    if inputs.iter().any(|p| !p.optional && project.graph.link_into(node, &p.key).is_none()) {
        return None;
    }
    if let Some(p) = schema.outputs.iter().find(|p| p.ty == PortType::Heightfield) {
        return Some(((node.into(), p.key.clone()), None));
    }
    let colour = schema.outputs.iter().find(|p| p.ty == PortType::ColorMap)?;
    let base = project.graph.base_heightfield(registry, node)?;
    Some((base, Some((node.into(), colour.key.clone()))))
}

/// Lay nodes out left to right by depth when several share a position (the
/// sample projects place nodes on one row).
fn layout_if_overlapping(project: &mut Project, registry: &NodeRegistry) {
    let positions: Vec<_> =
        project.graph.nodes().map(|n| (n.pos[0].round() as i64, n.pos[1].round() as i64)).collect();
    let mut unique = positions.clone();
    unique.sort();
    unique.dedup();
    if unique.len() == positions.len() {
        return;
    }
    let ids: Vec<String> = project.graph.nodes().map(|n| n.id.clone()).collect();
    let mut depth = std::collections::BTreeMap::new();
    // Longest path from a source; the graph is acyclic and small.
    for _ in 0..ids.len() {
        for l in project.graph.links() {
            let d = depth.get(&l.from.0).copied().unwrap_or(0) + 1;
            if depth.get(&l.to.0).copied().unwrap_or(0) < d {
                depth.insert(l.to.0.clone(), d);
            }
        }
    }
    let snap = graph_view::snapshot(&project.graph, registry);
    let mut columns: std::collections::BTreeMap<usize, f32> = Default::default();
    for id in &ids {
        let d = depth.get(id).copied().unwrap_or(0);
        let y = columns.entry(d).or_default();
        let _ = project.graph.set_position(id, [d as f32 * LAYOUT_DX, *y]);
        *y += snap.nodes.get(id).map_or(120.0, |n| n.size.height) + LAYOUT_GAP;
    }
}

/// A viewport that shows every node, for a pane of roughly `size`.
fn fit_graph(project: &Project, size: (f32, f32)) -> GraphViewport {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for n in project.graph.nodes() {
        x0 = x0.min(n.pos[0]);
        y0 = y0.min(n.pos[1]);
        x1 = x1.max(n.pos[0] + 180.0);
        y1 = y1.max(n.pos[1] + 110.0);
    }
    if x0 > x1 {
        return GraphViewport::default();
    }
    let pad = 40.0;
    let zoom = ((size.0 - 2.0 * pad) / (x1 - x0)).min((size.1 - 2.0 * pad) / (y1 - y0)).clamp(0.3, 1.0);
    GraphViewport { zoom, pan: gpui_node_graph::core::Point::new(pad - x0 * zoom, pad - y0 * zoom) }
}

/// One parameter of the selected node in the settings panel.
struct Control {
    def: ParamDef,
    slider: Option<Entity<SliderState>>,
    editor: Option<AnyView>,
}

/// What a running job is for.
#[derive(Clone, Copy, PartialEq)]
enum JobKind {
    /// Preview while a slider is dragged.
    Drag,
    /// A preview, then the full resolution.
    Full,
}

struct Editor {
    renderer: Rc<RefCell<Renderer>>,
    native: NativeView,
    _ns_view: Retained<NSView>,
    camera: Camera,
    drag: Option<(Point<Pixels>, MouseButton)>,
    spinning: bool,
    last_spin: Option<Instant>,
    sun_azimuth: Entity<SliderState>,
    sun_elevation: Entity<SliderState>,
    exaggeration: Entity<SliderState>,
    res: u32,
    use_gpu: bool,
    shadows: bool,
    /// Smoothed frame interval, for the overlay.
    avg_interval: f32,
    bench: Option<Bench>,

    registry: Arc<NodeRegistry>,
    cache: Arc<EvalCache>,
    project: Project,
    project_index: usize,
    history: History,
    clock: Instant,
    graph_view: Entity<NodeGraph<Kind>>,
    /// Node whose settings are shown.
    selected: Option<String>,
    /// Node shown in the viewport.
    viewed: Option<String>,
    controls: Vec<Control>,

    loaded: Option<Loaded>,
    job: Option<(Job, JobKind)>,
    /// A slider moved while a drag preview was running: run another after it.
    drag_pending: bool,
    _poll: Option<Task<()>>,
    /// Progress last drawn, in percent, so polling redraws only on change.
    shown_percent: Option<u32>,
    error: Option<String>,
}

/// `OT_BENCH_SECS=N`: spin for N seconds, print frame timings, quit.
struct Bench {
    seconds: f32,
    started: Option<Instant>,
    intervals_ms: Vec<f32>,
    cpu_ms: Vec<f32>,
}

impl Bench {
    fn from_env() -> Option<Self> {
        let seconds = std::env::var("OT_BENCH_SECS").ok()?.parse().ok()?;
        Some(Self { seconds, started: None, intervals_ms: Vec::new(), cpu_ms: Vec::new() })
    }

    fn report(&self, size: (u32, u32), res: u32, triangles: u64) {
        let mut sorted = self.intervals_ms.clone();
        sorted.sort_by(f32::total_cmp);
        let pct = |p: f32| sorted[((sorted.len() - 1) as f32 * p) as usize];
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let over = |ms: f32| sorted.iter().filter(|&&v| v > ms).count();
        println!(
            "bench: {} frames at {}x{} px, {res}² heightfield, {:.2} M triangles, over {:.1} s\n  \
             frame interval ms: mean {:.2}  p50 {:.2}  p95 {:.2}  p99 {:.2}  max {:.2}  ({:.0} fps)\n  \
             frames > 8.33 ms: {}   > 16.7 ms: {}\n  \
             wgpu encode+present ms: mean {:.2}  max {:.2}",
            sorted.len(),
            size.0,
            size.1,
            triangles as f64 / 1e6,
            self.seconds,
            mean(&sorted),
            pct(0.5),
            pct(0.95),
            pct(0.99),
            sorted[sorted.len() - 1],
            1000.0 / mean(&sorted),
            over(8.34),
            over(16.7),
            mean(&self.cpu_ms),
            self.cpu_ms.iter().copied().fold(0.0, f32::max),
        );
    }
}

impl Editor {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mtm = MainThreadMarker::new().expect("GPUI runs windows on the main thread");
        let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(800.0, 600.0));
        let ns_view = NSView::initWithFrame(NSView::alloc(mtm), rect);
        ns_view.setWantsLayer(true);
        let ptr = NonNull::new(Retained::as_ptr(&ns_view) as *mut _).expect("view pointer");

        // SAFETY: `_ns_view` keeps the view alive as long as the renderer.
        let renderer = unsafe { Renderer::new(ptr) }.expect("wgpu renderer");
        let res = std::env::var("OT_RES").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let use_gpu = std::env::var_os("OT_CPU").is_none();
        // SAFETY: the view is live and in no other view hierarchy.
        let native = unsafe { NativeView::new(ptr, window, cx) }.expect("native views need macOS");
        native.set_background(rgb(0xb8cce4), cx);

        let slider = |min: f32, max: f32, value: f32, cx: &mut Context<Self>| {
            let state = cx.new(|_| SliderState::new().min(min).max(max).step(0.1).default_value(value));
            cx.subscribe(&state, |_, _, _: &SliderEvent, cx| cx.notify()).detach();
            state
        };

        let registry = Arc::new(terrain_nodes::registry());
        let catalog = graph_view::catalog(&registry);
        let graph_view = cx.new(|cx| NodeGraph::new(GraphState::default(), cx).with_catalog(catalog));
        cx.subscribe(&graph_view, |this: &mut Self, _, event: &GraphEvent<String, String, String, Kind>, cx| {
            this.on_graph_event(event, cx)
        })
        .detach();

        let bench = Bench::from_env();
        let camera = renderer.viewport.default_camera();
        let mut editor = Self {
            spinning: bench.is_some(),
            bench,
            renderer: Rc::new(RefCell::new(renderer)),
            native,
            _ns_view: ns_view,
            camera,
            drag: None,
            last_spin: None,
            sun_azimuth: slider(0.0, 360.0, 300.0, cx),
            sun_elevation: slider(2.0, 80.0, 25.0, cx),
            exaggeration: slider(0.5, 4.0, 1.1, cx),
            res,
            use_gpu,
            shadows: true,
            avg_interval: 0.0,
            registry,
            cache: Arc::new(EvalCache::new(CACHE_BYTES)),
            project: Project::default(),
            project_index: 0,
            history: History::new(terrain_core::history::DEFAULT_LIMIT),
            clock: Instant::now(),
            graph_view,
            selected: None,
            viewed: None,
            controls: Vec::new(),
            loaded: None,
            job: None,
            drag_pending: false,
            _poll: None,
            shown_percent: None,
            error: None,
        };
        editor.open_project(0, true, cx);
        editor
    }

    fn engine(&self) -> Engine {
        Engine {
            registry: self.registry.clone(),
            cache: self.cache.clone(),
            gpu: self.use_gpu.then(|| self.renderer.borrow().gpu.clone()),
        }
    }

    fn lighting(&self, cx: &App) -> Lighting {
        Lighting {
            sun_azimuth_deg: self.sun_azimuth.read(cx).value().start(),
            sun_elevation_deg: self.sun_elevation.read(cx).value().start(),
            vertical_exaggeration: self.exaggeration.read(cx).value().start(),
            shadows: self.shadows,
            ..Lighting::default()
        }
    }

    // ---- project --------------------------------------------------------

    /// Open one of [`PROJECTS`]. `first` evaluates a small preview right away,
    /// so the viewport has a terrain before the first frame.
    fn open_project(&mut self, index: usize, first: bool, cx: &mut Context<Self>) {
        let (_, file) = PROJECTS[index];
        let project = match terrain_core::Project::load(&repo_root().join(file), &self.registry) {
            Ok((p, _)) => p,
            Err(e) => {
                self.error = Some(format!("could not open {file}: {e}"));
                cx.notify();
                return;
            }
        };
        self.job = None;
        self.project = project;
        self.project_index = index;
        layout_if_overlapping(&mut self.project, &self.registry);
        self.history.reset();
        self.error = None;
        let viewed = self.project.ui.get("viewed_node").and_then(|v| v.as_str()).map(String::from);
        let viewed = viewed.filter(|id| shown(&self.registry, &self.project, id).is_some()).or_else(|| {
            let ids: Vec<_> = self.project.graph.nodes().map(|n| n.id.clone()).collect();
            ids.into_iter().rev().find(|id| shown(&self.registry, &self.project, id).is_some())
        });
        self.viewed = viewed.clone();
        self.selected = viewed.clone();

        let mut state = GraphState::from_snapshot(graph_view::snapshot(&self.project.graph, &self.registry))
            .unwrap_or_default();
        state.viewport = fit_graph(&self.project, (1000.0, 300.0));
        if let Some(id) = &viewed {
            state.selected_nodes.insert(id.clone());
        }
        self.graph_view.update(cx, |v, cx| {
            if let Err(e) = v.set_graph(state, cx) {
                eprintln!("graph view rejected the project: {e}");
            }
        });
        self.rebuild_controls(cx);

        if first && let Some(target) = self.target(false) {
            let engine = self.engine();
            let shown = job::evaluate(&target, DRAG_RES, &engine.registry, engine.gpu.as_ref(), None, None, None)
                .and_then(|e| upload(&mut self.renderer.borrow_mut(), &target.node, &e));
            match shown {
                Ok(l) => self.loaded = l,
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
        self.camera = self.renderer.borrow().viewport.default_camera();
        if first {
            // At start-up this runs inside AppKit's launch handler. Start the
            // background evaluation once launch has finished, so its GPU work
            // never overlaps the window and surface being set up (a launch
            // crash in an Objective-C exception pointed there).
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(Duration::from_millis(200)).await;
                let _ = this.update(cx, |this, cx| this.evaluate(JobKind::Full, cx));
            })
            .detach();
        } else {
            self.evaluate(JobKind::Full, cx);
        }
        cx.notify();
    }

    fn save(&mut self, cx: &mut Context<Self>) {
        let (_, file) = PROJECTS[self.project_index];
        if let Some(v) = &self.viewed {
            if !self.project.ui.is_object() {
                self.project.ui = serde_json::json!({});
            }
            self.project.ui["viewed_node"] = serde_json::Value::String(v.clone());
        }
        match self.project.save(&repo_root().join(file)) {
            Ok(()) => {
                self.history.mark_saved();
                self.error = None;
            }
            Err(e) => self.error = Some(format!("save failed: {e}")),
        }
        cx.notify();
    }

    /// Record an edit made since `before` for undo.
    fn record(&mut self, label: &str, merge: Option<&str>, before: EditState) {
        let now = self.clock.elapsed().as_secs_f64();
        self.history.record(label, merge, now, before);
    }

    /// Show the engine graph's current state in the graph pane.
    fn sync_graph(&mut self, cx: &mut Context<Self>) {
        let snap = graph_view::snapshot(&self.project.graph, &self.registry);
        self.graph_view.update(cx, |v, cx| {
            if let Err(e) = v.reconcile(snap, cx) {
                eprintln!("graph view rejected an update: {e}");
            }
        });
    }

    fn undo(&mut self, redo: bool, cx: &mut Context<Self>) {
        let current = EditState::of(&self.project);
        let step = if redo { self.history.redo(current) } else { self.history.undo(current) };
        let Some((state, _label)) = step else { return };
        state.apply_to(&mut self.project);
        for id in [&mut self.selected, &mut self.viewed] {
            if id.as_ref().is_some_and(|n| self.project.graph.node(n).is_none()) {
                *id = None;
            }
        }
        self.sync_graph(cx);
        self.rebuild_controls(cx);
        self.evaluate(JobKind::Full, cx);
    }

    // ---- graph pane ------------------------------------------------------

    fn on_graph_event(&mut self, event: &GraphEvent<String, String, String, Kind>, cx: &mut Context<Self>) {
        if std::env::var_os("OT_DEBUG").is_some()
            && !matches!(event, GraphEvent::PointerMoved { .. } | GraphEvent::NodeHoverChanged { .. })
        {
            eprintln!("graph event: {event:?}");
        }
        match event {
            GraphEvent::SelectionChanged { nodes, .. } if nodes.len() == 1 => {
                let id = nodes.iter().next().cloned();
                self.select(id, cx);
            }
            GraphEvent::NodesMoved { nodes } => {
                let before = EditState::of(&self.project);
                for (id, p) in nodes {
                    let _ = self.project.graph.set_position(id, [p.x, p.y]);
                }
                self.record("Move nodes", Some("move"), before);
            }
            GraphEvent::ConnectionRequested { source, target } => {
                let (Some(a), Some(b)) = (graph_view::parse_port(source), graph_view::parse_port(target)) else {
                    return;
                };
                let (from, to) = if a.1 == PortDirection::Output { (a, b) } else { (b, a) };
                let before = EditState::of(&self.project);
                match self.project.graph.connect(&self.registry, &from.0, &from.2, &to.0, &to.2) {
                    Ok(()) => {
                        self.record("Connect", None, before);
                        self.error = None;
                        if self.selected.as_ref() == Some(&to.0)
                            && shown(&self.registry, &self.project, &to.0).is_some()
                        {
                            self.viewed = Some(to.0.clone());
                        }
                        self.evaluate(JobKind::Full, cx);
                    }
                    Err(e) => self.error = Some(format!("can't connect: {e}")),
                }
                self.sync_graph(cx);
            }
            GraphEvent::ConnectionRemoved { id } => {
                if let Some((node, key)) = graph_view::parse_connection_target(id) {
                    let before = EditState::of(&self.project);
                    self.project.graph.disconnect(&node, &key);
                    self.record("Disconnect", None, before);
                    self.sync_graph(cx);
                    self.evaluate(JobKind::Full, cx);
                }
            }
            GraphEvent::NodesDeleted { ids } => {
                let before = EditState::of(&self.project);
                for id in ids {
                    let _ = self.project.remove_node(id);
                }
                self.record("Delete nodes", None, before);
                self.error = None;
                for id in [&mut self.selected, &mut self.viewed] {
                    if id.as_ref().is_some_and(|n| ids.contains(n)) {
                        *id = None;
                    }
                }
                self.sync_graph(cx);
                self.rebuild_controls(cx);
                self.evaluate(JobKind::Full, cx);
            }
            GraphEvent::CreateNode { item_id, position, connect_from, connect_to, connect_direction, .. } => {
                let before = EditState::of(&self.project);
                let id = match self.project.graph.add_node(&self.registry, item_id, [position.x, position.y]) {
                    Ok(id) => id,
                    Err(e) => {
                        self.error = Some(format!("can't add {item_id}: {e}"));
                        cx.notify();
                        return;
                    }
                };
                if let (Some(existing), Some(key), Some(direction)) = (connect_from, connect_to, connect_direction)
                    && let Some((other, _, other_key)) = graph_view::parse_port(existing)
                {
                    let result = if *direction == PortDirection::Output {
                        self.project.graph.connect(&self.registry, &other, &other_key, &id, key)
                    } else {
                        self.project.graph.connect(&self.registry, &id, key, &other, &other_key)
                    };
                    if let Err(e) = result {
                        self.error = Some(format!("can't connect: {e}"));
                    }
                }
                self.record("Add node", None, before);
                self.sync_graph(cx);
                self.graph_view.update(cx, |v, cx| {
                    v.graph.selected_nodes = [id.clone()].into_iter().collect();
                    cx.notify();
                });
                self.select(Some(id), cx);
            }
            GraphEvent::Undo => self.undo(false, cx),
            GraphEvent::Redo => self.undo(true, cx),
            _ => {}
        }
    }

    /// Show a node's settings, and view it if it has a heightfield output.
    fn select(&mut self, id: Option<String>, cx: &mut Context<Self>) {
        if id == self.selected {
            return;
        }
        self.selected = id.clone();
        self.rebuild_controls(cx);
        if let Some(id) = id
            && shown(&self.registry, &self.project, &id).is_some()
            && self.viewed.as_ref() != Some(&id)
        {
            self.viewed = Some(id);
            self.evaluate(JobKind::Full, cx);
        }
        cx.notify();
    }

    // ---- settings panel --------------------------------------------------

    fn rebuild_controls(&mut self, cx: &mut Context<Self>) {
        self.controls.clear();
        let Some(node) = self.selected.as_ref().and_then(|id| self.project.graph.node(id)) else { return };
        let Some(schema) = self.registry.schema(&node.type_id) else { return };
        let params = node.params.clone();
        for def in schema.params.clone() {
            let value = params.get(&def.key).cloned().unwrap_or_else(|| def.default.clone());
            let slider = Scale::of(&def).map(|scale| {
                let v = value.as_f64().unwrap_or(scale.min);
                let state = cx.new(|_| scale.slider(v, settings::step_of(&def)));
                let key = def.key.clone();
                cx.subscribe(&state, move |this: &mut Self, _, event: &SliderEvent, cx| {
                    this.on_slider(&key, scale, event, cx)
                })
                .detach();
                state
            });
            let editor = match def.kind {
                ParamKind::Curve => {
                    let e = cx.new(|_| curve_edit::CurveEditor::new(&value));
                    self.subscribe_editor(&e, &def.key, cx);
                    Some(e.into())
                }
                ParamKind::Gradient => {
                    let e = cx.new(|cx| curve_edit::GradientEditor::new(&value, cx));
                    self.subscribe_editor(&e, &def.key, cx);
                    Some(e.into())
                }
                _ => None,
            };
            self.controls.push(Control { def, slider, editor });
        }
    }

    fn subscribe_editor<E: EventEmitter<curve_edit::EditEvent>>(
        &mut self,
        editor: &Entity<E>,
        key: &str,
        cx: &mut Context<Self>,
    ) {
        let key = key.to_string();
        cx.subscribe(editor, move |this: &mut Self, _, event: &curve_edit::EditEvent, cx| {
            let curve_edit::EditEvent::Changed { value, released } = event;
            this.use_custom_preset(&key, cx);
            let kind = if *released { JobKind::Full } else { JobKind::Drag };
            this.set_param(&key, value.clone(), kind, cx);
        })
        .detach();
    }

    /// Editing a gradient on a node with gradient presets (Colourise) only
    /// shows once the preset is "custom", so switch to it.
    fn use_custom_preset(&mut self, key: &str, cx: &mut Context<Self>) {
        let Some(node) = self.selected.as_ref().and_then(|id| self.project.graph.node(id)) else { return };
        let Some(schema) = self.registry.schema(&node.type_id) else { return };
        let is_gradient = schema.param(key).is_some_and(|d| matches!(d.kind, ParamKind::Gradient));
        let preset = schema.param("preset").and_then(|d| match &d.kind {
            ParamKind::Enum { options } => options.iter().any(|(k, _)| k == "custom").then_some(d),
            _ => None,
        });
        let current = node.params.get("preset").cloned().or_else(|| preset.map(|d| d.default.clone()));
        if is_gradient && preset.is_some() && current != Some(ParamValue::Text("custom".into())) {
            self.set_param("preset", ParamValue::Text("custom".into()), JobKind::Drag, cx);
        }
    }

    fn on_slider(&mut self, key: &str, scale: Scale, event: &SliderEvent, cx: &mut Context<Self>) {
        let (raw, released) = match event {
            SliderEvent::Change(v) => (v.start(), false),
            SliderEvent::Release(v) => (v.start(), true),
        };
        let value = scale.value(scale.from_slider(raw));
        self.set_param(key, value, if released { JobKind::Full } else { JobKind::Drag }, cx);
    }

    fn set_param(&mut self, key: &str, value: ParamValue, kind: JobKind, cx: &mut Context<Self>) {
        let Some(id) = self.selected.clone() else { return };
        let current = self.project.graph.node(&id).and_then(|n| n.params.get(key)).cloned();
        if current.as_ref() == Some(&value) && kind == JobKind::Drag {
            return;
        }
        let before = EditState::of(&self.project);
        if let Err(e) = self.project.graph.set_param(&self.registry, &id, key, value) {
            self.error = Some(format!("{e}"));
            cx.notify();
            return;
        }
        self.record("Change setting", Some(&format!("param:{id}:{key}")), before);
        self.evaluate(kind, cx);
        cx.notify();
    }

    // ---- evaluation ------------------------------------------------------

    fn target(&self, colour_only: bool) -> Option<Target> {
        let node = self.viewed.clone()?;
        let (height, colour) = shown(&self.registry, &self.project, &node)?;
        Some(Target {
            graph: self.project.graph.clone(),
            world: self.project.world.clone(),
            node,
            height,
            colour_only: colour_only && colour.is_some(),
            colour,
        })
    }

    /// The edit only changes the colour of what is shown: the selected node
    /// is the viewed colour node, and its heightfield is already shown at the
    /// chosen resolution. Such edits skip the heightfield and the preview.
    fn colour_edit(&self) -> bool {
        let (Some(viewed), Some(loaded)) = (&self.viewed, &self.loaded) else { return false };
        self.selected.as_ref() == Some(viewed)
            && loaded.node == *viewed
            && loaded.res == self.res
            && shown(&self.registry, &self.project, viewed).is_some_and(|(_, c)| c.is_some())
    }

    /// Start evaluating the viewed node in the background.
    fn evaluate(&mut self, kind: JobKind, cx: &mut Context<Self>) {
        if kind == JobKind::Drag && matches!(&self.job, Some((j, JobKind::Drag)) if !j.is_finished()) {
            // Let the running preview finish; run the latest value after it.
            self.drag_pending = true;
            return;
        }
        self.drag_pending = false;
        let colour_edit = self.colour_edit();
        let Some(target) = self.target(colour_edit && kind == JobKind::Drag) else {
            self.job = None;
            return;
        };
        let resolutions = match kind {
            // Colouring is per sample and the heightfield comes from the
            // cache, so a colour drag runs at the shown resolution.
            _ if colour_edit => vec![self.res],
            JobKind::Drag => vec![DRAG_RES],
            JobKind::Full if self.res > PREVIEW_RES => vec![PREVIEW_RES, self.res],
            JobKind::Full => vec![self.res],
        };
        self.job = Some((Job::start(target, resolutions, self.engine()), kind));
        self.shown_percent = None;
        self._poll = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(33)).await;
                let running = this.update(cx, |this, cx| this.poll_job(cx)).unwrap_or(false);
                if !running {
                    break;
                }
            }
        }));
        cx.notify();
    }

    /// Show finished evaluations; false once nothing is running.
    fn poll_job(&mut self, cx: &mut Context<Self>) -> bool {
        let Some((job, kind)) = &self.job else { return false };
        let kind = *kind;
        let finished = job.is_finished();
        let ready = job.take_results();
        let node = job.node.clone();
        let mut changed = !ready.is_empty();
        for result in ready {
            let mut r = self.renderer.borrow_mut();
            match result.and_then(|e| job::catching(|| upload(&mut r, &node, &e))) {
                Ok(loaded) => {
                    if loaded.is_some() {
                        self.loaded = loaded;
                    }
                    self.error = None;
                }
                Err(e) if e.to_string().to_lowercase().contains("cancel") => {}
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
        let percent = (self.job.as_ref().map_or(0.0, |(j, _)| j.progress()) * 100.0) as u32;
        if self.shown_percent != Some(percent) {
            self.shown_percent = Some(percent);
            changed = true;
        }
        if finished {
            self.job = None;
            changed = true;
            if kind == JobKind::Drag && self.drag_pending {
                self.evaluate(JobKind::Drag, cx);
                return true;
            }
        }
        if changed {
            cx.notify();
        }
        !finished
    }
}

fn labelled(label: &str, value: String, slider: &Entity<SliderState>) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .justify_between()
                .text_sm()
                .child(label.to_string())
                .child(div().text_color(rgb(0x8a8f98)).child(value)),
        )
        .child(Slider::new(slider))
}

fn section(title: &str) -> Div {
    div().text_sm().text_color(rgb(0x8a8f98)).child(title.to_string())
}

impl Editor {
    fn render_settings(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut panel = div()
            .id("settings")
            .w(px(300.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .overflow_y_scroll()
            .bg(rgb(0x1d1f23))
            .text_color(rgb(0xe6e6e6));
        let Some(node) = self.selected.as_ref().and_then(|id| self.project.graph.node(id)).cloned() else {
            return panel.child(section("Select a node to edit its settings."));
        };
        let schema = self.registry.schema(&node.type_id);
        panel = panel
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(div().text_lg().child(schema.map_or(node.type_id.clone(), |s| s.label.clone())))
                    .child(div().text_xs().text_color(rgb(0x8a8f98)).child(format!("{} · {}", node.id, node.type_id))),
            )
            .children(
                schema
                    .filter(|s| !s.description.is_empty())
                    .map(|s| div().text_xs().text_color(rgb(0xb0b4bb)).child(s.description.clone())),
            );
        for (i, c) in self.controls.iter().enumerate() {
            let value = node.params.get(&c.def.key).cloned().unwrap_or_else(|| c.def.default.clone());
            let label = c.def.label.clone();
            let element: AnyElement = match (&c.def.kind, &c.slider) {
                _ if c.editor.is_some() => div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_sm()
                            .child(label)
                            .child(div().text_xs().text_color(rgb(0x8a8f98)).child(match c.def.kind {
                                ParamKind::Curve => "double-click: add/remove point",
                                _ => "double-click bar: add stop",
                            })),
                    )
                    .children(c.editor.clone())
                    .into_any_element(),
                (_, Some(slider)) => {
                    labelled(&label, settings::format_value(&c.def, &value), slider).into_any_element()
                }
                (ParamKind::Bool, _) => {
                    let on = matches!(value, ParamValue::Bool(true));
                    let key = c.def.key.clone();
                    let mut b = Button::new(("bool", i))
                        .label(format!("{label}: {}", if on { "On" } else { "Off" }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.set_param(&key, ParamValue::Bool(!on), JobKind::Full, cx)
                        }));
                    if on {
                        b = b.primary();
                    }
                    b.into_any_element()
                }
                (ParamKind::Enum { options }, _) => {
                    let current = match &value {
                        ParamValue::Text(t) => t.clone(),
                        _ => String::new(),
                    };
                    let mut row = div().flex().flex_wrap().gap_1();
                    for (j, (k, l)) in options.iter().enumerate() {
                        let (key, choice) = (c.def.key.clone(), k.clone());
                        let mut b = Button::new(("choice", i * 100 + j)).label(l.clone()).on_click(cx.listener(
                            move |this, _, _, cx| {
                                this.set_param(&key, ParamValue::Text(choice.clone()), JobKind::Full, cx)
                            },
                        ));
                        if *k == current {
                            b = b.primary();
                        }
                        row = row.child(b);
                    }
                    div().flex().flex_col().gap_1().child(div().text_sm().child(label)).child(row).into_any_element()
                }
                _ => div()
                    .flex()
                    .justify_between()
                    .text_sm()
                    .child(label)
                    .child(div().text_xs().text_color(rgb(0x8a8f98)).child("not editable yet"))
                    .into_any_element(),
            };
            panel = panel.child(element);
        }
        panel
    }
}

impl Render for Editor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.spinning {
            let now = Instant::now();
            if let Some(last) = self.last_spin {
                self.camera.yaw += (now - last).as_secs_f32() * 0.3;
            }
            self.last_spin = Some(now);
            window.request_animation_frame();
        } else {
            self.last_spin = None;
        }

        let mut lighting = self.lighting(cx);
        // OT_BENCH_SUN=1: sweep the sun every frame (recomputes the shadow map).
        if let Some(started) = self.bench.as_ref().and_then(|b| b.started)
            && std::env::var_os("OT_BENCH_SUN").is_some()
        {
            lighting.sun_azimuth_deg += started.elapsed().as_secs_f32() * 40.0;
        }
        let camera = self.camera;
        let stats = self.renderer.borrow().stats;
        let interval_ms = stats.interval.as_secs_f32() * 1000.0;
        if interval_ms > 0.0 && interval_ms < 200.0 {
            self.avg_interval =
                if self.avg_interval == 0.0 { interval_ms } else { self.avg_interval * 0.9 + interval_ms * 0.1 };
        }
        if let Some(bench) = &mut self.bench {
            let now = Instant::now();
            let started = *bench.started.get_or_insert(now);
            // Skip the first half second while the window settles.
            if (now - started).as_secs_f32() > 0.5 && interval_ms > 0.0 {
                bench.intervals_ms.push(interval_ms);
                bench.cpu_ms.push(stats.cpu.as_secs_f32() * 1000.0);
            }
            if (now - started).as_secs_f32() > bench.seconds + 0.5 && !bench.intervals_ms.is_empty() {
                bench.report(stats.size, self.res, stats.render.triangles);
                self.bench = None;
                cx.quit();
            }
        }
        let fps = if self.spinning && self.avg_interval > 0.0 { 1000.0 / self.avg_interval } else { 0.0 };
        let title = |id: &str| {
            self.project
                .graph
                .node(id)
                .and_then(|n| self.registry.schema(&n.type_id))
                .map_or(id.to_string(), |s| format!("{} ({id})", s.label))
        };
        let shown = match &self.loaded {
            Some(l) => format!(
                "{} at {}² in {} ms on the {}{}",
                title(&l.node),
                l.res,
                l.took.as_millis(),
                if l.on_gpu { "GPU" } else { "CPU" },
                if l.zero_copy { ", heights stayed on the GPU" } else { "" },
            ),
            None => "nothing shown".into(),
        };
        let status = match &self.job {
            Some((job, kind)) => format!(
                "{} {}… {:.0}% ({:.1} s)  ·  showing {}",
                if *kind == JobKind::Drag { "previewing" } else { "evaluating" },
                job.resolutions.iter().map(|r| format!("{r}²")).collect::<Vec<_>>().join(" → "),
                job.progress() * 100.0,
                job.started.elapsed().as_secs_f32(),
                shown,
            ),
            None if self.viewed.is_none() => "Select a node with a heightfield output to view it.".into(),
            None => shown,
        };
        let overlay_text = format!(
            "{}  ·  {}×{} px  ·  {} levels, {:.2} M tris  ·  encode+present {:.2} ms  ·  {}\n{}",
            self.renderer.borrow().adapter_name,
            stats.size.0,
            stats.size.1,
            stats.render.levels,
            stats.render.triangles as f64 / 1e6,
            stats.cpu.as_secs_f32() * 1000.0,
            if self.spinning { format!("{fps:.0} fps") } else { "idle".into() },
            status,
        );
        let progress_bar = self.job.as_ref().filter(|(_, k)| *k == JobKind::Full).map(|(job, _)| {
            div()
                .mt_1()
                .h(px(4.0))
                .w_full()
                .rounded_sm()
                .bg(hsla(0.0, 0.0, 1.0, 0.2))
                .child(div().h_full().rounded_sm().bg(rgb(0x7cc4ff)).w(relative(job.progress().clamp(0.02, 1.0))))
        });

        let renderer = self.renderer.clone();
        let viewport = div()
            .relative()
            .flex_1()
            .w_full()
            .child(self.native.clone())
            .child(
                div()
                    .id("viewport-input")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e: &MouseDownEvent, _, _| {
                            let button = if e.modifiers.shift { MouseButton::Right } else { MouseButton::Left };
                            this.drag = Some((e.position, button));
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(|this, e: &MouseDownEvent, _, _| this.drag = Some((e.position, MouseButton::Right))),
                    )
                    .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None))
                    .on_mouse_up(MouseButton::Right, cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None))
                    .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                        let Some((from, button)) = this.drag else { return };
                        if e.pressed_button.is_none() {
                            this.drag = None;
                            return;
                        }
                        let d = e.position - from;
                        let (dx, dy) = (f32::from(d.x), f32::from(d.y));
                        if button == MouseButton::Right {
                            let k = this.camera.distance * 0.0015;
                            this.camera.pan(-dx * k, dy * k);
                        } else {
                            this.camera.orbit(dx * 0.006, dy * 0.006);
                        }
                        this.drag = Some((e.position, button));
                        cx.notify();
                    }))
                    .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| {
                        let dy = f32::from(e.delta.pixel_delta(px(16.0)).y);
                        this.camera.zoom((1.0 - dy * 0.004).clamp(0.5, 1.5));
                        cx.notify();
                    }))
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, _, window, _| {
                                let scale = window.scale_factor();
                                let w = (f32::from(bounds.size.width) * scale).round() as u32;
                                let h = (f32::from(bounds.size.height) * scale).round() as u32;
                                if let Err(e) = renderer.borrow_mut().render(w, h, &camera, &lighting) {
                                    eprintln!("frame skipped: {e}");
                                }
                            },
                        )
                        .size_full(),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_3()
                            .left_3()
                            .right_3()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(hsla(0.0, 0.0, 0.0, 0.55))
                            .text_color(rgb(0xffffff))
                            .text_xs()
                            .font_family("Menlo")
                            .whitespace_normal()
                            .children(overlay_text.lines().map(|l| div().child(l.to_string())).collect::<Vec<_>>())
                            .children(progress_bar),
                    ),
            );

        let mut projects = div().flex().flex_col().gap_1();
        for (i, (label, _)) in PROJECTS.iter().enumerate() {
            let mut button = Button::new(("project", i))
                .label(*label)
                .on_click(cx.listener(move |this, _, _, cx| this.open_project(i, false, cx)));
            if i == self.project_index {
                button = button.primary();
            }
            projects = projects.child(button);
        }
        let mut resolutions = div().flex().gap_1();
        for (i, &res) in RESOLUTIONS.iter().enumerate() {
            let mut button =
                Button::new(("res", i)).label(format!("{res}²")).on_click(cx.listener(move |this, _, _, cx| {
                    this.res = res;
                    this.evaluate(JobKind::Full, cx);
                }));
            if res == self.res {
                button = button.primary();
            }
            resolutions = resolutions.child(button);
        }
        let mut devices = div().flex().gap_1();
        for (i, gpu) in [false, true].into_iter().enumerate() {
            let mut button = Button::new(("device", i)).label(if gpu { "GPU" } else { "CPU" }).on_click(
                cx.listener(move |this, _, _, cx| {
                    this.use_gpu = gpu;
                    this.evaluate(JobKind::Full, cx);
                }),
            );
            if gpu == self.use_gpu {
                button = button.primary();
            }
            devices = devices.child(button);
        }
        let modified = self.history.is_modified();

        let sidebar = div()
            .id("sidebar")
            .w(px(220.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .overflow_y_scroll()
            .bg(rgb(0x1d1f23))
            .text_color(rgb(0xe6e6e6))
            .child(div().text_lg().child("OpenTerrain"))
            .child(section("Project"))
            .child(projects)
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        Button::new("save")
                            .label(if modified { "Save •" } else { "Save" })
                            .on_click(cx.listener(|this, _, _, cx| this.save(cx))),
                    )
                    .child(
                        Button::new("undo").label("Undo").on_click(cx.listener(|this, _, _, cx| this.undo(false, cx))),
                    )
                    .child(
                        Button::new("redo").label("Redo").on_click(cx.listener(|this, _, _, cx| this.undo(true, cx))),
                    ),
            )
            .child(section("Resolution"))
            .child(resolutions)
            .child(section("Evaluate on"))
            .child(devices)
            .child(labelled("Sun azimuth", format!("{:.0}°", lighting.sun_azimuth_deg), &self.sun_azimuth))
            .child(labelled("Sun elevation", format!("{:.0}°", lighting.sun_elevation_deg), &self.sun_elevation))
            .child(labelled(
                "Vertical exaggeration",
                format!("{:.1}×", lighting.vertical_exaggeration),
                &self.exaggeration,
            ))
            .child(
                div()
                    .flex()
                    .gap_1()
                    .child(
                        Button::new("shadows").label(if self.shadows { "Shadows on" } else { "Shadows off" }).on_click(
                            cx.listener(|this, _, _, cx| {
                                this.shadows = !this.shadows;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(Button::new("spin").label(if self.spinning { "Stop" } else { "Spin" }).on_click(
                        cx.listener(|this, _, _, cx| {
                            this.spinning = !this.spinning;
                            cx.notify();
                        }),
                    )),
            )
            .child(div().text_xs().text_color(rgb(0x8a8f98)).child(
                "Viewport: drag to orbit, right-drag to pan, scroll to zoom. Graph: Tab or double-click to add a \
                 node, drag between ports to connect, Delete to remove, F to fit.",
            ))
            .children(self.error.clone().map(|e| div().text_xs().text_color(rgb(0xff6b6b)).child(e)));

        let centre = div().flex_1().h_full().flex().flex_col().child(viewport).child(
            div()
                .h(relative(0.38))
                .w_full()
                .border_t_1()
                .border_color(rgb(0x30333a))
                .bg(rgb(0x15171a))
                .child(self.graph_view.clone()),
        );

        div().flex().size_full().child(sidebar).child(centre).child(self.render_settings(cx))
    }
}

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        gpui_node_graph::init(cx);
        // gpui-kit binds Tab to focus navigation; inside the graph it opens the
        // add-node menu (the deeper context wins).
        cx.bind_keys([KeyBinding::new("tab", gpui_node_graph::actions::OpenCatalog, Some("NodeGraph && !text_entry"))]);
        gpui_node_graph::set_node_graph_theme(cx, NodeGraphTheme::dark());
        let bounds = Bounds::centered(None, size(px(1600.0), px(1000.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions { title: Some("OpenTerrain".into()), ..Default::default() }),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| Editor::new(window, cx))).expect("open window");
        cx.activate(true);
    });
}
