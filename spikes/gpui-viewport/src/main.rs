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

mod catalog_panel;
mod catalog_preview;
mod curve_edit;
mod cursor;
mod editor_dock;
mod export;
mod export_panel;
mod file_param;
mod map_view;
mod polygon_edit;
mod graph_view;
mod job;
mod mask_view;
mod nav_gizmo;
mod number_field;
mod preferences;
mod preferences_view;
mod project_panel;
mod info_view;
mod recent;
mod renderer;
mod satmap_browser;
mod satmap_range;
mod settings;
mod store;
mod ui;
mod viewport_toolbar;
mod water_appearance_view;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpui_kit::assets::AllAssets as AppAssets;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{DockArea, DockEvent, DockPlacement, DragPanel};
use gpui_kit::component::switch::Switch;
use gpui_kit::component::menu::{ContextMenuExt as _, DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{Disableable as _, Icon, IconName, TitleBar};
use gpui_kit::*;
use gpui_node_graph::{NodeGraph, RoutingChanged};
use gpui_node_graph::core::{GraphEvent, GraphState, PortDirection, Viewport as GraphViewport};
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly as _};
use objc2_app_kit::NSView;
use objc2_foundation::{NSPoint, NSRect, NSSize};
use terrain_core::gpu::GpuDevice as _;
use terrain_core::node::PortType;
use terrain_core::{EditState, EvalCache, GraphFragment, History, NodeRegistry, ParamDef, ParamKind, ParamValue, Project};
use viewport::{Camera, Lighting};

use graph_view::Kind;
use job::{Engine, Evaluated, Job, Target};
use preferences::{EvaluationDevice, PreferenceStore};
use preferences_view::{OpenPreferences, PreferencesView};
use number_field::{NumberEdit, NumberField, NumberRange};
use renderer::Renderer;
use water_appearance_view::WaterAppearanceControls;

const ADD_NODE_KEYS: [&str; 2] = ["shift-a", "tab"];
const SETTINGS_KEY: &str = "cmd-,";
const EDITOR_TITLE_BAR_HEIGHT: Pixels = px(32.0);
/// How long an evaluation runs before the graph's status chip shows it, so
/// quick ones don't flicker.
const CHIP_DELAY: Duration = Duration::from_millis(150);

actions!(openterrain, [
    NewProject, OpenProject, SaveProject, SaveProjectAs, Undo, Redo, Quit,
    ToggleLeftDock, ToggleRightDock, ToggleBottomDock,
    ToggleProjectPanel, ToggleSamplesPanel, ToggleCatalogPanel, ToggleInfoPanel, ToggleInspectorPanel, ToggleGraphPanel, ToggleMapPanel, ResetLayout,
    ExportAll, ShowExportPanel, ToggleExportPanel,
]);

/// Work to do once unsaved changes are dealt with (see `Editor::confirm_discard`).
type AfterSave = Box<dyn FnOnce(&mut Editor, &mut Window, &mut Context<Editor>)>;

/// Bundled terrain recipes: (label, file relative to
/// the repository).
const SAMPLES: &[(&str, &str)] = &[
    ("Mesa", "assets/samples/mesa.jlterrain"),
    ("Cone", "assets/samples/cone.jlterrain"),
    ("Steep range", "assets/samples/steep_range.jlterrain"),
    ("Canyonlands", "assets/samples/canyonlands.jlterrain"),
    ("Alpine valleys", "assets/samples/alpine_valleys.jlterrain"),
    ("Island coast", "assets/samples/island_coast.jlterrain"),
    ("River coast", "tests/format/v1/river_coast.lterrain"),
    ("Asterfall crown", "tests/format/v1/asterfall_crown.lterrain"),
    ("Alpine range", "tests/format/v1/alpine_range.lterrain"),
];
/// Quick preview evaluated before a larger resolution.
/// The viewport's starting lens, in millimetres (full frame): close to the
/// eye's own view.
const DEFAULT_LENS_MM: f64 = 28.0;
const DEFAULT_HAZE: f64 = viewport::DEFAULT_HAZE as f64;
const PREVIEW_RES: u32 = 512;
/// Resolution evaluated while a number is being scrubbed.
const DRAG_RES: u32 = 256;
/// Column spacing and vertical gap for the automatic graph layout.
const LAYOUT_DX: f32 = 240.0;
const LAYOUT_GAP: f32 = 30.0;

/// The samples' files, resolved once: (label, path).
fn sample_paths() -> &'static [(&'static str, PathBuf)] {
    static PATHS: std::sync::OnceLock<Vec<(&'static str, PathBuf)>> = std::sync::OnceLock::new();
    PATHS.get_or_init(|| {
        SAMPLES
            .iter()
            .map(|(label, file)| {
                let file = repo_root().join(file);
                (*label, std::fs::canonicalize(&file).unwrap_or(file))
            })
            .collect()
    })
}

/// A project's name: a sample's label, else its file name.
fn project_name(path: &Path) -> String {
    match sample_paths().iter().find(|(_, file)| file == path) {
        Some((label, _)) => (*label).into(),
        None => path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
    }
}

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
    /// The heightfield shown, for the preview saved with the project.
    heights: terrain_core::Value,
}

/// Hand an evaluation to the viewport (main thread): the heightfield, if it
/// was evaluated, and the colour map draped over it (or none, which clears
/// the albedo). `None` when only the colour changed.
fn upload(r: &mut Renderer, node: &str, e: &Evaluated) -> anyhow::Result<Option<Loaded>> {
    let loaded = match &e.value {
        Some(value) => {
            r.viewport.set_water(e.water.as_ref().map(|w| (&w.depth[..], e.info.res)));
            r.viewport.set_snow(e.snow.as_ref().map(|s| (&s.cover[..], e.info.res)));
            let zero_copy = match (value, &e.water) {
                // Water raises the drawn surface to its level.
                (_, Some(water)) => {
                    r.viewport.set_heightfield(&water.surface, e.info);
                    false
                }
                (terrain_core::Value::Gpu(_, grid), None) => {
                    r.compute.flush()?;
                    let buffer = r
                        .compute
                        .raw_buffer(grid.buffer.id())
                        .ok_or_else(|| anyhow::anyhow!("GPU result buffer missing"))?;
                    r.viewport.set_heightfield_from_buffer(&buffer, e.info);
                    true
                }
                (other, None) => {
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
                heights: value.clone(),
            })
        }
        None => None,
    };
    r.viewport.set_albedo(e.colour.as_ref().map(|c| (&c.data[..], c.spec.width)));
    r.viewport.set_albedo_flat(e.flat);
    Ok(loaded)
}

/// What a node shows in the viewport: its first heightfield output, or for a
/// colour node, the heightfield it is built on with its colour map draped
/// over it. `None` when it shows nothing, or when a required input isn't
/// connected yet (so selecting a freshly added node keeps the current view).
fn shown(
    registry: &NodeRegistry,
    project: &Project,
    node: &str,
    output: Option<&str>,
) -> Option<(job::Port, Option<job::Port>)> {
    project.graph.node(node)?;
    let inputs = project.graph.input_ports(registry, node).ok()?;
    if inputs.iter().any(|p| !p.optional && project.graph.link_into(node, &p.key).is_none()) {
        return None;
    }
    let viewable = viewable_outputs(registry, project, node);
    // The chosen output, else a heightfield, a colour map, then a mask.
    let chosen = output
        .and_then(|key| viewable.iter().find(|p| p.key == key))
        .or_else(|| {
            [PortType::Heightfield, PortType::ColorMap, PortType::Mask]
                .iter()
                .find_map(|ty| viewable.iter().find(|p| p.ty == *ty))
        })?;
    if chosen.ty == PortType::Heightfield {
        return Some(((node.into(), chosen.key.clone()), None));
    }
    // A colour map or mask drapes over the terrain it belongs to: the node's
    // own heightfield, or the nearest one upstream.
    let base = project.graph.base_heightfield(registry, node)?;
    Some((base, Some((node.into(), chosen.key.clone()))))
}

/// The outputs of `node` the viewport can show: heightfields, colour maps
/// and masks, in port order.
fn viewable_outputs(registry: &NodeRegistry, project: &Project, node: &str) -> Vec<terrain_core::node::PortDef> {
    let Some(schema) = project.graph.node(node).and_then(|n| registry.schema(&n.type_id)) else {
        return Vec::new();
    };
    schema
        .outputs
        .iter()
        .filter(|p| matches!(p.ty, PortType::Heightfield | PortType::ColorMap | PortType::Mask))
        .cloned()
        .collect()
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
    number: Option<Entity<NumberField>>,
    editor: Option<AnyView>,
}

/// What a running job is for.
#[derive(Clone, Copy, PartialEq)]
enum JobKind {
    /// Preview while a number is scrubbed.
    Drag,
    /// A preview, then the full resolution.
    Full,
}

struct Editor {
    info_view: Entity<info_view::InfoView>,
    preferences: Entity<PreferenceStore>,
    preferences_view: Entity<PreferencesView>,
    renderer: Rc<RefCell<Renderer>>,
    native: NativeView,
    _ns_view: Retained<NSView>,
    camera: Camera,
    drag: Option<(Point<Pixels>, MouseButton)>,
    spinning: bool,
    last_spin: Option<Instant>,
    sun_azimuth: Entity<NumberField>,
    sun_elevation: Entity<NumberField>,
    exaggeration: Entity<NumberField>,
    sky_occlusion: Entity<NumberField>,
    ripples: Entity<NumberField>,
    haze: Entity<NumberField>,
    fog: Entity<NumberField>,
    fog_height: Entity<NumberField>,
    /// The camera's focal length, in millimetres on a full-frame camera.
    lens: Entity<NumberField>,
    /// Exposure in stops: a correction to the metered exposure when
    /// `auto_exposure` is on.
    exposure: Entity<NumberField>,
    /// The viewport's shading popover is open.
    shading_open: bool,
    /// A camera move in progress (axis clicks, framing).
    snap: Option<nav_gizmo::Snap>,
    /// Orthographic only because an axis was clicked: orbiting ends it.
    auto_ortho: bool,
    /// A press on the navigation gizmo: a drag from it orbits with the
    /// cursor hidden and pinned.
    gizmo_grab: Option<nav_gizmo::GizmoGrab>,
    bounce: Entity<NumberField>,
    res: u32,
    use_gpu: bool,
    shadows: bool,
    /// Draw the water of Lakes, Rivers and Sea nodes upstream.
    water: bool,
    water_controls: WaterAppearanceControls,
    /// Smoothed frame interval, for the overlay.
    avg_interval: f32,
    bench: Option<Bench>,

    registry: Arc<NodeRegistry>,
    cache: Arc<EvalCache>,
    project: Project,
    /// Where the project is saved; `None` until a new one is.
    project_path: Option<PathBuf>,
    recent: recent::Recent,
    project_panel: Entity<project_panel::ProjectPanel>,
    /// Window title and edited mark last set.
    shown_title: Option<(String, bool)>,
    /// A dock panel is being dragged (the viewport stands aside).
    panel_drag: bool,
    dock: Entity<DockArea>,
    panels: editor_dock::PanelSet,
    layout_save: Option<Task<()>>,
    history: History,
    clock: Instant,
    graph_view: Entity<NodeGraph<Kind>>,
    /// The Map pane: polygons of the selected Polygons node.
    map: Entity<map_view::MapView>,
    /// Orders terrain pictures sent to the map (they finish out of order).
    backdrop_generation: u64,
    node_categories: Rc<BTreeMap<String, Vec<(String, String)>>>,
    /// Node whose settings are shown.
    selected: Option<String>,
    /// Node shown in the viewport.
    viewed: Option<String>,
    /// The output of the viewed node shown, when chosen in the preview bar;
    /// `None` shows its heightfield (or colour map, or mask).
    viewed_output: Option<String>,
    preview_pinned: bool,
    controls: Vec<Control>,
    /// Inspector groups the user has folded away (by heading).
    folded_groups: std::collections::HashSet<String>,

    loaded: Option<Loaded>,
    job: Option<(Job, JobKind)>,
    /// A numeric field changed while a drag preview was running: run another after it.
    drag_pending: bool,
    _poll: Option<Task<()>>,
    /// Progress last drawn, in percent, so polling redraws only on change.
    shown_percent: Option<u32>,
    /// The node marked busy in the graph and its progress in percent, as last drawn.
    shown_busy: Option<(String, u32)>,
    /// Whether the evaluation chip shows a running job (it waits a moment, so
    /// quick evaluations don't flicker).
    chip_running: bool,
    error: Option<String>,

    /// An export writing files in the background.
    export_run: Option<export::ExportRun>,
    /// How the last export went, shown in the Export panel.
    export_status: Option<export::ExportStatus>,
    _export_poll: Option<Task<()>>,
    /// Build settings (size, folder) changed since the last save; they are
    /// not part of undo.
    build_dirty: bool,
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
    fn new(store: PreferenceStore, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mtm = MainThreadMarker::new().expect("GPUI runs windows on the main thread");
        let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(800.0, 600.0));
        let ns_view = NSView::initWithFrame(NSView::alloc(mtm), rect);
        ns_view.setWantsLayer(true);
        let ptr = NonNull::new(Retained::as_ptr(&ns_view) as *mut _).expect("view pointer");

        // SAFETY: `_ns_view` keeps the view alive as long as the renderer.
        let renderer = unsafe { Renderer::new(ptr) }.expect("wgpu renderer");
        let defaults = store.values;
        let res = store.resolution();
        let use_gpu = store.device() == EvaluationDevice::Gpu;
        ui::apply_appearance(defaults.appearance.theme, window, cx);
        let preferences = cx.new(|_| store);
        let cache = Arc::new(EvalCache::new((defaults.cache.memory_gb as usize).saturating_mul(1 << 30)));
        let bench = Bench::from_env();
        let cache_error = if bench.is_none() {
            store::configure(&cache, defaults.cache).err().map(|error| format!("Could not configure cache: {error:#}"))
        } else { None };
        let preferences_view = cx.new(|cx| PreferencesView::new(preferences.clone(), cache.clone(), cache_error, cx));
        let mut previous_theme = defaults.appearance.theme;
        let mut previous_graph = defaults.graph;
        let mut previous_follow = defaults.viewport.follow_selection;
        let mut previous_masks = (defaults.viewport.mask_ramp, defaults.viewport.mask_lit);
        cx.observe_in(&preferences, window, move |this, preferences, window, cx| {
            let preferences = preferences.read(cx);
            let theme = preferences.values.appearance.theme;
            let res = preferences.resolution();
            let use_gpu = preferences.device() == EvaluationDevice::Gpu;
            let graph = preferences.values.graph;
            let follow = preferences.values.viewport.follow_selection;
            let masks = (preferences.values.viewport.mask_ramp, preferences.values.viewport.mask_lit);
            if theme != previous_theme {
                previous_theme = theme;
                ui::set_native_appearance(theme, cx);
                ui::sync_appearance(theme, window, cx);
            }
            if graph != previous_graph {
                previous_graph = graph;
                this.graph_view.update(cx, |view, cx| {
                    graph_view::configure(view, graph);
                    cx.notify();
                });
            }
            let preview_changed = follow != previous_follow && this.follow_selected(follow);
            previous_follow = follow;
            let masks_changed = masks != previous_masks;
            previous_masks = masks;
            if (this.res, this.use_gpu) != (res, use_gpu) || preview_changed || masks_changed {
                this.res = res;
                this.use_gpu = use_gpu;
                this.evaluate(JobKind::Full, cx);
            }
            cx.notify();
        })
        .detach();
        cx.observe_window_appearance(window, |this, window, cx| {
            ui::sync_appearance(this.preferences.read(cx).values.appearance.theme, window, cx);
        })
        .detach();
        // SAFETY: the view is live and in no other view hierarchy.
        let native = unsafe { NativeView::new(ptr, window, cx) }.expect("native views need macOS");
        native.set_background(rgb(0xb8cce4), cx);
        native.reserve_action::<OpenPreferences>();
        // Menu shortcuts work while the viewport has focus too.
        native.reserve_action::<NewProject>();
        native.reserve_action::<OpenProject>();
        native.reserve_action::<SaveProject>();
        native.reserve_action::<SaveProjectAs>();
        native.reserve_action::<Undo>();
        native.reserve_action::<Redo>();
        native.reserve_action::<Quit>();
        native.reserve_action::<ToggleLeftDock>();
        native.reserve_action::<ToggleRightDock>();
        native.reserve_action::<ToggleBottomDock>();
        native.reserve_action::<ExportAll>();
        native.reserve_action::<ShowExportPanel>();

        let number = |label, unit, range, default, cx: &mut Context<Self>| {
            let field = cx.new(|cx| NumberField::new(label, unit, range, default, default, cx));
            cx.subscribe(&field, |_, _, _: &NumberEdit, cx| cx.notify()).detach();
            field
        };

        let registry = Arc::new(terrain_nodes::registry());
        let editor_handle = cx.entity();
        let project_panel = cx.new(|cx| project_panel::ProjectPanel::new(&editor_handle, registry.clone(), cx));
        let info_view = cx.new(info_view::InfoView::new);
        let (dock, panels) = editor_dock::build(&editor_handle, &project_panel, &info_view, registry.clone(), window, cx);
        cx.subscribe(&dock, |this, _, event: &DockEvent, cx| {
            if matches!(event, DockEvent::LayoutChanged) {
                let (panels, dock) = (this.panels.clone(), this.dock.clone());
                cx.defer(move |cx| update_menus(&panels, &dock, cx));
                this.layout_save = Some(cx.spawn(async move |editor, cx| {
                    cx.background_executor().timer(Duration::from_millis(500)).await;
                    let _ = editor.update(cx, |editor, cx| editor_dock::save(&editor.dock, cx));
                }));
            }
        })
        .detach();
        cx.on_app_quit(|this, cx| {
            this.layout_save = None;
            editor_dock::save(&this.dock, cx);
            std::future::ready(())
        })
        .detach();
        let catalog = graph_view::catalog(&registry);
        let mut node_categories = BTreeMap::<_, Vec<_>>::new();
        for item in &catalog {
            node_categories.entry(item.category.clone()).or_default().push((item.label.clone(), item.id.clone()));
        }
        for nodes in node_categories.values_mut() {
            nodes.sort_by_cached_key(|(label, _)| label.to_lowercase());
        }
        let graph_view = cx.new(|cx| {
            let mut view = NodeGraph::new(GraphState::default(), cx)
                .with_catalog(catalog)
                .with_port_type_style(graph_view::port_style)
                .with_wire_drop_filter(graph_view::can_insert_on_wire)
                .with_catalog_matcher(graph_view::catalog_score);
            view.config.host_port_menu = true;
            view.config.alt_drag_duplicates = true;
            view.config.compact_node_types = graph_view::compact_types(&registry);
            graph_view::configure(&mut view, defaults.graph);
            view
        });
        cx.subscribe_in(&graph_view, window, |this, _, event, window, cx| {
            this.on_graph_event(event, window, cx);
        })
        .detach();
        cx.subscribe(&graph_view, |this, view, event: &RoutingChanged, cx| {
            let saved_style = this.preferences.update(cx, |store, cx| {
                let saved = store.change(|values| values.graph.wire_style = event.0.into());
                cx.notify();
                (!saved).then_some(store.values.graph.wire_style)
            });
            if let Some(style) = saved_style {
                view.update(cx, |view, cx| {
                    view.config.routing = style.routing();
                    cx.notify();
                });
            }
        })
        .detach();

        let map = cx.new(map_view::MapView::new);
        cx.subscribe_in(&map, window, |this: &mut Self, _, event: &map_view::MapEvent, window, cx| {
            this.on_map_event(event, window, cx)
        })
        .detach();

        let lens = number("Focal length", "mm", NumberRange::new(14.0, 400.0, 1.0), DEFAULT_LENS_MM, cx);
        // A new lens keeps the framing: the camera steps back or in.
        cx.subscribe(&lens, |this: &mut Self, _, edit: &NumberEdit, cx| {
            this.snap = None;
            this.camera.set_focal_length_mm(edit.value as f32);
            cx.notify();
        })
        .detach();
        let mut camera = renderer.viewport.default_camera();
        camera.set_focal_length_mm(DEFAULT_LENS_MM as f32);
        let water_controls = WaterAppearanceControls::new(window, cx);
        let mut editor = Self {
            preferences,
            preferences_view,
            spinning: bench.is_some(),
            bench,
            renderer: Rc::new(RefCell::new(renderer)),
            native,
            _ns_view: ns_view,
            camera,
            drag: None,
            last_spin: None,
            sun_azimuth: number("Sun azimuth", "°", NumberRange::new(0.0, 360.0, 1.0), 300.0, cx),
            sun_elevation: number("Sun elevation", "°", NumberRange::new(-8.0, 89.0, 0.5), 25.0, cx),
            exaggeration: number("Vertical scale", "×", NumberRange::new(0.5, 4.0, 0.1), 1.1, cx),
            sky_occlusion: number("Sky occlusion", "", NumberRange::new(0.0, 1.0, 0.05), 1.0, cx),
            ripples: number("Ripples", "×", NumberRange::new(0.0, 2.0, 0.05), 1.0, cx),
            haze: number("Haze", "×", NumberRange::new(0.0, 3.0, 0.05), DEFAULT_HAZE, cx),
            fog: number("Valley fog", "×", NumberRange::new(0.0, 3.0, 0.05), 0.5, cx),
            fog_height: number("Fog height", "", NumberRange::new(0.01, 0.6, 0.01), 0.12, cx),
            lens,
            exposure: number("Exposure", "EV", NumberRange::new(-4.0, 8.0, 0.1), 0.0, cx),
            shading_open: false,
            snap: None,
            auto_ortho: false,
            gizmo_grab: None,
            bounce: number("Bounce light", "×", NumberRange::new(0.0, 2.0, 0.05), 1.0, cx),
            res,
            use_gpu,
            shadows: defaults.viewport.startup_shadows,
            water: true,
            water_controls,
            avg_interval: 0.0,
            registry,
            cache,
            project: Project::default(),
            project_path: None,
            recent: recent::Recent::load(),
            info_view,
            project_panel,
            shown_title: None,
            dock,
            panels,
            layout_save: None,
            panel_drag: false,
            history: History::new(terrain_core::history::DEFAULT_LIMIT),
            clock: Instant::now(),
            graph_view,
            map,
            backdrop_generation: 0,
            node_categories: Rc::new(node_categories),
            selected: None,
            viewed: None,
            viewed_output: None,
            preview_pinned: false,
            controls: Vec::new(),
            folded_groups: Default::default(),
            loaded: None,
            job: None,
            drag_pending: false,
            _poll: None,
            shown_percent: None,
            shown_busy: None,
            chip_running: false,
            error: None,
            export_run: None,
            export_status: None,
            _export_poll: None,
            build_dirty: false,
        };
        // The last project worked on, else the first sample.
        let last = editor.recent.projects.first().map(|r| r.path.clone()).filter(|p| p.exists());
        let opened = last.is_some_and(|path| editor.open_path(path, true, cx));
        if !opened {
            editor.open_path(repo_root().join(SAMPLES[0].1), true, cx);
        }
        editor
    }

    fn browse_nodes(&self) -> impl IntoElement {
        let categories = self.node_categories.clone();
        let graph = self.graph_view.downgrade();
        ui::button("browse-nodes")
            .ghost()
            .icon(graph_view::BROWSE_NODES_ICON)
            .label("Browse Nodes")
            .dropdown_menu(move |mut menu, window, cx| {
                for (category, nodes) in categories.iter() {
                    let glyph = graph_view::category_icon(category);
                    let icon = Icon::new(glyph).text_color(rgb(graph_view::category_color(category)));
                    let graph = graph.clone();
                    let nodes = nodes.clone();
                    menu = menu.submenu_with_icon(Some(icon), category.clone(), window, cx, move |mut submenu, _, _| {
                        submenu = submenu.scrollable(true);
                        for (label, id) in &nodes {
                            let graph = graph.clone();
                            let id = id.clone();
                            submenu = submenu.item(PopupMenuItem::new(label.clone()).on_click(move |_, window, cx| {
                                let graph = graph.clone();
                                let id = id.clone();
                                // The popup restores its previous focus when dismissed.
                                window.defer(cx, move |window, cx| {
                                    let _ = graph.update(cx, |view, cx| view.add_catalog_item(&id, window, cx));
                                });
                            }));
                        }
                        submenu
                    });
                }
                menu
            })
    }

    fn engine(&self) -> Engine {
        Engine {
            registry: self.registry.clone(),
            cache: self.cache.clone(),
            gpu: self.use_gpu.then(|| self.renderer.borrow().gpu.clone()),
        }
    }

    fn lighting(&self, cx: &App) -> Lighting {
        let viewport = self.preferences.read(cx).values.viewport;
        Lighting {
            sun_azimuth_deg: self.sun_azimuth.read(cx).value() as f32,
            sun_elevation_deg: self.sun_elevation.read(cx).value() as f32,
            vertical_exaggeration: self.exaggeration.read(cx).value() as f32,
            shadows: self.shadows,
            water_reflections: viewport.reflections,
            fog: if viewport.valley_fog { self.fog.read(cx).value() as f32 } else { 0.0 },
            fog_height: self.fog_height.read(cx).value() as f32,
            light_shafts: viewport.light_shafts,
            bounce: self.bounce.read(cx).value() as f32,
            material: viewport.terrain_look.material(),
            cavity: if viewport.cavity_shading { 1.0 } else { 0.0 },
            water_appearance: self.project.water_appearance,
            sky_occlusion: if viewport.cavity_shading { self.sky_occlusion.read(cx).value() as f32 } else { 0.0 },
            ripples: self.ripples.read(cx).value() as f32,
            haze: self.haze.read(cx).value() as f32,
            exposure_ev: self.exposure.read(cx).value() as f32,
            auto_exposure: viewport.auto_exposure,
            bloom: if viewport.bloom { viewport::DEFAULT_BLOOM } else { 0.0 },
            sun_disc: viewport.sun_disc,
            tonemap: if viewport.filmic { viewport::Tonemap::Filmic } else { viewport::Tonemap::Aces },
            ..Lighting::default()
        }
    }

    // ---- project --------------------------------------------------------

    /// Open the project at `path` (false if it can't be read). `first`
    /// evaluates a small preview right away, so the viewport has a terrain
    /// before the first frame.
    fn open_path(&mut self, path: PathBuf, first: bool, cx: &mut Context<Self>) -> bool {
        let path = std::fs::canonicalize(&path).unwrap_or(path);
        let project = match terrain_core::Project::load(&path, &self.registry) {
            Ok((p, _)) => p,
            Err(e) => {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.error = Some(format!("Couldn't open {name}: {e}"));
                if !path.exists() {
                    self.recent.remove(&path);
                }
                cx.notify();
                return false;
            }
        };
        self.recent.add(&path);
        self.show_project(project, Some(path), first, cx);
        true
    }

    /// Make `project` the open project.
    fn show_project(&mut self, project: Project, path: Option<PathBuf>, first: bool, cx: &mut Context<Self>) {
        self.job = None;
        self.project = project;
        self.project_path = path;
        layout_if_overlapping(&mut self.project, &self.registry);
        self.history.reset();
        self.error = None;
        let viewed = self.project.ui.get("viewed_node").and_then(|v| v.as_str()).map(String::from);
        let viewed = viewed.filter(|id| shown(&self.registry, &self.project, id, None).is_some());
        self.preview_pinned = viewed.is_some() && self.saved_pin();
        let viewed = viewed.or_else(|| {
            let ids: Vec<_> = self.project.graph.nodes().map(|n| n.id.clone()).collect();
            ids.into_iter().rev().find(|id| shown(&self.registry, &self.project, id, None).is_some())
        });
        self.viewed = viewed.clone();
        self.viewed_output = None;
        self.selected = viewed.clone();

        let registry = self.project.registry(&self.registry);
        let mut state =
            GraphState::from_snapshot(graph_view::snapshot(&self.project.graph, &registry)).unwrap_or_default();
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

        let from_preview = self.show_saved_preview();
        if first && !from_preview && let Some(target) = self.target(false, cx) {
            let engine = self.engine();
            let shown = job::evaluate(&target, DRAG_RES, &engine.registry, engine.gpu.as_ref(), None, None, None, None)
                .and_then(|e| upload(&mut self.renderer.borrow_mut(), &target.node, &e));
            match shown {
                Ok(l) => {
                    self.loaded = l;
                    self.refresh_backdrop(cx);
                }
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
        let lens = self.camera.focal_length_mm();
        self.camera = self.renderer.borrow().viewport.default_camera();
        self.camera.set_focal_length_mm(lens);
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

    /// Show the preview saved with the project, if it is of the viewed
    /// node, until the evaluation replaces it. False if there is none.
    fn show_saved_preview(&mut self) -> bool {
        let Some(preview) = self.project.preview.as_ref().filter(|p| Some(&p.node) == self.viewed.as_ref()) else {
            return false;
        };
        let heights = match preview.heights() {
            Ok(h) => h,
            Err(e) => {
                eprintln!("{e}");
                return false;
            }
        };
        let info = viewport::TerrainInfo {
            res: preview.res,
            size_m: self.project.world.size_m[0] as f32,
            height_range_m: self.project.world.height_range_m,
        };
        let mut r = self.renderer.borrow_mut();
        r.viewport.set_water(None);
        r.viewport.set_snow(None);
        r.viewport.set_heightfield(&heights, info);
        r.viewport.set_albedo(None);
        r.viewport.set_albedo_flat(false);
        self.loaded = None;
        if std::env::var_os("OT_DEBUG").is_some() {
            eprintln!("showing the saved preview of {} ({}²)", preview.node, preview.res);
        }
        true
    }

    /// A preview of the terrain shown now, to save with the project; the
    /// one already saved if nothing (or another node) is shown.
    fn current_preview(&self) -> Option<terrain_core::ProjectPreview> {
        let loaded = self.loaded.as_ref().filter(|l| Some(&l.node) == self.viewed.as_ref());
        let Some(loaded) = loaded else {
            return self.project.preview.clone().filter(|p| Some(&p.node) == self.viewed.as_ref());
        };
        let made = match &loaded.heights {
            // Read the buffer directly: the grid's own read-back would keep
            // a CPU copy in memory as long as the result is cached.
            terrain_core::Value::Gpu(_, grid) => grid.buffer.download().map_err(anyhow::Error::from).and_then(|h| {
                Ok(terrain_core::ProjectPreview::from_heights(&loaded.node, &h, grid.spec.width, grid.spec.height)?)
            }),
            value => terrain_core::ProjectPreview::new(&loaded.node, value.grid()).map_err(anyhow::Error::from),
        };
        made.inspect_err(|e| eprintln!("no preview saved: {e:#}")).ok()
    }

    /// The project's name (see [`project_name`]), or "Untitled".
    fn project_label(&self) -> String {
        self.project_path.as_deref().map_or_else(|| "Untitled".into(), project_name)
    }

    /// Unsaved changes: edits, or a changed preview pin.
    fn is_modified(&self) -> bool {
        self.history.is_modified()
            || self.build_dirty
            || self.preview_pinned != self.saved_pin()
            || (self.preview_pinned
                && self.viewed.as_deref() != self.project.ui.get("viewed_node").and_then(|value| value.as_str()))
    }

    /// Start a new project: one mountain, not saved yet.
    fn new_project(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.confirm_discard(window, cx, Box::new(|this, _, cx| {
            let mut project = Project::default();
            if let Ok(id) = project.graph.add_node(&this.registry, "terrain.mountain", [0.0, 0.0]) {
                project.ui["viewed_node"] = serde_json::json!(id);
            }
            this.error = None;
            this.show_project(project, None, false, cx);
        }));
    }

    /// Choose a project file to open.
    fn open_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.confirm_discard(window, cx, Box::new(|_, window, cx| {
            let chosen = cx.prompt_for_paths(PathPromptOptions {
                files: true,
                directories: false,
                multiple: false,
                prompt: Some("Open".into()),
            });
            cx.spawn_in(window, async move |this, cx| {
                let Ok(Ok(Some(paths))) = chosen.await else { return };
                let Some(path) = paths.into_iter().next() else { return };
                let _ = this.update(cx, |this, cx| this.open_path(path, false, cx));
            })
            .detach();
        }));
    }

    /// Open `path` from the Project panel, after asking about unsaved changes.
    fn request_open(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if self.project_path.as_ref() == Some(&path) {
            return;
        }
        self.confirm_discard(window, cx, Box::new(move |this, _, cx| {
            this.open_path(path, false, cx);
        }));
    }

    /// Start an unsaved project from a bundled recipe.
    fn request_recipe(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.confirm_discard(window, cx, Box::new(move |this, _, cx| {
            match Project::load(&path, &this.registry) {
                Ok((project, _)) => this.show_project(project, None, false, cx),
                Err(error) => {
                    this.error = Some(format!("Couldn't open recipe: {error}"));
                    cx.notify();
                }
            }
        }));
    }

    /// Run `then` once unsaved changes are saved or dropped; ask first if
    /// there are any. Cancelling, or a failed save, skips `then`.
    fn confirm_discard(&mut self, window: &mut Window, cx: &mut Context<Self>, then: AfterSave) {
        if !self.is_modified() {
            then(self, window, cx);
            return;
        }
        let answer = window.prompt(
            PromptLevel::Warning,
            &format!("Save changes to {}?", self.project_label()),
            Some("Your changes are lost if you don't save them."),
            &["Save", "Don't save", "Cancel"],
            cx,
        );
        cx.spawn_in(window, async move |this, cx| {
            let Ok(choice) = answer.await else { return };
            let _ = this.update_in(cx, |this, window, cx| match choice {
                0 => this.save_then(window, cx, Some(then)),
                1 => then(this, window, cx),
                _ => {}
            });
        })
        .detach();
    }

    fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.save_then(window, cx, None);
    }

    /// Save where the project came from (asking where for a new one), then
    /// run `then` if it was saved.
    fn save_then(&mut self, window: &mut Window, cx: &mut Context<Self>, then: Option<AfterSave>) {
        match self.project_path.clone() {
            Some(path) => {
                if self.save_to(path, cx)
                    && let Some(then) = then
                {
                    then(self, window, cx);
                }
            }
            None => self.save_as_then(window, cx, then),
        }
    }

    fn save_as(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.save_as_then(window, cx, None);
    }

    fn save_as_then(&mut self, window: &mut Window, cx: &mut Context<Self>, then: Option<AfterSave>) {
        let folder = self
            .project_path
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .or_else(|| std::env::home_dir().map(|home| home.join("Documents")))
            .unwrap_or_else(|| PathBuf::from("."));
        let name = format!("{}.{}", self.project_label(), terrain_core::project::JSON_EXTENSION);
        let chosen = cx.prompt_for_new_path(&folder, Some(&name));
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(mut path))) = chosen.await else { return };
            if path.extension().is_none() {
                path.set_extension(terrain_core::project::JSON_EXTENSION);
            }
            let _ = this.update_in(cx, |this, window, cx| {
                if this.save_to(path, cx)
                    && let Some(then) = then
                {
                    then(this, window, cx);
                }
            });
        })
        .detach();
    }

    /// Write the project to `path`; it becomes the project's file.
    fn save_to(&mut self, path: PathBuf, cx: &mut Context<Self>) -> bool {
        let mut project = self.project.clone();
        project.preview = self.current_preview();
        if !project.ui.is_object() {
            project.ui = serde_json::json!({});
        }
        project.ui["viewed_node"] = serde_json::json!(self.viewed);
        if self.preview_pinned {
            project.ui["preview_pinned"] = true.into();
        } else if let Some(ui) = project.ui.as_object_mut() {
            ui.remove("preview_pinned");
        }
        let saved = match project.save(&path) {
            Ok(()) => {
                let path = std::fs::canonicalize(&path).unwrap_or(path);
                self.project.ui = project.ui;
                self.project.preview = project.preview;
                self.history.mark_saved();
                self.build_dirty = false;
                self.error = None;
                self.recent.add(&path);
                self.project_panel.update(cx, |panel, _| panel.forget(&path));
                self.project_path = Some(path);
                true
            }
            Err(e) => {
                self.error = Some(format!("Couldn't save: {e}"));
                false
            }
        };
        cx.notify();
        saved
    }

    fn saved_pin(&self) -> bool {
        self.project.ui.get("preview_pinned").and_then(|value| value.as_bool()).unwrap_or(false)
    }

    /// Record an edit made since `before` for undo.
    fn record(&mut self, label: &str, merge: Option<&str>, before: EditState) {
        let now = self.clock.elapsed().as_secs_f64();
        self.history.record(label, merge, now, before);
    }

    /// Show the engine graph's current state in the graph pane.
    fn sync_graph(&mut self, cx: &mut Context<Self>) {
        let registry = self.project.registry(&self.registry);
        let snap = graph_view::snapshot(&self.project.graph, &registry);
        self.panels.catalog.update(cx, |catalog, cx| catalog.sync_custom_nodes(&registry, cx));
        self.graph_view.update(cx, |v, cx| {
            if let Err(e) = v.reconcile(snap, cx) {
                eprintln!("graph view rejected an update: {e}");
            }
        });
        self.sync_badges(cx);
    }

    fn undo(&mut self, redo: bool, cx: &mut Context<Self>) {
        let current = EditState::of(&self.project);
        let step = if redo { self.history.redo(current) } else { self.history.undo(current) };
        let Some((state, _label)) = step else { return };
        let appearance_only = state.water_appearance != self.project.water_appearance
            && state == EditState { water_appearance: state.water_appearance, ..EditState::of(&self.project) };
        state.apply_to(&mut self.project);
        if appearance_only {
            cx.notify();
            return;
        }
        self.clear_removed_nodes(cx);
        self.sync_graph(cx);
        self.rebuild_controls(cx);
        self.evaluate(JobKind::Full, cx);
    }

    // ---- graph pane ------------------------------------------------------

    fn on_graph_event(
        &mut self,
        event: &GraphEvent<String, String, String, Kind>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
            GraphEvent::NodesCopied { ids } => {
                if let Some(fragment) = GraphFragment::capture(&self.project, ids) {
                    match fragment.to_text() {
                        Ok(text) => cx.write_to_clipboard(ClipboardItem::new_string(text)),
                        Err(error) => {
                            self.error = Some(format!("Couldn't copy nodes: {error}"));
                            cx.notify();
                        }
                    }
                }
            }
            GraphEvent::NodesPasted { offset } => {
                self.paste_graph_nodes(window, [offset.x, offset.y], cx);
            }
            GraphEvent::DuplicateNodesRequested { ids, offset } => {
                if let Some(fragment) = GraphFragment::capture(&self.project, ids) {
                    self.insert_graph_fragment(fragment, [offset.x, offset.y], "Duplicate nodes", cx);
                }
            }
            GraphEvent::NodesMoved { nodes } => {
                let before = EditState::of(&self.project);
                for (id, p) in nodes {
                    let _ = self.project.graph.set_position(id, [p.x, p.y]);
                }
                self.record("Move nodes", Some("move"), before);
                cx.notify();
            }
            GraphEvent::NodeDroppedOnConnection { node, position, connection } => {
                let before = EditState::of(&self.project);
                let position = [position.x, position.y];
                if let Some(graph) =
                    graph_view::insert_on_wire(&self.project.graph, &self.registry, node, connection, position)
                {
                    self.project.graph = graph;
                    self.record("Insert node on wire", None, before);
                    self.error = None;
                    self.sync_graph(cx);
                    self.follow_selected(self.preferences.read(cx).values.viewport.follow_selection);
                    self.evaluate(JobKind::Full, cx);
                } else if self.project.graph.set_position(node, position).is_ok() {
                    self.record("Move node", Some("move"), before);
                    self.sync_graph(cx);
                }
                cx.notify();
            }
            GraphEvent::NodeShaken { node } => {
                let before = EditState::of(&self.project);
                if self.project.graph.lift_out(&self.registry, node).unwrap_or(false) {
                    self.record("Lift node out", None, before);
                    self.error = None;
                    self.sync_graph(cx);
                    self.evaluate(JobKind::Full, cx);
                }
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
                        self.follow_selected(self.preferences.read(cx).values.viewport.follow_selection);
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
                self.clear_removed_nodes(cx);
                self.sync_graph(cx);
                self.rebuild_controls(cx);
                self.evaluate(JobKind::Full, cx);
            }
            GraphEvent::CreateNode { item_id, position, connect_from, connect_to, connect_direction, .. } => {
                let before = EditState::of(&self.project);
                let mut graph = self.project.graph.clone();
                let id = match graph.add_node(&self.registry, item_id, [position.x, position.y]) {
                    Ok(id) => id,
                    Err(e) => {
                        self.error = Some(format!("can't add {item_id}: {e}"));
                        cx.notify();
                        return;
                    }
                };
                if item_id == "colour.satmap"
                    && let Some(map) = satmap_browser::random_map(None)
                    && let Err(e) = graph.set_param(&self.registry, &id, "map", ParamValue::Text(map.key.clone()))
                {
                    self.error = Some(format!("can't set SatMap palette: {e}"));
                    cx.notify();
                    return;
                }
                let connected = if let (Some(existing), Some(key), Some(direction)) =
                    (connect_from, connect_to, connect_direction)
                    && let Some((other, _, other_key)) = graph_view::parse_port(existing)
                {
                    let result = if *direction == PortDirection::Output {
                        graph.connect(&self.registry, &other, &other_key, &id, key)
                    } else {
                        graph.connect(&self.registry, &id, key, &other, &other_key)
                    };
                    if let Err(e) = result {
                        self.error = Some(format!("can't connect: {e}"));
                        cx.notify();
                        return;
                    }
                    true
                } else {
                    false
                };
                self.project.graph = graph;
                self.error = None;
                self.record("Add node", None, before);
                self.sync_graph(cx);
                self.graph_view.update(cx, |v, cx| {
                    v.graph.selected_nodes = [id.clone()].into_iter().collect();
                    cx.notify();
                });
                if !self.select(Some(id), cx) && connected {
                    self.evaluate(JobKind::Full, cx);
                }
            }
            GraphEvent::Undo => self.undo(false, cx),
            GraphEvent::Redo => self.undo(true, cx),
            _ => {}
        }
    }

    fn paste_graph_nodes(&mut self, window: &Window, nudge: [f32; 2], cx: &mut Context<Self>) {
        let Some(text) = cx.read_from_clipboard().and_then(|item| item.text()) else { return };
        let fragment = match GraphFragment::from_text(&text) {
            Ok(fragment) => fragment,
            Err(error) => {
                self.error = Some(format!("Couldn't paste nodes: {error}"));
                cx.notify();
                return;
            }
        };
        let pointer = self.graph_view.read(cx).paste_position(window.mouse_position());
        let anchor = fragment.anchor();
        let mut offset = [pointer.x - anchor[0], pointer.y - anchor[1]];
        // Repeated pastes at the same pointer position form a staggered stack.
        let positions: Vec<_> = self.project.graph.nodes().map(|node| node.pos).collect();
        for _ in 0..positions.len() {
            if !positions.contains(&[anchor[0] + offset[0], anchor[1] + offset[1]]) {
                break;
            }
            offset[0] += nudge[0];
            offset[1] += nudge[1];
        }
        self.insert_graph_fragment(fragment, offset, "Paste nodes", cx);
    }

    fn insert_graph_fragment(
        &mut self,
        fragment: GraphFragment,
        offset: [f32; 2],
        label: &str,
        cx: &mut Context<Self>,
    ) {
        let before = EditState::of(&self.project);
        match fragment.insert(&mut self.project, &self.registry, offset) {
            Ok(ids) => {
                self.record(label, None, before);
                self.error = None;
                self.sync_graph(cx);
                let selected = (ids.len() == 1).then(|| ids[0].clone());
                self.graph_view.update(cx, |view, cx| {
                    view.graph.selected_nodes = ids.into_iter().collect();
                    view.graph.selected_connections.clear();
                    cx.notify();
                });
                self.select(selected, cx);
            }
            Err(error) => self.error = Some(format!("{label}: {error}")),
        }
        cx.notify();
    }

    /// A port's right-click menu: what it is, the junction commands, and its
    /// links to disconnect.
    fn port_menu(&self, port: &str, mut menu: PopupMenu, editor: WeakEntity<Self>) -> PopupMenu {
        let Some((node, direction, key)) = graph_view::parse_port(port) else { return menu };
        let graph = &self.project.graph;
        let title = |id: &str| {
            graph.node(id).and_then(|n| self.registry.schema(&n.type_id)).map_or_else(|| id.to_string(), |s| s.label.clone())
        };
        let port_label = |id: &str, direction, key: &str| {
            let ports = match direction {
                PortDirection::Input => graph.input_ports(&self.registry, id).unwrap_or_default(),
                PortDirection::Output => graph
                    .node(id)
                    .and_then(|n| self.registry.schema(&n.type_id))
                    .map(|s| s.outputs.clone())
                    .unwrap_or_default(),
            };
            ports.into_iter().find(|p| p.key == key).map_or_else(|| key.to_string(), |p| p.label)
        };
        menu = menu.label(format!("{} · {}", title(&node), port_label(&node, direction, &key)));
        if direction == PortDirection::Output {
            menu = self.export_items(&node, Some(&key), menu, editor.clone());
            menu = menu.separator();
        }

        let commands = graph_view::junction_commands(graph, &self.registry, port);
        for (label, command) in &commands {
            let (editor, port, command) = (editor.clone(), port.to_string(), *command);
            menu = menu.item(PopupMenuItem::new(*label).on_click(move |_, _, cx| {
                let _ = editor.update(cx, |this, cx| this.junction_command(&port, command, cx));
            }));
        }

        // Links as (target node, target port, row label).
        let links: Vec<(String, String, String)> = match direction {
            PortDirection::Input => graph
                .link_into(&node, &key)
                .map(|l| {
                    let from = format!("Disconnect from {} · {}", title(&l.from.0), port_label(&l.from.0, PortDirection::Output, &l.from.1));
                    (node.clone(), key.clone(), from)
                })
                .into_iter()
                .collect(),
            PortDirection::Output => graph
                .links()
                .iter()
                .filter(|l| l.from.0 == node && l.from.1 == key)
                .map(|l| {
                    let to = format!("Disconnect {} · {}", title(&l.to.0), port_label(&l.to.0, PortDirection::Input, &l.to.1));
                    (l.to.0.clone(), l.to.1.clone(), to)
                })
                .collect(),
        };
        if !links.is_empty() && !commands.is_empty() {
            menu = menu.separator();
        }
        if links.len() > 1 {
            let (editor, all) = (editor.clone(), links.iter().map(|(n, k, _)| (n.clone(), k.clone())).collect::<Vec<_>>());
            menu = menu.item(PopupMenuItem::new("Disconnect all").on_click(move |_, _, cx| {
                let _ = editor.update(cx, |this, cx| this.disconnect_inputs(&all, cx));
            }));
        }
        for (to, to_port, label) in links {
            let editor = editor.clone();
            menu = menu.item(PopupMenuItem::new(label).on_click(move |_, _, cx| {
                let _ = editor.update(cx, |this, cx| this.disconnect_inputs(&[(to.clone(), to_port.clone())], cx));
            }));
        }
        menu
    }

    /// A node's right-click menu: its terrain and export commands.
    fn node_menu(&self, node: &str, menu: PopupMenu, editor: WeakEntity<Self>) -> PopupMenu {
        let menu = menu.label(self.node_label(node));
        self.export_items(node, None, menu, editor)
    }

    /// Terrain and export commands for `node` (one output, or all of them).
    fn export_items(&self, node: &str, port: Option<&str>, mut menu: PopupMenu, editor: WeakEntity<Self>) -> PopupMenu {
        let outputs: Vec<(String, String, PortType)> = self
            .outputs_of(node)
            .into_iter()
            .filter(|(key, ..)| port.is_none_or(|p| p == key))
            .collect();
        if outputs.is_empty() {
            return menu;
        }
        let heightfield = outputs.iter().any(|(_, _, ty)| *ty == PortType::Heightfield);
        if heightfield {
            let is_terrain = self.terrain_node().as_deref() == Some(node);
            let marked = self.project.terrain.as_deref() == Some(node);
            let (editor, id) = (editor.clone(), node.to_string());
            let label = if is_terrain && !marked { "Use as terrain (picked automatically now)" } else { "Use as terrain" };
            menu = menu.item(PopupMenuItem::new(label).checked(marked).on_click(move |_, _, cx| {
                let _ = editor.update(cx, |e, cx| e.set_terrain(if marked { None } else { Some(&id) }, cx));
            }));
        }
        let several = outputs.len() > 1;
        for (key, label, _) in &outputs {
            let suffix = if several { format!(" · {label}") } else { String::new() };
            let (add_editor, id, key2) = (editor.clone(), node.to_string(), key.clone());
            menu = menu.item(PopupMenuItem::new(format!("Add to exports{suffix}")).on_click(move |_, window, cx| {
                let _ = add_editor.update(cx, |e, cx| {
                    e.add_export(&id, &key2, cx);
                    e.show_export_panel(window, cx);
                });
            }));
            let (once_editor, id, key2) = (editor.clone(), node.to_string(), key.clone());
            menu = menu.item(PopupMenuItem::new(format!("Export this output{suffix}…")).on_click(move |_, window, cx| {
                let _ = once_editor.update(cx, |e, cx| e.export_once(&id, &key2, window, cx));
            }));
        }
        menu
    }

    /// Remove the links into these inputs, as one undo step.
    fn disconnect_inputs(&mut self, inputs: &[(String, String)], cx: &mut Context<Self>) {
        let before = EditState::of(&self.project);
        for (node, key) in inputs {
            self.project.graph.disconnect(node, key);
        }
        self.record("Disconnect", None, before);
        self.sync_graph(cx);
        self.evaluate(JobKind::Full, cx);
        cx.notify();
    }

    /// "Gather into junction" on an output, "Insert junction" on an input.
    fn junction_command(&mut self, port: &str, command: &str, cx: &mut Context<Self>) {
        let Some((node, _, key)) = graph_view::parse_port(port) else { return };
        let graph = &self.project.graph;
        let pos = |id: &str| graph.node(id).map(|n| n.pos);
        let result = match command {
            graph_view::GATHER_INTO_JUNCTION => {
                let Some([x, y]) = pos(&node) else { return };
                let at = [x + graph_view::NODE_WIDTH + 48.0, y];
                let mut draft = graph.clone();
                draft.gather_into_junction(&self.registry, &node, &key, at).map(|id| {
                    graph_view::move_to_clear_spot(&mut draft, &self.registry, &id);
                    (draft, id)
                })
            }
            graph_view::INSERT_JUNCTION => {
                let Some(source) = graph.link_into(&node, &key).map(|l| l.from.0.clone()) else { return };
                let (Some([sx, sy]), Some([tx, ty])) = (pos(&source), pos(&node)) else { return };
                let at = [(sx + graph_view::NODE_WIDTH + tx) * 0.5 - graph_view::PILL.width * 0.5, (sy + ty) * 0.5];
                let mut draft = graph.clone();
                draft.insert_junction(&self.registry, &node, &key, at).map(|id| {
                    graph_view::move_to_clear_spot(&mut draft, &self.registry, &id);
                    (draft, id)
                })
            }
            _ => return,
        };
        match result {
            Ok((graph, id)) => {
                let before = EditState::of(&self.project);
                self.project.graph = graph;
                self.record("Add junction", None, before);
                self.error = None;
                self.sync_graph(cx);
                self.graph_view.update(cx, |v, cx| {
                    v.graph.selected_nodes = [id].into_iter().collect();
                    cx.notify();
                });
                self.evaluate(JobKind::Full, cx);
            }
            Err(e) => self.error = Some(format!("can't add a junction: {e}")),
        }
        cx.notify();
    }

    /// Show the node in the inspector and update the viewport when it follows selection.
    fn select(&mut self, id: Option<String>, cx: &mut Context<Self>) -> bool {
        if id == self.selected {
            return false;
        }
        self.selected = id;
        self.rebuild_controls(cx);
        let changed = self.follow_selected(self.preferences.read(cx).values.viewport.follow_selection);
        if changed {
            self.evaluate(JobKind::Full, cx);
        }
        cx.notify();
        changed
    }

    /// The key of the viewed node's output being shown.
    fn current_output(&self) -> Option<String> {
        let viewed = self.viewed.as_ref()?;
        let (height, drape) = shown(&self.registry, &self.project, viewed, self.viewed_output.as_deref())?;
        Some(drape.map_or(height.1, |port| port.1))
    }

    fn viewable_selection(&self) -> Option<&String> {
        self.selected.as_ref().filter(|id| shown(&self.registry, &self.project, id, None).is_some())
    }

    fn view_selected(&mut self) -> bool {
        let Some(id) = self.viewable_selection().filter(|id| Some(*id) != self.viewed.as_ref()) else {
            return false;
        };
        self.viewed = Some(id.clone());
        self.viewed_output = None;
        true
    }

    fn follow_selected(&mut self, follow: bool) -> bool {
        follow && !self.preview_pinned && self.view_selected()
    }

    fn clear_removed_nodes(&mut self, cx: &mut Context<Self>) {
        if self.selected.as_ref().is_some_and(|id| self.project.graph.node(id).is_none()) {
            self.selected = None;
        }
        if self.viewed.as_ref().is_some_and(|id| self.project.graph.node(id).is_none()) {
            self.viewed = None;
            self.viewed_output = None;
            self.loaded = None;
            self.preview_pinned = false;
            self.follow_selected(self.preferences.read(cx).values.viewport.follow_selection);
        }
        cx.notify();
    }

    // ---- map pane ------------------------------------------------------

    /// Hand the map the selected node's polygons (or none).
    fn sync_map(&mut self, cx: &mut Context<Self>) {
        let target = self.selected.as_ref().and_then(|id| self.project.graph.node(id)).and_then(|node| {
            let schema = self.registry.schema(&node.type_id)?;
            let def = schema.params.iter().find(|d| matches!(d.kind, ParamKind::Polygons))?;
            let value = node.params.get(&def.key).cloned().unwrap_or_else(|| def.default.clone());
            Some((node.id.clone(), def.key.clone(), value))
        });
        let world = self.project.world.size_m;
        self.map.update(cx, |map, cx| map.sync(target, world, cx));
    }

    fn on_map_event(&mut self, event: &map_view::MapEvent, window: &mut Window, cx: &mut Context<Self>) {
        use map_view::MapEvent;
        match event {
            MapEvent::GestureStarted(label) => self.history.begin_group(label),
            MapEvent::Changed { key, value, released } => {
                let kind = if *released { JobKind::Full } else { JobKind::Drag };
                self.set_param(key, value.clone(), kind, cx);
            }
            MapEvent::GestureEnded => self.history.end_group(),
            MapEvent::Show => {
                let dock = self.dock.clone();
                let panels = self.panels.clone();
                window.defer(cx, move |window, cx| {
                    if !panels.contains(dock.read(cx), "Map") {
                        panels.toggle(&dock, "Map", window, cx);
                    }
                    editor_dock::show_map(&dock, window, cx);
                });
            }
        }
    }

    /// Draw the shown terrain under the map's shapes (off the main thread).
    fn refresh_backdrop(&mut self, cx: &mut Context<Self>) {
        let Some(loaded) = &self.loaded else { return };
        self.backdrop_generation += 1;
        let generation = self.backdrop_generation;
        let (value, world) = (loaded.heights.clone(), self.project.world.clone());
        let map = self.map.downgrade();
        let picture = cx.background_executor().spawn(async move { map_view::backdrop(&value, &world) });
        cx.spawn(async move |_, cx| {
            if let Some(image) = picture.await {
                let _ = map.update(cx, |map, cx| map.set_backdrop(generation, image, cx));
            }
        })
        .detach();
    }

    // ---- settings panel --------------------------------------------------

    fn rebuild_controls(&mut self, cx: &mut Context<Self>) {
        self.history.end_group();
        self.controls.clear();
        self.sync_map(cx);
        let Some(node) = self.selected.as_ref().and_then(|id| self.project.graph.node(id)) else { return };
        let Some(schema) = self.registry.schema(&node.type_id) else { return };
        let params = node.params.clone();
        let is_satmap = node.type_id == "colour.satmap";
        for def in schema.params.clone() {
            if is_satmap
                && matches!(def.key.as_str(), terrain_nodes::satmap::PALETTE_START | terrain_nodes::satmap::PALETTE_END)
            {
                continue;
            }
            let value = params.get(&def.key).cloned().unwrap_or_else(|| def.default.clone());
            let number = settings::number_range(&def, self.project.world.size_m).map(|range| {
                let state = cx.new(|cx| {
                    let default = def.default.as_f64().unwrap_or(range.min);
                    NumberField::new(
                        def.label.clone(),
                        def.unit.clone(),
                        range,
                        value.as_f64().unwrap_or(default),
                        default,
                        cx,
                    )
                });
                let def = def.clone();
                cx.subscribe(&state, move |this: &mut Self, _, event: &NumberEdit, cx| {
                    if event.starts_scrub {
                        this.history.begin_group("Scrub setting");
                    }
                    let kind = if event.released { JobKind::Full } else { JobKind::Drag };
                    this.set_param(&def.key, settings::number_value(&def, event.value), kind, cx);
                    if event.released {
                        this.history.end_group();
                    }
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
            self.controls.push(Control { def, number, editor });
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

    /// Pick a file for the selected node's file setting `key`.
    fn choose_file(&mut self, key: &str, filters: Vec<String>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(node) = self.selected.clone() else { return };
        let chosen = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose".into()),
        });
        let key = key.to_string();
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(paths))) = chosen.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            let _ = this.update(cx, |this, cx| {
                if this.selected.as_ref() != Some(&node) {
                    return;
                }
                if !file_param::accepts(&filters, &path) {
                    this.error = Some(format!(
                        "{} isn't a file this setting reads: choose {}.",
                        path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into()),
                        file_param::extensions(&filters),
                    ));
                    cx.notify();
                    return;
                }
                let stored = file_param::stored(&path, this.project_path.as_deref());
                this.error = None;
                this.set_param(&key, ParamValue::Text(stored), JobKind::Full, cx);
            });
        })
        .detach();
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

    fn target(&self, colour_only: bool, cx: &App) -> Option<Target> {
        let node = self.viewed.clone()?;
        let (height, colour) = shown(&self.registry, &self.project, &node, self.viewed_output.as_deref())?;
        let viewport = self.preferences.read(cx).values.viewport;
        Some(Target {
            mask_ramp: viewport.mask_ramp,
            mask_flat: !viewport.mask_lit,
            graph: self.project.graph.clone(),
            world: self.project.world.clone(),
            node,
            height,
            colour_only: colour_only && colour.is_some(),
            colour,
            water: self.water,
            base_dir: self.project_path.as_deref().and_then(Path::parent).map(Path::to_path_buf),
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
            // Only a drape built on another node's terrain: a node's own
            // mask (erosion's Flow) changes with its heightfield.
            && shown(&self.registry, &self.project, viewed, self.viewed_output.as_deref())
                .is_some_and(|(height, c)| c.is_some() && height.0 != *viewed)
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
        let Some(target) = self.target(colour_edit && kind == JobKind::Drag, cx) else {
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

    /// What the engine is doing, bottom left of the graph: the node being
    /// computed and overall progress while it runs, then the last result's
    /// size and time, or the error.
    fn render_eval_chip(&self, p: ui::Palette) -> Option<impl IntoElement> {
        let title = |id: &str| {
            self.project
                .graph
                .node(id)
                .and_then(|n| self.registry.schema(&n.type_id))
                .map_or_else(|| id.to_string(), |s| s.label.clone())
        };
        let chip = div()
            .absolute()
            .left_3()
            .bottom_3()
            .h(px(24.0))
            .max_w(px(360.0))
            .px_2p5()
            .flex()
            .items_center()
            .gap_2()
            .rounded_full()
            .border_1()
            .border_color(rgb(p.border))
            .text_size(px(11.0))
            .whitespace_nowrap()
            .overflow_hidden();
        let dot = |colour: u32| div().flex_shrink_0().size(px(6.0)).rounded_full().bg(rgb(colour));
        let label = |text: String| div().min_w_0().overflow_hidden().text_ellipsis().child(text);
        if let Some((job, kind)) = self.job.as_ref().filter(|_| self.chip_running) {
            let progress = job.progress().clamp(0.0, 1.0);
            let doing = match &self.shown_busy {
                Some((node, _)) => title(node),
                None if progress >= 0.999 => "Finishing".into(),
                None => "Evaluating".into(),
            };
            let what = if *kind == JobKind::Drag { "Preview" } else { "Evaluating" };
            let text = if self.shown_busy.is_some() { format!("{what} · {doing}") } else { doing };
            // The same hard-edged fill as the number fields.
            let fill = linear_gradient(
                90.0,
                linear_color_stop(rgb(p.scrub_fill), progress),
                linear_color_stop(rgb(p.scrub_track), progress),
            );
            let pulse = dot(p.text).with_animation(
                "eval-pulse",
                Animation::new(Duration::from_millis(900)).repeat().with_easing(pulsating_between(0.35, 1.0)),
                |dot, t| dot.opacity(t),
            );
            return Some(
                chip.bg(fill)
                    .text_color(rgb(p.text))
                    .child(pulse)
                    .child(label(text))
                    .child(div().flex_shrink_0().text_color(rgb(p.muted)).child(format!("{:.0}%", progress * 100.0)))
                    .into_any_element(),
            );
        }
        if let Some(error) = &self.error {
            let first = error.lines().next().unwrap_or_default().to_string();
            return Some(
                chip.bg(rgb(p.panel))
                    .text_color(rgb(p.error))
                    .child(dot(p.error))
                    .child(label(first))
                    .into_any_element(),
            );
        }
        let loaded = self.loaded.as_ref()?;
        let time = if loaded.took.as_secs_f32() < 1.0 {
            format!("{} ms", loaded.took.as_millis())
        } else {
            format!("{:.1} s", loaded.took.as_secs_f32())
        };
        Some(
            chip.bg(rgb(p.panel))
                .text_color(rgb(p.muted))
                .child(dot(p.border))
                .child(label(format!("{}²  ·  {time}", loaded.res)))
                .into_any_element(),
        )
    }

    /// Show finished evaluations; false once nothing is running.
    fn poll_job(&mut self, cx: &mut Context<Self>) -> bool {
        let Some((job, kind)) = &self.job else { return false };
        let kind = *kind;
        let finished = job.is_finished();
        let ready = job.take_results();
        let node = job.node.clone();
        let mut changed = !ready.is_empty();
        let mut new_terrain = false;
        for result in ready {
            let mut r = self.renderer.borrow_mut();
            match result.and_then(|e| job::catching(|| upload(&mut r, &node, &e))) {
                Ok(loaded) => {
                    if let Some(l) = &loaded
                        && std::env::var_os("OT_DEBUG").is_some()
                    {
                        let s = self.cache.stats();
                        eprintln!(
                            "evaluated {} at {}² in {:?}: cache {} hits ({} from disk), {} computed, {} on disk ({} MB)",
                            l.node, l.res, l.took, s.hits, s.disk_hits, s.misses, s.disk_entries, s.disk_bytes >> 20
                        );
                    }
                    if loaded.is_some() {
                        self.loaded = loaded;
                        new_terrain = true;
                    }
                    self.error = None;
                }
                Err(e) if e.to_string().to_lowercase().contains("cancel") => {}
                Err(e) => self.error = Some(format!("{e:#}")),
            }
        }
        if new_terrain {
            self.refresh_backdrop(cx);
        }
        let percent = (self.job.as_ref().map_or(0.0, |(j, _)| j.progress()) * 100.0) as u32;
        if self.shown_percent != Some(percent) {
            self.shown_percent = Some(percent);
            changed = true;
        }
        let busy = if finished { None } else { self.job.as_ref().and_then(|(j, _)| j.activity()) };
        let busy = busy.map(|(node, f)| (node, (f * 100.0).round() as u32));
        if self.shown_busy != busy {
            self.shown_busy = busy.clone();
            let mark = busy.map(|(node, percent)| (node, percent as f32 / 100.0));
            self.graph_view.update(cx, |view, cx| view.set_busy_node(mark, cx));
            changed = true;
        }
        let chip_running = !finished
            && self.job.as_ref().is_some_and(|(j, _)| j.started.elapsed() >= CHIP_DELAY);
        if self.chip_running != chip_running {
            self.chip_running = chip_running;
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

impl Editor {
    fn render_inspector(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let mut panel = div()
            .id("settings")
            .w_full()
            .h_full()
            .flex()
            .flex_col()
            .gap_3()
            .px_2()
            .py_4()
            .overflow_y_scroll()
            .text_color(rgb(p.text));
        let Some(node) = self.selected.as_ref().and_then(|id| self.project.graph.node(id)).cloned() else {
            return panel.child(div().text_sm().text_color(rgb(p.muted)).child("Select a node to edit its settings."));
        };
        let schema = self.registry.schema(&node.type_id);
        panel = panel
            .child(
                div()
                    .id("inspector-node-info")
                    .on_hover({
                        let info = self.info_view.clone();
                        let title = schema.map_or(node.type_id.clone(), |s| s.label.clone());
                        let description = schema.map_or(String::new(), |s| s.description.clone());
                        move |hovered, _, cx| {
                            if *hovered {
                                info.update(cx, |info, cx| info.show(title.clone(), description.clone(), cx));
                            }
                        }
                    })
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .min_w_0()
                            .text_lg()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(schema.map_or(node.type_id.clone(), |s| s.label.clone())),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(p.muted))
                            .child(format!("{} · {}", node.id, node.type_id)),
                    ),
            )
            .children(
                schema
                    .filter(|s| !s.description.is_empty())
                    .map(|s| div().text_xs().text_color(rgb(p.muted)).child(s.description.clone())),
            )
            .child(ui::divider(p));
        // Settings in order, gathered into their groups (consecutive settings
        // with the same heading); ones that don't apply right now are left out.
        let value_of = |key: &str| {
            node.params.get(key).cloned().or_else(|| schema.and_then(|s| s.param(key)).map(|d| d.default.clone()))
        };
        let mut sections: Vec<(String, Vec<AnyElement>)> = Vec::new();
        for (i, c) in self.controls.iter().enumerate() {
            if !c.def.is_shown(value_of) {
                continue;
            }
            let value = node.params.get(&c.def.key).cloned().unwrap_or_else(|| c.def.default.clone());
            let label = c.def.label.clone();
            let element: AnyElement = match (&c.def.kind, &c.number) {
                _ if c.editor.is_some() => div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(div().flex().justify_between().text_sm().child(label).child(
                        div().text_xs().text_color(rgb(p.muted)).child(match c.def.kind {
                            ParamKind::Curve => "double-click: add/remove point",
                            _ => "double-click bar: add stop",
                        }),
                    ))
                    .children(c.editor.clone())
                    .into_any_element(),
                (_, Some(number)) => number.clone().into_any_element(),
                (ParamKind::Bool, _) => {
                    let on = matches!(value, ParamValue::Bool(true));
                    let key = c.def.key.clone();
                    let switch = Switch::new(("bool", i))
                        .accessibility_label(label.clone())
                        .color(rgb(p.switch_on))
                        .checked(on)
                        .on_change(cx.listener(move |this, checked: &bool, _, cx| {
                            this.set_param(&key, ParamValue::Bool(*checked), JobKind::Full, cx)
                        }));
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_sm()
                        .child(div().min_w_0().child(label))
                        .child(switch)
                        .into_any_element()
                }
                (ParamKind::Polygons, _) => self.map.update(cx, |map, cx| map.render_inspector(cx)),
                (ParamKind::File { filters }, _) => {
                    let stored = value.as_str().unwrap_or("").to_string();
                    let missing = file_param::resolve(&stored, self.project_path.as_deref())
                        .is_some_and(|path| !path.is_file());
                    let name = file_param::name(&stored);
                    let key = c.def.key.clone();
                    let filters = filters.clone();
                    let choose = ui::button(("file-choose", i))
                        .label(if stored.is_empty() { "Choose…" } else { "Change…" })
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.choose_file(&key, filters.clone(), window, cx)
                        }));
                    let key = c.def.key.clone();
                    let clear = (!stored.is_empty()).then(|| {
                        ui::button(("file-clear", i)).label("Clear").on_click(cx.listener(move |this, _, _, cx| {
                            this.set_param(&key, ParamValue::Text(String::new()), JobKind::Full, cx)
                        }))
                    });
                    // Just the name; the full path is in its tooltip.
                    let summary = if stored.is_empty() {
                        div().text_xs().text_color(rgb(p.muted)).child("No file chosen").into_any_element()
                    } else {
                        let full = file_param::resolve(&stored, self.project_path.as_deref())
                            .map_or_else(|| stored.clone(), |path| path.display().to_string());
                        div()
                            .id(("file-name", i))
                            .flex()
                            .flex_col()
                            .min_w_0()
                            .tooltip(move |window, cx| {
                                gpui_kit::component::tooltip::Tooltip::new(full.clone()).build(window, cx)
                            })
                            .child(div().text_sm().truncate().child(name))
                            .children(
                                missing.then(|| div().text_xs().text_color(rgb(p.error)).child("File not found")),
                            )
                            .into_any_element()
                    };
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_sm().child(label))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap_1()
                                .child(div().flex_1().min_w_0().child(summary))
                                .child(choose)
                                .children(clear),
                        )
                        .into_any_element()
                }
                (ParamKind::Enum { .. }, _) if node.type_id == "colour.satmap" && c.def.key == "map" => {
                    use satmap_range::RangeEdit;
                    use terrain_nodes::satmap::{PALETTE_END, PALETTE_START};

                    let current = match &value {
                        ParamValue::Text(t) => t.clone(),
                        _ => String::new(),
                    };
                    let text = |key: &str, default: &str| match node.params.get(key) {
                        Some(ParamValue::Text(t)) => t.clone(),
                        _ => default.to_string(),
                    };
                    let (mode, style) = (text("mode", "elevation"), text("style", "sampled"));
                    let preview_mode = if mode == "slope" && self.project.graph.link_into(&node.id, "terrain").is_none() {
                        "elevation"
                    } else {
                        &mode
                    };
                    let editor = cx.entity().downgrade();
                    let node_id = node.id.clone();
                    let key = c.def.key.clone();
                    let pick: satmap_browser::OnPick = Rc::new(move |map, _, cx| {
                        let _ = editor.update(cx, |this, cx| {
                            if this.selected.as_ref() == Some(&node_id) {
                                this.set_param(&key, ParamValue::Text(map), JobKind::Full, cx);
                            }
                        });
                    });
                    let view = satmap_browser::View::new(preview_mode, &style);
                    let browser = satmap_browser::browser(
                        &node.id,
                        &current,
                        view,
                        p,
                        pick,
                        window,
                        cx,
                    );
                    let range = terrain_nodes::satmap::library().get(&current).map(|map| {
                        let number = |key, default| {
                            node.params.get(key).and_then(ParamValue::as_f64).unwrap_or(default)
                        };
                        let interval = [number(PALETTE_START, 0.0), number(PALETTE_END, 1.0)];
                        let editor = cx.entity().downgrade();
                        let node_id = node.id.clone();
                        let edit: satmap_range::OnEdit = Rc::new(move |edit, cx| {
                            let _ = editor.update(cx, |this, cx| {
                                if this.selected.as_ref() != Some(&node_id) {
                                    return;
                                }
                                match edit {
                                    RangeEdit::Drag { key, value, first } => {
                                        if first {
                                            this.history.begin_group("Adjust SatMap range");
                                        }
                                        this.set_param(key, ParamValue::Float(value), JobKind::Drag, cx);
                                    }
                                    RangeEdit::Set { key, value } => {
                                        this.set_param(key, ParamValue::Float(value), JobKind::Full, cx);
                                    }
                                    RangeEdit::Finish => {
                                        this.history.end_group();
                                        this.evaluate(JobKind::Full, cx);
                                    }
                                }
                            });
                        });
                        satmap_range::palette_range(&node.id, view.strip(map), interval, p, edit, window, cx)
                    });
                    div().flex().flex_col().gap_1().child(browser).children(range).into_any_element()
                }
                (ParamKind::Enum { options }, _) => {
                    let current = match &value {
                        ParamValue::Text(t) => t.clone(),
                        _ => String::new(),
                    };
                    // A segmented control; a label's "(…)" note moves to its tooltip.
                    let mut row = ui::segmented(p).w_full().flex_wrap();
                    for (j, (k, l)) in options.iter().enumerate() {
                        let (key, choice) = (c.def.key.clone(), k.clone());
                        let (short, note) = match l.split_once(" (") {
                            Some((short, note)) => (short.to_string(), Some(note.trim_end_matches(')').to_string())),
                            None => (l.clone(), None),
                        };
                        let mut b = ui::button(("choice", i * 100 + j)).ghost().flex_1().label(short).on_click(
                            cx.listener(move |this, _, _, cx| {
                                this.set_param(&key, ParamValue::Text(choice.clone()), JobKind::Full, cx)
                            }),
                        );
                        if let Some(note) = note {
                            b = b.tooltip(note);
                        }
                        row = row.child(ui::choice(b, *k == current));
                    }
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .child(div().text_sm().child(label))
                        .child(row)
                        .into_any_element()
                }
                _ => div()
                    .flex()
                    .justify_between()
                    .text_sm()
                    .child(label)
                    .child(div().text_xs().text_color(rgb(p.muted)).child("not editable yet"))
                    .into_any_element(),
            };
            let title = c.def.label.clone();
            let description = if c.def.description.is_empty() {
                "No description is available for this setting yet.".to_string()
            } else {
                c.def.description.clone()
            };
            let info = self.info_view.clone();
            let element = div().id(("setting-info", i)).on_hover(move |hovered, _, cx| {
                if *hovered {
                    info.update(cx, |info, cx| info.show(title.clone(), description.clone(), cx));
                }
            }).child(element).into_any_element();
            match sections.last_mut() {
                Some((group, items)) if *group == c.def.group => items.push(element),
                _ => sections.push((c.def.group.clone(), vec![element])),
            }
        }
        // Grouped settings fold like the panels in Blender's properties. Each
        // run of groups is one Accordion; ungrouped settings sit between runs.
        let mut controls = div().flex().flex_col().gap_2();
        let mut run: Vec<(String, Vec<AnyElement>)> = Vec::new();
        let mut runs = 0usize;
        for (group, items) in sections.into_iter().chain([(String::new(), Vec::new())]) {
            if !group.is_empty() {
                run.push((group, items));
                continue;
            }
            if !run.is_empty() {
                let names: Vec<String> = run.iter().map(|(g, _)| g.clone()).collect();
                let mut accordion = gpui_kit::component::accordion::Accordion::new(("settings-groups", runs))
                    .multiple(true)
                    .on_toggle_click(cx.listener(move |this, open: &[usize], _, cx| {
                        for (ix, name) in names.iter().enumerate() {
                            if open.contains(&ix) {
                                this.folded_groups.remove(name);
                            } else {
                                this.folded_groups.insert(name.clone());
                            }
                        }
                        cx.notify();
                    }));
                for (group, items) in run.drain(..) {
                    let open = !self.folded_groups.contains(&group);
                    accordion = accordion.item(|item| {
                        item.open(open)
                            .title(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(group))
                            .child(div().flex().flex_col().gap_1p5().children(items))
                    });
                }
                controls = controls.child(accordion);
                runs += 1;
            }
            if !items.is_empty() {
                controls = controls.child(div().flex().flex_col().gap_1p5().children(items));
            }
        }
        panel.child(controls).child(self.render_inspector_export(&node.id, p, cx))
    }

    /// The bottom of the inspector: whether this node is the terrain and
    /// what of it is exported, with shortcuts to the Export panel.
    fn render_inspector_export(&self, node: &str, p: ui::Palette, cx: &Context<Self>) -> impl IntoElement {
        let outputs = self.outputs_of(node);
        let heightfield = outputs.iter().any(|(_, _, ty)| *ty == PortType::Heightfield);
        let is_terrain = self.terrain_node().as_deref() == Some(node);
        let marked = self.project.terrain.as_deref() == Some(node);
        let rows: Vec<String> = self
            .project
            .exports
            .iter()
            .filter(|e| e.node == node)
            .map(|e| {
                let port = outputs.iter().find(|(k, ..)| *k == e.port).map_or(e.port.clone(), |(_, l, _)| l.clone());
                let format = export::Choice::of(e).map_or(e.format.clone(), |c| c.label().to_string());
                format!("{port} → {format}")
            })
            .collect();
        let editor = cx.entity().downgrade();
        let mut section = div().flex().flex_col().gap_1p5().child(ui::divider(p)).child(ui::section("Export", p));
        if heightfield {
            let text = match (is_terrain, marked) {
                (true, true) => "This node is the terrain.",
                (true, false) => "This node is the terrain (picked automatically).",
                _ => "Another node is the terrain.",
            };
            let id = node.to_string();
            let weak = editor.clone();
            section = section.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(div().text_xs().text_color(rgb(p.muted)).child(text))
                    .children((!marked).then(|| {
                        ui::button("inspector-use-terrain").ghost().label("Use as terrain").on_click(move |_, _, cx| {
                            let _ = weak.update(cx, |e, cx| e.set_terrain(Some(&id), cx));
                        })
                    })),
            );
        }
        let has_rows = !rows.is_empty();
        for row in rows {
            section = section.child(div().text_xs().child(row));
        }
        let first = outputs.first().map(|(key, ..)| key.clone());
        let id = node.to_string();
        section.child(
            div()
                .flex()
                .gap_1()
                .children(first.map(|key| {
                    let weak = editor.clone();
                    let id = id.clone();
                    ui::button("inspector-add-export").ghost().icon(IconName::Plus).label("Export").on_click(
                        move |_, window, cx| {
                            let _ = weak.update(cx, |e, cx| {
                                e.add_export(&id, &key, cx);
                                e.show_export_panel(window, cx);
                            });
                        },
                    )
                }))
                .children(has_rows.then(|| {
                    let (weak, id) = (editor.clone(), id.clone());
                    ui::button("inspector-export-node")
                        .ghost()
                        .label(format!("Export {}", self.node_title(&id)))
                        .disabled(self.export_run.is_some())
                        .on_click(move |_, window, cx| {
                            let _ = weak.update(cx, |e, cx| {
                                e.export_node_rows(&id, window, cx);
                                e.show_export_panel(window, cx);
                            });
                        })
                }))
                .children((!self.project.exports.is_empty()).then(|| {
                    let weak = editor.clone();
                    ui::button("inspector-show-exports").ghost().label("Export panel").on_click(move |_, window, cx| {
                        let _ = weak.update(cx, |e, cx| e.show_export_panel(window, cx));
                    })
                })),
        )
    }
}

impl Editor {
    fn node_label(&self, id: &str) -> String {
        self.project
            .graph
            .node(id)
            .and_then(|node| self.registry.schema(&node.type_id))
            .map_or_else(|| id.to_string(), |schema| format!("{} ({id})", schema.label))
    }

    fn render_preview(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let preferences = self.preferences.read(cx).values;
        let mut lighting = self.lighting(cx);
        // OT_BENCH_SUN=1: sweep the sun every frame (recomputes the shadow map).
        if let Some(started) = self.bench.as_ref().and_then(|b| b.started)
            && std::env::var_os("OT_BENCH_SUN").is_some()
        {
            lighting.sun_azimuth_deg += started.elapsed().as_secs_f32() * 40.0;
        }
        let camera = self.camera;
        let stats = self.renderer.borrow().stats;
        let fps = if self.spinning && self.avg_interval > 0.0 { 1000.0 / self.avg_interval } else { 0.0 };
        let shown = match &self.loaded {
            Some(l) => format!(
                "{} at {}² in {} ms on the {}{}",
                self.node_label(&l.node),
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
            None if self.viewed.is_none() => "Select a node with a heightfield, colour or mask output to view it.".into(),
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
            div().mt_1().h(px(4.0)).w_full().rounded_sm().bg(hsla(0.0, 0.0, 1.0, 0.2)).child(
                div().h_full().rounded_sm().bg(rgb(0xe5e5e5)).w(relative(job.progress().clamp(0.02, 1.0))),
            )
        });

        let renderer = self.renderer.clone();
        let editor = cx.entity().downgrade();
        // While a dock panel is dragged, the native view (which takes every
        // mouse press and release over it) stands aside so the dock can take
        // the drop; the drag is noticed by type, so scrubbing a number keeps
        // the terrain on screen.
        if !cx.has_active_drag() {
            self.panel_drag = false;
        }
        div()
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(rgb(p.canvas))
            .on_drag_move::<DragPanel>(cx.listener(|this, _, _, cx| {
                if !this.panel_drag {
                    this.panel_drag = true;
                    cx.notify();
                }
            }))
            .children((!self.panel_drag).then(|| self.native.clone()))
            .child(
                div()
                    .id("viewport-input")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e: &MouseDownEvent, _, cx| {
                            let button = if e.modifiers.shift { MouseButton::Right } else { MouseButton::Left };
                            this.drag = Some((e.position, button));
                            if this.shading_open {
                                this.shading_open = false;
                                cx.notify();
                            }
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(|this, e: &MouseDownEvent, _, _| this.drag = Some((e.position, MouseButton::Right))),
                    )
                    .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None))
                    .on_mouse_up(MouseButton::Right, cx.listener(|this, _: &MouseUpEvent, _, _| this.drag = None))
                    .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| {
                        let dy = f32::from(e.delta.pixel_delta(px(16.0)).y);
                        this.camera.zoom((1.0 - dy * 0.004).clamp(0.5, 1.5));
                        cx.notify();
                    }))
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, _, window, _| {
                                // Camera drags are followed over the whole
                                // window (and past it), not just this pane.
                                let moves = editor.clone();
                                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                                    if phase == DispatchPhase::Bubble {
                                        moves.update(cx, |this, cx| this.window_mouse_move(e, cx)).ok();
                                    }
                                });
                                let ups = editor.clone();
                                window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                                    if phase == DispatchPhase::Bubble {
                                        ups.update(cx, |this, _| this.end_drag()).ok();
                                    }
                                });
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
                    .children(preferences.viewport.statistics.then(|| {
                        div()
                            .absolute()
                            .top_3()
                            .left_3()
                            .max_w(relative(0.95))
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(rgba(0x171717eb))
                            .border_1()
                            .border_color(rgba(0xffffff26))
                            .text_color(rgb(0xfafafa))
                            .text_size(px(11.0))
                            .font_family("Menlo")
                            .whitespace_normal()
                            .children(
                                overlay_text.lines().map(|l| div().child(l.to_string())).collect::<Vec<_>>(),
                            )
                            .children(progress_bar)
                    })),
            )
            .child(self.render_nav_gizmo(p, cx))
            .children(self.render_shading_popover(p, cx))
    }

    fn render_graph(&self, cx: &Context<Self>) -> impl IntoElement {
        div()
            .relative()
            .size_full()
            .child(self.graph_view.clone())
            .children(self.render_eval_chip(ui::palette(cx)))
            .context_menu({
                let editor = cx.entity().downgrade();
                move |menu, _, cx| {
                    let Some(editor) = editor.upgrade() else { return menu };
                    let port = editor.read(cx).graph_view.read(cx).context_port();
                    let node = editor.read(cx).graph_view.read(cx).context_node();
                    match (port, node) {
                        (Some(port), _) => editor.read(cx).port_menu(&port, menu, editor.downgrade()),
                        (None, Some(node)) => editor.read(cx).node_menu(&node, menu, editor.downgrade()),
                        (None, None) => menu,
                    }
                }
            })
    }

    fn render_graph_toolbar(&self, cx: &Context<Self>) -> Div {
        div()
            .flex()
            .items_center()
            .gap_1()
            .child(self.browse_nodes())
            .child(
                ui::button("add-node")
                    .ghost()
                    .icon(IconName::Plus)
                    .label("Add Node")
                    .tooltip("Add Node (⇧A or Tab)")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.graph_view.update(cx, |view, cx| view.show_catalog(window, cx));
                    })),
            )
    }

    fn preview_controls(&self, cx: &Context<Self>) -> Div {
        let p = ui::palette(cx);
        // Output chips: which output of the viewed node is shown, when it
        // has more than one to show (an erosion node's Height, Flow, Wear…).
        let output_chips = self.viewed.as_ref().and_then(|viewed| {
            let outputs = viewable_outputs(&self.registry, &self.project, viewed);
            if outputs.len() < 2 {
                return None;
            }
            let current = self.current_output();
            Some(ui::segmented(p).children(outputs.into_iter().enumerate().map(|(i, port)| {
                let key = port.key.clone();
                let selected = current.as_deref() == Some(key.as_str());
                let b = ui::button(("output-chip", i)).ghost().label(port.label.clone()).on_click(cx.listener(
                    move |this, _, _, cx| {
                        this.viewed_output = Some(key.clone());
                        this.evaluate(JobKind::Full, cx);
                        cx.notify();
                    },
                ));
                ui::choice(b, selected)
            })))
        });
        div()
            .flex()
            .items_center()
            .gap_1()
            .children(output_chips)
            .child(self.render_viewport_toolbar(p, cx))
    }

    fn preview_buttons(&self, cx: &Context<Self>) -> Vec<Button> {
        let mut buttons = Vec::new();
        if self.viewable_selection().is_some_and(|id| Some(id) != self.viewed.as_ref()) {
            buttons.push(
                ui::button("preview-selection")
                    .ghost()
                    .label("View selected")
                    .on_click(cx.listener(|this, _, _, cx| {
                        if this.view_selected() {
                            this.evaluate(JobKind::Full, cx);
                            cx.notify();
                        }
                    })),
            );
        }
        let pin_label = if self.preview_pinned { "Unpin preview" } else { "Pin preview" };
        buttons.push(ui::choice(
            ui::button("pin-preview")
                .ghost()
                .label(pin_label)
                .disabled(self.viewed.is_none())
                .on_click(cx.listener(|this, _, _, cx| {
                    if this.viewed.is_some() {
                        this.preview_pinned = !this.preview_pinned;
                        if this.follow_selected(this.preferences.read(cx).values.viewport.follow_selection) {
                            this.evaluate(JobKind::Full, cx);
                        }
                        cx.notify();
                    }
                })),
            self.preview_pinned,
        ));
        buttons
    }

    fn toggle_dock(&self, placement: DockPlacement, window: &mut Window, cx: &mut Context<Self>) {
        self.dock.update(cx, |dock, cx| dock.toggle_dock(placement, window, cx));
    }
}

impl Render for Editor {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let title = (format!("{} — OpenTerrain", self.project_label()), self.is_modified());
        if self.shown_title.as_ref() != Some(&title) {
            window.set_window_title(&title.0);
            window.set_window_edited(title.1);
            self.shown_title = Some(title.clone());
        }
        self.water_controls.sync(self.project.water_appearance, window, cx);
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
        self.step_snap(window);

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
        let p = ui::palette(cx);
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(p.workspace))
            .children((!window.is_fullscreen()).then(|| {
                TitleBar::new()
                    .h(EDITOR_TITLE_BAR_HEIGHT)
                    .bg(transparent_black())
                    .border_b_0()
                    .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(rgb(p.muted)).child(title.0))
            }))
            .child(div().flex_1().min_h_0().p(px(2.0)).child(self.dock.clone()))
    }
}

/// Run `call` on the editor when action `A` is dispatched (from the menu
/// bar or a shortcut), after the current event.
fn on_editor_action<A: Action>(
    cx: &mut App,
    window: AnyWindowHandle,
    editor: &WeakEntity<Editor>,
    call: fn(&mut Editor, &mut Window, &mut Context<Editor>),
) {
    let editor = editor.clone();
    cx.on_action(move |_: &A, cx| {
        let editor = editor.clone();
        cx.defer(move |cx| {
            let Some(editor) = editor.upgrade() else { return };
            let _ = window.update(cx, |_, window, cx| editor.update(cx, |e, cx| call(e, window, cx)));
        });
    });
}

fn update_menus(panels: &editor_dock::PanelSet, dock: &Entity<DockArea>, cx: &mut App) {
    let area = dock.read(cx);
    let visible = |name| panels.contains(area, name);
    let menus = [
        Menu::new("OpenTerrain").items([MenuItem::action("Settings…", OpenPreferences), MenuItem::separator(), MenuItem::action("Quit OpenTerrain", Quit)]),
        Menu::new("File").items([
            MenuItem::action("New project", NewProject),
            MenuItem::action("Open…", OpenProject),
            MenuItem::separator(),
            MenuItem::action("Save", SaveProject),
            MenuItem::action("Save as…", SaveProjectAs),
            MenuItem::separator(),
            MenuItem::action("Export", ExportAll),
            MenuItem::action("Export Panel…", ShowExportPanel),
        ]),
        Menu::new("Edit").items([
            MenuItem::action("Undo", Undo),
            MenuItem::action("Redo", Redo),
            MenuItem::separator(),
            MenuItem::action("Copy Nodes", gpui_node_graph::actions::CopySelection),
            MenuItem::action("Paste Nodes", gpui_node_graph::actions::Paste),
            MenuItem::action("Duplicate Nodes", gpui_node_graph::actions::DuplicateSelection),
        ]),
        Menu::new("View").items([
            MenuItem::submenu(Menu::new("Panels").items([
                MenuItem::action("Preview", ToggleMapPanel).checked(true).disabled(true),
                MenuItem::action("Project", ToggleProjectPanel).checked(visible("Project")),
                MenuItem::action("Samples", ToggleSamplesPanel).checked(visible("Samples")),
                MenuItem::action("Catalog", ToggleCatalogPanel).checked(visible("Catalog")),
                MenuItem::action("Info View", ToggleInfoPanel).checked(visible("Info View")),
                MenuItem::action("Inspector", ToggleInspectorPanel).checked(visible("Inspector")),
                MenuItem::action("Export", ToggleExportPanel).checked(visible("Export")),
                MenuItem::action("Node Graph", ToggleGraphPanel).checked(visible("NodeGraph")),
                MenuItem::action("Map", ToggleMapPanel).checked(visible("Map")),
            ])),
            MenuItem::separator(),
            MenuItem::action("Toggle Left Dock", ToggleLeftDock),
            MenuItem::action("Toggle Bottom Dock", ToggleBottomDock),
            MenuItem::action("Toggle Right Dock", ToggleRightDock),
            MenuItem::separator(),
            MenuItem::action("Reset Layout", ResetLayout),
        ]),
    ];
    cx.set_menus(menus);
}

fn main() {
    gpui_kit::application().with_assets(AppAssets).run(|cx| {
        gpui_kit::init(cx);
        gpui_node_graph::init(cx);
        // gpui-kit binds Tab to focus navigation; inside the graph it opens the
        // add-node menu (the deeper context wins).
        cx.bind_keys(ADD_NODE_KEYS.map(|key| {
            KeyBinding::new(key, gpui_node_graph::actions::OpenCatalog, Some("NodeGraph && !text_entry"))
        }));
        cx.bind_keys([KeyBinding::new(SETTINGS_KEY, OpenPreferences, None)]);
        // Global: text fields and the graph bind their own undo, which wins
        // while they have focus.
        cx.bind_keys([
            KeyBinding::new("cmd-n", NewProject, None),
            KeyBinding::new("cmd-o", OpenProject, None),
            KeyBinding::new("cmd-s", SaveProject, None),
            KeyBinding::new("cmd-shift-s", SaveProjectAs, None),
            KeyBinding::new("cmd-e", ExportAll, None),
            KeyBinding::new("cmd-shift-e", ShowExportPanel, None),
            KeyBinding::new("cmd-z", Undo, None),
            KeyBinding::new("cmd-shift-z", Redo, None),
            KeyBinding::new("cmd-q", Quit, None),
            KeyBinding::new("cmd-1", ToggleLeftDock, None),
            KeyBinding::new("cmd-2", ToggleBottomDock, None),
            KeyBinding::new("cmd-3", ToggleRightDock, None),
        ]);
        let bounds = Bounds::centered(None, size(px(1600.0), px(1000.0) + EDITOR_TITLE_BAR_HEIGHT), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(760.0), px(480.0) + EDITOR_TITLE_BAR_HEIGHT)),
            ..TitleBar::window_options()
        };
        let store = PreferenceStore::load();
        ui::set_native_appearance(store.values.appearance.theme, cx);
        let (window, editor) = gpui_kit::open_window(options, cx, |window, cx| {
            cx.new(|cx| Editor::new(store, window, cx))
        })
        .expect("open window");
        let (panels, dock) = (editor.read(cx).panels.clone(), editor.read(cx).dock.clone());
        update_menus(&panels, &dock, cx);
        let editor = editor.downgrade();
        on_editor_action::<NewProject>(cx, window, &editor, Editor::new_project);
        on_editor_action::<OpenProject>(cx, window, &editor, Editor::open_dialog);
        on_editor_action::<SaveProject>(cx, window, &editor, Editor::save);
        on_editor_action::<SaveProjectAs>(cx, window, &editor, Editor::save_as);
        on_editor_action::<Undo>(cx, window, &editor, |e, _, cx| e.undo(false, cx));
        on_editor_action::<Redo>(cx, window, &editor, |e, _, cx| e.undo(true, cx));
        on_editor_action::<ToggleLeftDock>(cx, window, &editor, |e, window, cx| {
            e.toggle_dock(DockPlacement::Left, window, cx);
        });
        on_editor_action::<ToggleBottomDock>(cx, window, &editor, |e, window, cx| {
            e.toggle_dock(DockPlacement::Bottom, window, cx);
        });
        on_editor_action::<ToggleRightDock>(cx, window, &editor, |e, window, cx| {
            e.toggle_dock(DockPlacement::Right, window, cx);
        });
        on_editor_action::<ToggleProjectPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Project", w, cx));
        on_editor_action::<ToggleSamplesPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Samples", w, cx));
        on_editor_action::<ToggleCatalogPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Catalog", w, cx));
        on_editor_action::<ToggleInfoPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Info View", w, cx));
        on_editor_action::<ToggleInspectorPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Inspector", w, cx));
        on_editor_action::<ToggleGraphPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "NodeGraph", w, cx));
        on_editor_action::<ToggleMapPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Map", w, cx));
        on_editor_action::<ToggleExportPanel>(cx, window, &editor, |e, w, cx| e.panels.toggle(&e.dock, "Export", w, cx));
        on_editor_action::<ExportAll>(cx, window, &editor, Editor::export_all);
        on_editor_action::<ShowExportPanel>(cx, window, &editor, Editor::show_export_panel);
        on_editor_action::<ResetLayout>(cx, window, &editor, |e, w, cx| editor_dock::reset(&e.dock, &e.panels, w, cx));
        on_editor_action::<Quit>(cx, window, &editor, |e, window, cx| {
            e.confirm_discard(window, cx, Box::new(|_, _, cx| cx.quit()));
        });
        cx.on_action(move |_: &OpenPreferences, cx| {
            let editor = editor.clone();
            cx.defer(move |cx| {
                let Some(editor) = editor.upgrade() else { return };
                let view = editor.read(cx).preferences_view.clone();
                let _ = window.update(cx, |_, window, cx| preferences_view::open(view, window, cx));
            });
        });
        cx.activate(true);
    });
}
