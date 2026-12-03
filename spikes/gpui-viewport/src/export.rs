//! Exporting from the editor: the rows of the Export panel (the project's
//! `exports`), the terrain flag, and builds that run in the background.
//!
//! Every row is one file (or one grid of tile files): a node output and a
//! format, optionally a file name and the engine it was set up for. The
//! terrain flag names the node whose heightfield is the finished terrain;
//! moving it moves the rows that export that heightfield.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui_kit::*;
use gpui_node_graph::NodeBadge;
use terrain_core::export::{ExportFormat, ExportPreset};
use terrain_core::node::PortType;
use terrain_core::project::ExportSpec;
use terrain_core::{EditState, EvalOptions, Project};

use crate::job::{Engine, catching};
use crate::Editor;

/// Build sizes offered in the Export panel, by what they suit.
pub const SIZES: &[(&str, &[u32])] = &[
    ("Powers of two", &[1024, 2048, 4096, 8192]),
    ("Unreal Landscape", &[505, 1009, 2017, 4033, 8129]),
    ("Unity Terrain", &[513, 1025, 2049, 4097]),
];

/// Badge colours on graph nodes.
const TERRAIN_BADGE: u32 = 0x6fae7a;
const EXPORT_BADGE: u32 = 0x7a9cc6;

/// A choice in a row's format menu: an engine preset or a plain format.
#[derive(Clone, Copy, PartialEq)]
pub enum Choice {
    Preset(ExportPreset),
    Format(ExportFormat),
}

impl Choice {
    pub fn of(spec: &ExportSpec) -> Option<Self> {
        if let Some(preset) = spec.preset.as_deref().and_then(ExportPreset::parse) {
            return Some(Self::Preset(preset));
        }
        ExportFormat::parse(&spec.format).map(Self::Format)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Preset(preset) => preset.label(),
            Self::Format(format) => format_label(format),
        }
    }

    pub fn format(self) -> ExportFormat {
        match self {
            Self::Preset(preset) => preset.format(),
            Self::Format(format) => format,
        }
    }

    /// What the format menu offers for an output of type `ty`, in groups.
    pub fn menu(ty: PortType) -> Vec<(&'static str, Vec<Self>)> {
        let formats = |list: &[ExportFormat]| {
            list.iter().copied().filter(|f| f.supports(ty)).map(Self::Format).collect::<Vec<_>>()
        };
        let mut groups = Vec::new();
        if ty == PortType::Heightfield {
            groups.push(("Engines", ExportPreset::ALL.into_iter().map(Self::Preset).collect()));
        }
        let images = formats(&[ExportFormat::Png16, ExportFormat::Png8, ExportFormat::Exr32, ExportFormat::R16]);
        if !images.is_empty() {
            groups.push(("Images", images));
        }
        let points = formats(&[
            ExportFormat::Csv,
            ExportFormat::Json,
            ExportFormat::CsvAttributed,
            ExportFormat::JsonAttributed,
            ExportFormat::ExrPoints,
        ]);
        if !points.is_empty() {
            groups.push(("Points", points));
        }
        groups
    }
}

pub fn format_label(format: ExportFormat) -> &'static str {
    match format {
        ExportFormat::Png16 => "PNG 16-bit",
        ExportFormat::Png8 => "PNG 8-bit",
        ExportFormat::Exr32 => "EXR 32-bit float",
        ExportFormat::R16 => "RAW 16-bit (R16)",
        ExportFormat::Csv => "CSV",
        ExportFormat::Json => "JSON",
        ExportFormat::CsvAttributed => "Plants CSV",
        ExportFormat::JsonAttributed => "Plants JSON",
        ExportFormat::ExrPoints => "Points EXR",
    }
}

/// The best format for a new row exporting an output of type `ty`.
pub fn default_choice(ty: PortType) -> Choice {
    match ty {
        PortType::Heightfield => Choice::Format(ExportFormat::Png16),
        PortType::ColorMap => Choice::Format(ExportFormat::Png8),
        PortType::PointSet => Choice::Format(ExportFormat::Csv),
        _ => Choice::Format(ExportFormat::Png8),
    }
}

/// How a finished or failed export is reported.
pub enum ExportStatus {
    Done { files: Vec<PathBuf>, folder: PathBuf, took: Duration },
    Failed(String),
}

/// A build writing files on a background thread.
pub struct ExportRun {
    /// What is being exported, for the status line ("3 files", "Mountain").
    pub what: String,
    pub started: Instant,
    pub folder: PathBuf,
    cancel: Arc<AtomicBool>,
    progress: Arc<AtomicU32>,
    activity: Arc<Mutex<Option<String>>>,
    result: Arc<Mutex<Option<anyhow::Result<Vec<PathBuf>>>>>,
    /// Move the single exported file here when done (a one-off export).
    move_to: Option<PathBuf>,
}

impl ExportRun {
    fn start(
        project: Project,
        exports: Vec<ExportSpec>,
        folder: PathBuf,
        base_dir: Option<PathBuf>,
        engine: Engine,
        what: String,
        move_to: Option<PathBuf>,
    ) -> Self {
        let run = Self {
            what,
            started: Instant::now(),
            folder: folder.clone(),
            cancel: Arc::default(),
            progress: Arc::default(),
            activity: Arc::default(),
            result: Arc::default(),
            move_to,
        };
        let (cancel, progress, activity, result) =
            (run.cancel.clone(), run.progress.clone(), run.activity.clone(), run.result.clone());
        let resolution = project.build.resolution;
        std::thread::spawn(move || {
            let report = |p: f32| progress.store(p.to_bits(), Ordering::Relaxed);
            let on_node = |id: &str, _: f32| *activity.lock().unwrap() = Some(id.to_string());
            let written = catching(|| {
                let opts = EvalOptions {
                    cancel: Some(&cancel),
                    progress: Some(&report),
                    on_node: Some(&on_node),
                    cache: Some(&engine.cache),
                    base_dir: base_dir.as_deref(),
                    gpu: engine.gpu.as_ref(),
                };
                let registry = project.registry(&engine.registry);
                let written = terrain_core::export::build_exports(
                    &project, &registry, &exports, resolution, &folder, &opts,
                )?;
                if let Some(gpu) = &engine.gpu {
                    gpu.flush()?;
                }
                Ok(written)
            });
            *result.lock().unwrap() = Some(written);
        });
        run
    }

    pub fn progress(&self) -> f32 {
        f32::from_bits(self.progress.load(Ordering::Relaxed)).clamp(0.0, 1.0)
    }

    /// The node being computed, if any.
    pub fn activity(&self) -> Option<String> {
        self.activity.lock().unwrap().clone()
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    fn take(&self) -> Option<anyhow::Result<Vec<PathBuf>>> {
        self.result.lock().unwrap().take()
    }
}

impl Drop for ExportRun {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Editor {
    /// The registry with the project's custom nodes.
    fn project_registry(&self) -> std::borrow::Cow<'_, terrain_core::NodeRegistry> {
        self.project.registry(&self.registry)
    }

    /// The type of `node.port`, if both exist.
    pub fn output_type(&self, node: &str, port: &str) -> Option<PortType> {
        let registry = self.project_registry();
        let schema = registry.schema(&self.project.graph.node(node)?.type_id)?;
        schema.output(port).map(|o| o.ty)
    }

    /// Outputs of `node` as (key, label, type).
    pub fn outputs_of(&self, node: &str) -> Vec<(String, String, PortType)> {
        let registry = self.project_registry();
        self.project
            .graph
            .node(node)
            .and_then(|n| registry.schema(&n.type_id))
            .map(|s| s.outputs.iter().map(|o| (o.key.clone(), o.label.clone(), o.ty)).collect())
            .unwrap_or_default()
    }

    /// A node's short title (its type's label).
    pub fn node_title(&self, id: &str) -> String {
        let registry = self.project_registry();
        self.project
            .graph
            .node(id)
            .and_then(|n| registry.schema(&n.type_id))
            .map_or_else(|| id.to_string(), |s| s.label.clone())
    }

    /// "Mountain · Height", or just "Mountain" for a node with one output.
    pub fn output_label(&self, node: &str, port: &str) -> String {
        let outputs = self.outputs_of(node);
        let title = self.node_title(node);
        match outputs.iter().find(|(key, ..)| key == port) {
            Some((_, label, _)) if outputs.len() > 1 => format!("{title} · {label}"),
            Some(_) => title,
            None => format!("{title} · {port} (missing)"),
        }
    }

    /// The finished terrain, marked or picked automatically.
    pub fn terrain_node(&self) -> Option<String> {
        self.project.terrain_node(&self.registry)
    }

    /// Nodes with a heightfield output, for the terrain menu.
    pub fn heightfield_nodes(&self) -> Vec<String> {
        self.project
            .graph
            .nodes()
            .filter(|n| self.project.heightfield_output(&self.registry, &n.id).is_some())
            .map(|n| n.id.clone())
            .collect()
    }

    /// Mark `node` as the finished terrain (`None`: pick it automatically).
    pub fn set_terrain(&mut self, node: Option<&str>, cx: &mut Context<Self>) {
        if self.project.terrain.as_deref() == node {
            return;
        }
        let before = EditState::of(&self.project);
        if let Err(e) = self.project.set_terrain(&self.registry, node) {
            self.error = Some(e.to_string());
        } else {
            self.record("Set terrain", None, before);
        }
        self.sync_badges(cx);
        cx.notify();
    }

    /// Add a row exporting `node.port`, in its best format. A heightfield
    /// row copies the engine preset of the project's other rows, if any.
    pub fn add_export(&mut self, node: &str, port: &str, cx: &mut Context<Self>) {
        let Some(ty) = self.output_type(node, port) else { return };
        let mut choice = default_choice(ty);
        if ty == PortType::Heightfield
            && let Some(preset) = self.project.exports.iter().find_map(|e| e.preset.as_deref().and_then(ExportPreset::parse))
        {
            choice = Choice::Preset(preset);
        }
        let mut spec = ExportSpec::new(node, port, choice.format().key());
        if let Choice::Preset(preset) = choice {
            spec.preset = Some(preset.key().into());
        }
        // A second row of the same output and format needs its own name.
        if self.project.exports.iter().any(|e| (&e.node, &e.port, &e.format) == (&spec.node, &spec.port, &spec.format)) {
            spec.name = Some(format!("{}_{}", terrain_core::export::sanitise(&self.node_title(node)), self.project.exports.len() + 1));
        }
        let before = EditState::of(&self.project);
        self.project.exports.push(spec);
        self.record("Add export", None, before);
        self.after_export_edit(cx);
    }

    /// Change row `index`; one undo step per kind of change (`merge`).
    pub fn edit_export(&mut self, index: usize, merge: &str, edit: impl FnOnce(&mut ExportSpec), cx: &mut Context<Self>) {
        let Some(current) = self.project.exports.get(index).cloned() else { return };
        let mut spec = current.clone();
        edit(&mut spec);
        if spec == current {
            return;
        }
        let before = EditState::of(&self.project);
        self.project.exports[index] = spec;
        self.record("Change export", Some(&format!("export:{index}:{merge}")), before);
        self.after_export_edit(cx);
    }

    pub fn set_export_choice(&mut self, index: usize, choice: Choice, cx: &mut Context<Self>) {
        self.edit_export(index, "format", |spec| {
            spec.format = choice.format().key().into();
            spec.preset = match choice {
                Choice::Preset(preset) => Some(preset.key().into()),
                Choice::Format(_) => None,
            };
        }, cx);
    }

    /// Point row `index` at another output, keeping its format if it fits.
    pub fn set_export_source(&mut self, index: usize, node: &str, port: &str, cx: &mut Context<Self>) {
        let Some(ty) = self.output_type(node, port) else { return };
        let fallback = default_choice(ty);
        self.edit_export(index, "source", |spec| {
            spec.node = node.into();
            spec.port = port.into();
            let fits = ExportFormat::parse(&spec.format).is_some_and(|f| f.supports(ty));
            if !fits {
                spec.format = fallback.format().key().into();
            }
            if ty != PortType::Heightfield {
                spec.preset = None;
            }
        }, cx);
    }

    pub fn remove_export(&mut self, index: usize, cx: &mut Context<Self>) {
        if index >= self.project.exports.len() {
            return;
        }
        let before = EditState::of(&self.project);
        self.project.exports.remove(index);
        self.record("Remove export", None, before);
        self.after_export_edit(cx);
    }

    fn after_export_edit(&mut self, cx: &mut Context<Self>) {
        self.export_status = None;
        self.sync_badges(cx);
        cx.notify();
    }

    pub fn set_build_resolution(&mut self, resolution: u32, cx: &mut Context<Self>) {
        if self.project.build.resolution != resolution {
            self.project.build.resolution = resolution;
            self.build_dirty = true;
            self.export_status = None;
            cx.notify();
        }
    }

    /// Choose the folder exports are written to.
    pub fn choose_export_folder(&mut self, then_export: bool, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Export Here".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(paths))) = chosen.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            let _ = this.update_in(cx, |this, window, cx| {
                // Inside the project's folder, keep the path relative so the
                // project can move with its exports.
                let stored = this
                    .project_dir()
                    .and_then(|dir| path.strip_prefix(dir).ok().map(|rel| format!("{}/", rel.display())))
                    .filter(|rel| rel != "/")
                    .unwrap_or_else(|| path.display().to_string());
                this.project.build.folder = stored;
                this.build_dirty = true;
                this.export_status = None;
                cx.notify();
                if then_export {
                    this.export_all(window, cx);
                }
            });
        })
        .detach();
    }

    pub fn project_dir(&self) -> Option<&Path> {
        self.project_path.as_deref().and_then(Path::parent)
    }

    /// Where exports go, or `None` when the folder is relative and the
    /// project hasn't been saved.
    pub fn export_folder(&self) -> Option<PathBuf> {
        let folder = Path::new(&self.project.build.folder);
        if folder.is_absolute() {
            Some(folder.to_path_buf())
        } else {
            self.project_dir().map(|dir| dir.join(folder))
        }
    }

    /// Export every row (⌘E).
    pub fn export_all(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rows: Vec<usize> = (0..self.project.exports.len()).collect();
        self.export_rows(&rows, window, cx);
    }

    /// Export the rows exporting outputs of `node`.
    pub fn export_node_rows(&mut self, node: &str, window: &mut Window, cx: &mut Context<Self>) {
        let rows: Vec<usize> =
            self.project.exports.iter().enumerate().filter(|(_, e)| e.node == node).map(|(i, _)| i).collect();
        self.export_rows(&rows, window, cx);
    }

    fn export_rows(&mut self, rows: &[usize], window: &mut Window, cx: &mut Context<Self>) {
        if self.export_run.is_some() {
            return;
        }
        if rows.is_empty() {
            self.show_export_panel(window, cx);
            self.export_status = Some(ExportStatus::Failed(
                "Nothing to export yet: add a row with +.".into(),
            ));
            cx.notify();
            return;
        }
        let Some(folder) = self.export_folder() else {
            // An unsaved project has no folder to put "output/" in.
            self.choose_export_folder(true, window, cx);
            return;
        };
        let exports: Vec<ExportSpec> = rows.iter().filter_map(|&i| self.project.exports.get(i).cloned()).collect();
        let what = match exports.as_slice() {
            [one] => self.output_label(&one.node, &one.port),
            many => format!("{} exports", many.len()),
        };
        self.start_export(exports, folder, what, None, cx);
    }

    fn start_export(
        &mut self,
        exports: Vec<ExportSpec>,
        folder: PathBuf,
        what: String,
        move_to: Option<PathBuf>,
        cx: &mut Context<Self>,
    ) {
        let base_dir = self.project_dir().map(Path::to_path_buf);
        let run = ExportRun::start(self.project.clone(), exports, folder, base_dir, self.engine(), what, move_to);
        self.export_run = Some(run);
        self.export_status = None;
        self._export_poll = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(Duration::from_millis(50)).await;
                let running = this.update(cx, |this, cx| this.poll_export(cx)).unwrap_or(false);
                if !running {
                    break;
                }
            }
        }));
        cx.notify();
    }

    /// Export one output to a file the user picks, without adding a row.
    pub fn export_once(&mut self, node: &str, port: &str, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ty) = self.output_type(node, port) else { return };
        let format = default_choice(ty).format();
        let folder = self
            .export_folder()
            .filter(|f| f.is_dir())
            .or_else(|| self.project_dir().map(Path::to_path_buf))
            .or_else(|| std::env::home_dir().map(|home| home.join("Documents")))
            .unwrap_or_else(|| PathBuf::from("."));
        let name = format!(
            "{}_{}.{}",
            terrain_core::export::sanitise(&self.node_title(node)),
            self.project.build.resolution,
            format.extension()
        );
        let chosen = cx.prompt_for_new_path(&folder, Some(&name));
        let (node, port) = (node.to_string(), port.to_string());
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(path))) = chosen.await else { return };
            let _ = this.update(cx, |this, cx| {
                // The format follows the extension typed, if it is one we write.
                let typed = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
                let format = match typed.as_deref() {
                    Some("exr") => ExportFormat::Exr32,
                    Some("r16" | "raw") => ExportFormat::R16,
                    Some("csv") => ExportFormat::Csv,
                    Some("json") => ExportFormat::Json,
                    _ => format,
                };
                let format = if format.supports(ty) { format } else { default_choice(ty).format() };
                let Some(parent) = path.parent().map(Path::to_path_buf) else { return };
                // Build into a scratch folder beside the file, then move it
                // into place, so no build.json is left next to it.
                let scratch = parent.join(format!(".openterrain-export-{}", std::process::id()));
                let mut spec = ExportSpec::new(&node, &port, format.key());
                spec.name = Some("export".into());
                let what = this.output_label(&node, &port);
                this.start_export(vec![spec], scratch, what, Some(path), cx);
            });
        })
        .detach();
    }

    /// Show the result of a finished export; false once nothing is running.
    fn poll_export(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(run) = &self.export_run else { return false };
        let Some(result) = run.take() else {
            cx.notify();
            return true;
        };
        let run = self.export_run.take().expect("checked above");
        self.export_status = Some(match result {
            Ok(files) => match &run.move_to {
                Some(target) => {
                    let moved = files
                        .iter()
                        .find(|f| f.file_name().is_some_and(|n| n != "build.json"))
                        .map(|file| std::fs::rename(file, target));
                    let _ = std::fs::remove_dir_all(&run.folder);
                    match moved {
                        Some(Ok(())) => ExportStatus::Done {
                            files: vec![target.clone()],
                            folder: target.parent().map(Path::to_path_buf).unwrap_or_default(),
                            took: run.started.elapsed(),
                        },
                        Some(Err(e)) => ExportStatus::Failed(format!("Couldn't write {}: {e}", target.display())),
                        None => ExportStatus::Failed("The export wrote no file.".into()),
                    }
                }
                None => ExportStatus::Done { files, folder: run.folder.clone(), took: run.started.elapsed() },
            },
            Err(e) if e.to_string().to_lowercase().contains("cancel") => {
                if run.move_to.is_some() {
                    let _ = std::fs::remove_dir_all(&run.folder);
                }
                ExportStatus::Failed("Export cancelled.".into())
            }
            Err(e) => {
                if run.move_to.is_some() {
                    let _ = std::fs::remove_dir_all(&run.folder);
                }
                ExportStatus::Failed(format!("{e:#}"))
            }
        });
        cx.notify();
        false
    }

    pub fn cancel_export(&mut self, cx: &mut Context<Self>) {
        if let Some(run) = &self.export_run {
            run.cancel();
        }
        cx.notify();
    }

    /// Bring the Export panel forward, adding it to the dock if it was closed (⌘⇧E).
    pub fn show_export_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (panels, dock) = (self.panels.clone(), self.dock.clone());
        cx.defer_in(window, move |_, window, cx| panels.show(&dock, "Export", window, cx));
    }

    /// Mark the terrain and exported nodes in the graph.
    pub fn sync_badges(&mut self, cx: &mut Context<Self>) {
        let mut badges: HashMap<String, Vec<NodeBadge>> = HashMap::new();
        if let Some(terrain) = self.terrain_node() {
            badges.entry(terrain).or_default().push(NodeBadge { label: "Terrain".into(), color: TERRAIN_BADGE });
        }
        for e in &self.project.exports {
            let list = badges.entry(e.node.clone()).or_default();
            if !list.iter().any(|b| b.label == "Export") {
                list.push(NodeBadge { label: "Export".into(), color: EXPORT_BADGE });
            }
        }
        self.graph_view.update(cx, |view, cx| view.set_node_badges(badges, cx));
    }

    /// Engine import values for the rows' presets, as (preset, [(label, value)]).
    pub fn import_values(&self) -> Vec<(ExportPreset, Vec<(&'static str, String)>)> {
        let world = &self.project.world;
        let res = self.project.build.resolution;
        let mut presets: Vec<ExportPreset> = Vec::new();
        for e in &self.project.exports {
            if let Some(preset) = e.preset.as_deref().and_then(ExportPreset::parse)
                && !presets.contains(&preset)
            {
                presets.push(preset);
            }
        }
        presets
            .into_iter()
            .map(|preset| {
                let values = match preset {
                    ExportPreset::Unreal => {
                        let cell = world.size_m[0] / (res.max(2) - 1) as f64;
                        let hints = terrain_core::export::UnrealHints::new(world, cell);
                        vec![
                            ("Scale X / Y", format!("{:.3}", hints.xy_scale)),
                            ("Scale Z", format!("{:.3}", hints.z_scale)),
                            ("Location Z", format!("{:.1}", hints.z_location)),
                        ]
                    }
                    ExportPreset::Unity => vec![
                        ("Terrain Width", format!("{:.0}", world.size_m[0])),
                        ("Terrain Length", format!("{:.0}", world.size_m[1])),
                        ("Terrain Height", format!("{:.1}", world.height_span())),
                        ("Resolution", res.to_string()),
                        ("Depth / Byte Order", "Bit 16 / Windows".into()),
                    ],
                };
                (preset, values)
            })
            .collect()
    }

    /// Height precision of a 16-bit export, e.g. "0.8 cm per step".
    pub fn height_step(&self) -> String {
        let step_m = self.project.world.height_span() as f64 / 65535.0;
        if step_m < 0.01 {
            format!("{:.1} mm per step", step_m * 1000.0)
        } else {
            format!("{:.1} cm per step", step_m * 100.0)
        }
    }

    /// The file name a row writes, without tiles.
    pub fn export_file_name(&self, spec: &ExportSpec) -> String {
        let format = ExportFormat::parse(&spec.format);
        let ext = format.map_or("?", ExportFormat::extension);
        let base = match &spec.name {
            Some(name) => terrain_core::export::sanitise_file_name(name),
            None => self.automatic_name(spec),
        };
        format!("{base}.{ext}")
    }

    /// The name the engine gives a row's file when none is set.
    pub fn automatic_name(&self, spec: &ExportSpec) -> String {
        format!(
            "{}-{}_{}_{}",
            terrain_core::export::sanitise(&self.node_title(&spec.node)),
            spec.node,
            terrain_core::export::sanitise(&spec.port),
            self.project.build.resolution
        )
    }
}

/// A folder for display: `~/…` for the home folder.
pub fn short_path(path: &Path) -> String {
    if let Some(home) = std::env::home_dir()
        && let Ok(rest) = path.strip_prefix(&home)
    {
        return format!("~/{}", rest.display());
    }
    path.display().to_string()
}
