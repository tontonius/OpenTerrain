//! The Project panel: the open project and recent projects,
//! each with a thumbnail made from the preview saved in the project file.
//!
//! The editor owns the project, the files and the recent list.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{BasePanel, Panel, PanelEvent};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use terrain_core::{NodeRegistry, Project, ProjectPreview, World};

use crate::Editor;
use crate::ui::{self, Palette};

/// Thumbnail sizes, in points.
const CURRENT_THUMB: f32 = 56.0;
const RECENT_THUMB: f32 = 30.0;

/// What the panel knows about a project file, read once.
struct FileInfo {
    thumb: Option<Arc<Image>>,
}

pub struct ProjectPanel {
    editor: WeakEntity<Editor>,
    registry: Arc<NodeRegistry>,
    focus: FocusHandle,
    _observe: Subscription,
    files: HashMap<PathBuf, FileInfo>,
    /// The open project's thumbnail, made from its preview in memory.
    current: Option<(ProjectPreview, Option<Arc<Image>>)>,
}

impl ProjectPanel {
    pub fn new(editor: &Entity<Editor>, registry: Arc<NodeRegistry>, cx: &mut Context<Self>) -> Self {
        Self {
            editor: editor.downgrade(),
            registry,
            focus: cx.focus_handle(),
            _observe: cx.observe(editor, |_, _, cx| cx.notify()),
            files: HashMap::new(),
            current: None,
        }
    }

    /// Read `path` again next time it is shown (it was just saved).
    pub fn forget(&mut self, path: &Path) {
        self.files.remove(path);
    }

    fn file(&mut self, path: &Path) -> &FileInfo {
        let registry = &self.registry;
        self.files.entry(path.to_path_buf()).or_insert_with(|| {
            let thumb = Project::load(path, registry)
                .ok()
                .and_then(|(p, _)| p.preview.as_ref().and_then(|preview| thumbnail(preview, &p.world)));
            FileInfo { thumb }
        })
    }

    fn current_thumb(&mut self, preview: Option<&ProjectPreview>, world: &World) -> Option<Arc<Image>> {
        let preview = preview?;
        if self.current.as_ref().is_none_or(|(shown, _)| shown != preview) {
            self.current = Some((preview.clone(), thumbnail(preview, world)));
        }
        self.current.as_ref().and_then(|(_, thumb)| thumb.clone())
    }
}

impl EventEmitter<PanelEvent> for ProjectPanel {}

impl Focusable for ProjectPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for ProjectPanel {
    fn panel_name(&self) -> &'static str {
        "Project"
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for ProjectPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().text_xs().child("Project")
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }

    fn toolbar_buttons(&mut self, _: &mut Window, _: &mut Context<Self>) -> Option<Vec<Button>> {
        let editor = &self.editor;
        Some(vec![
            icon_button("new-project", IconName::Plus, "New project (⌘N)", editor, Editor::new_project),
            icon_button("open-project", IconName::FolderOpen, "Open project (⌘O)", editor, Editor::open_dialog),
            icon_button("open-settings", IconName::Settings, "Settings (⌘,)", editor, |e, window, cx| {
                crate::preferences_view::open(e.preferences_view.clone(), window, cx);
            }),
        ])
    }
}

impl Render for ProjectPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let Some(editor) = self.editor.upgrade() else { return div().into_any_element() };
        let (label, path, modified, world, preview, recent) = {
            let e = editor.read(cx);
            (
                e.project_label(),
                e.project_path.clone(),
                e.is_modified(),
                e.project.world.clone(),
                e.project.preview.clone(),
                e.recent.projects.clone(),
            )
        };
        let current_thumb = self.current_thumb(preview.as_ref(), &world);
        let weak = self.editor.clone();

        let location = path.as_deref().and_then(Path::parent).map(short_folder);
        let file_name = path
            .as_deref()
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Not saved yet".into());
        let current = div()
            .flex()
            .items_center()
            .gap_2p5()
            .child(thumb_box(current_thumb, CURRENT_THUMB, p))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .min_w_0()
                    .gap_0p5()
                    .child(
                        div()
                            .flex()
                            .gap_1p5()
                            .items_baseline()
                            .child(div().text_sm().font_weight(FontWeight::MEDIUM).text_ellipsis().child(label))
                            .when(modified, |row| row.child(div().text_xs().text_color(rgb(p.muted)).child("Edited"))),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(p.muted))
                            .text_ellipsis()
                            .child(match &location {
                                Some(folder) => format!("{folder}/{file_name}"),
                                None => file_name,
                            }),
                    )
                    .child(div().text_xs().text_color(rgb(p.muted)).child(describe_world(&world))),
            );

        let now = SystemTime::now();
        let mut recent_rows = Vec::new();
        for (i, entry) in recent.iter().filter(|r| Some(&r.path) != path.as_ref()).enumerate() {
            let file = &entry.path;
            let thumb = self.file(file).thumb.clone();
            let when = now.duration_since(entry.used()).ok().map(ago);
            let name = crate::project_name(file);
            let folder = file.parent().map(short_folder).unwrap_or_default();
            recent_rows.push(
                row(("recent", i), p)
                    .child(thumb_box(thumb, RECENT_THUMB, p))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w_0()
                            .child(div().text_sm().text_ellipsis().child(name))
                            .child(div().text_xs().text_color(rgb(p.muted)).text_ellipsis().child(folder)),
                    )
                    .children(when.map(|w| div().flex_shrink_0().text_xs().text_color(rgb(p.muted)).child(w)))
                    .on_click(open_on_click(&weak, file.clone())),
            );
        }


        div()
            .id("project-panel")
            .size_full()
            .flex()
            .flex_col()
            .gap_4()
            .p_4()
            .overflow_y_scroll()
            .text_color(rgb(p.text))
            .child(current)
            .when(!recent_rows.is_empty(), |panel| {
                panel.child(
                    div().flex().flex_col().gap_1p5().child(ui::section("Recent", p)).child(
                        div().flex().flex_col().gap_0p5().children(recent_rows),
                    ),
                )
            })
            .into_any_element()
    }
}

/// Browse bundled terrain recipes as starting points for new projects.
pub struct RecipesPanel {
    editor: WeakEntity<Editor>,
    registry: Arc<NodeRegistry>,
    focus: FocusHandle,
    files: HashMap<PathBuf, Option<Arc<Image>>>,
}

impl RecipesPanel {
    pub fn new(editor: &Entity<Editor>, registry: Arc<NodeRegistry>, cx: &mut Context<Self>) -> Self {
        Self { editor: editor.downgrade(), registry, focus: cx.focus_handle(), files: HashMap::new() }
    }
}

impl EventEmitter<PanelEvent> for RecipesPanel {}
impl Focusable for RecipesPanel {
    fn focus_handle(&self, _: &App) -> FocusHandle { self.focus.clone() }
}
impl BasePanel for RecipesPanel {
    fn panel_name(&self) -> &'static str { "Samples" }
    fn closable(&self, _: &App) -> bool { false }
}
impl Panel for RecipesPanel {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().text_xs().child("Samples")
    }
    fn inner_padding(&self, _: &App) -> bool { false }
}
impl Render for RecipesPanel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let mut recipes = div().grid().grid_cols(2).gap_2();
        for (i, (label, path)) in crate::sample_paths().iter().enumerate() {
            let thumb = self.files.entry(path.clone()).or_insert_with(|| {
                Project::load(path, &self.registry).ok().and_then(|(project, _)| {
                    project.preview.as_ref().and_then(|preview| thumbnail(preview, &project.world))
                })
            }).clone();
            let editor = self.editor.clone();
            let path = path.clone();
            recipes = recipes.child(div().id(("recipe", i)).flex().flex_col().gap_1().p_1()
                .rounded(px(6.0)).cursor_pointer().hover(|style| style.bg(rgb(p.hover)))
                .child(thumb_fill(thumb, p))
                .child(div().text_sm().text_ellipsis().child(*label))
                .on_click(move |_, window, cx| {
                    let path = path.clone();
                    let _ = editor.update(cx, |editor, cx| editor.request_recipe(path, window, cx));
                }));
        }
        div().id("recipes-panel").size_full().flex().flex_col().gap_3().p_4().overflow_y_scroll()
            .text_color(rgb(p.text))
            .child(ui::section("Starting point recipes", p))
            .child(div().text_xs().text_color(rgb(p.muted)).child("Start a new project from a terrain recipe."))
            .child(recipes)
    }
}

type EditorCall = fn(&mut Editor, &mut Window, &mut Context<Editor>);

fn icon_button(id: &'static str, icon: IconName, tip: &'static str, editor: &WeakEntity<Editor>, call: EditorCall) -> Button {
    let editor = editor.clone();
    ui::button(id).ghost().icon(icon).accessibility_label(tip).tooltip(tip).on_click(move |_, window, cx| {
        let _ = editor.update(cx, |e, cx| call(e, window, cx));
    })
}

fn open_on_click(editor: &WeakEntity<Editor>, path: PathBuf) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    let editor = editor.clone();
    move |_, window, cx| {
        let path = path.clone();
        let _ = editor.update(cx, |e, cx| e.request_open(path, window, cx));
    }
}

fn row(id: impl Into<ElementId>, p: Palette) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_2()
        .px_1p5()
        .py_1()
        .rounded(px(6.0))
        .cursor_pointer()
        .hover(|style| style.bg(rgb(p.hover)))
}

/// A square thumbnail, or a placeholder for a project saved without one.
fn thumb_box(thumb: Option<Arc<Image>>, size: f32, p: Palette) -> AnyElement {
    let frame = div().flex_shrink_0().size(px(size)).rounded(px(if size > 40.0 { 6.0 } else { 4.0 })).overflow_hidden();
    match thumb {
        Some(image) => frame.child(img(image).size_full()).into_any_element(),
        None => placeholder(frame, p, size * 0.45).into_any_element(),
    }
}

/// A thumbnail filling its tile's width.
fn thumb_fill(thumb: Option<Arc<Image>>, p: Palette) -> AnyElement {
    let frame = div().w_full().aspect_ratio(1.0).rounded(px(4.0)).overflow_hidden();
    match thumb {
        Some(image) => frame.child(img(image).size_full()).into_any_element(),
        None => placeholder(frame, p, 18.0).into_any_element(),
    }
}

fn placeholder(frame: Div, p: Palette, icon: f32) -> Div {
    frame
        .flex()
        .items_center()
        .justify_center()
        .bg(rgb(p.canvas))
        .border_1()
        .border_color(rgb(p.border))
        .child(gpui_kit::component::Icon::new(IconName::Mountain).size(px(icon)).text_color(rgb(p.muted)))
}

/// "8.2 km · 0–1,600 m · seed 52".
fn describe_world(world: &World) -> String {
    let [w, h] = world.size_m;
    let size = if (w - h).abs() < 0.5 { km(w) } else { format!("{} × {}", km(w), km(h)) };
    let [lo, hi] = world.height_range_m;
    format!("{size} · {}–{} m · seed {}", thousands(lo), thousands(hi), world.seed)
}

fn km(metres: f64) -> String {
    if metres >= 1000.0 { format!("{:.1} km", metres / 1000.0) } else { format!("{metres:.0} m") }
}

fn thousands(v: f32) -> String {
    let n = v.round() as i64;
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

/// A folder with the home folder shortened to `~`.
fn short_folder(folder: &Path) -> String {
    match std::env::home_dir().and_then(|home| folder.strip_prefix(home).ok().map(Path::to_path_buf)) {
        Some(rest) if rest.as_os_str().is_empty() => "~".into(),
        Some(rest) => format!("~/{}", rest.display()),
        None => folder.display().to_string(),
    }
}

/// How long ago, briefly: "now", "12 min", "3 h", "Yesterday", "5 days".
fn ago(age: std::time::Duration) -> String {
    let minutes = age.as_secs() / 60;
    match minutes {
        0 => "now".into(),
        1..=59 => format!("{minutes} min"),
        60..=1439 => format!("{} h", minutes / 60),
        1440..=2879 => "Yesterday".into(),
        _ if minutes < 60 * 24 * 60 => format!("{} days", minutes / 1440),
        _ => format!("{} months", minutes / (1440 * 30)),
    }
}

/// A shaded relief of the preview: elevation tint times light from the
/// north-west, as a PNG for the image element.
pub fn thumbnail(preview: &ProjectPreview, world: &World) -> Option<Arc<Image>> {
    let heights = preview.heights().ok()?;
    let n = preview.res as usize;
    if n < 2 {
        return None;
    }
    let cell = (world.size_m[0] / (n - 1) as f64) as f32;
    let [lo, hi] = preview.range_m;
    let span = (hi - lo).max(1.0);
    // Light from the north-west, 45° up; relief exaggerated so small
    // thumbnails still read.
    let light = [-0.5f32, -0.5, std::f32::consts::FRAC_1_SQRT_2];
    let at = |x: usize, y: usize| heights[y.min(n - 1) * n + x.min(n - 1)] * 2.0;
    let mut rgba = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let dx = (at(x + 1, y) - at(x.saturating_sub(1), y)) / (2.0 * cell);
            let dy = (at(x, y + 1) - at(x, y.saturating_sub(1))) / (2.0 * cell);
            let len = (dx * dx + dy * dy + 1.0).sqrt();
            let normal = [-dx / len, -dy / len, 1.0 / len];
            let lambert = (normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2]).max(0.0);
            let shade = 0.3 + 0.7 * lambert;
            let t = ((heights[y * n + x] - lo) / span).clamp(0.0, 1.0);
            // Warm grey-brown low, near white high.
            let base = [0.55 + 0.39 * t, 0.51 + 0.42 * t, 0.45 + 0.46 * t];
            for c in base {
                rgba.push((c * shade * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            rgba.push(255);
        }
    }
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, n as u32, n as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().ok()?;
        writer.write_image_data(&rgba).ok()?;
    }
    Some(Arc::new(Image::from_bytes(ImageFormat::Png, png_bytes)))
}

#[cfg(test)]
mod tests {
    use super::{ImageFormat, ProjectPreview, World, ago, describe_world, thousands, thumbnail};

    #[test]
    fn readable_world_and_age() {
        let world = World { size_m: [8192.0, 8192.0], height_range_m: [0.0, 1600.0], seed: 52 };
        assert_eq!(describe_world(&world), "8.2 km · 0–1,600 m · seed 52");
        assert_eq!(thousands(-12345.4), "-12,345");
        assert_eq!(ago(std::time::Duration::from_secs(30)), "now");
        assert_eq!(ago(std::time::Duration::from_secs(3 * 3600)), "3 h");
        assert_eq!(ago(std::time::Duration::from_secs(30 * 3600)), "Yesterday");
    }

    #[test]
    fn a_thumbnail_is_a_png_of_the_preview() {
        let n = 32;
        let heights: Vec<f32> = (0..n * n).map(|i| (i % n) as f32 * 10.0).collect();
        let preview = ProjectPreview::from_heights("n", &heights, n as u32, n as u32).unwrap();
        let world = World { size_m: [1000.0, 1000.0], height_range_m: [0.0, 400.0], seed: 1 };
        let image = thumbnail(&preview, &world).expect("thumbnail");
        assert_eq!(image.format, ImageFormat::Png);
        assert!(image.bytes.starts_with(b"\x89PNG"));
    }
}
