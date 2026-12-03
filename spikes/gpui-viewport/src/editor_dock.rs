//! The editor's dock panels and their saved layout.

use std::{fs, path::PathBuf, rc::Rc, sync::Arc};

use gpui_kit::base::{LayoutDirection, ResizeHandleContext};
use gpui_kit::component::button::Button;
use gpui_kit::component::dock::{
    BasePanel, DockArea, DockAreaRenderer, DockAreaState, DockContext, DockLayout, DockPlacement,
    DockSkin, DropIndicator, NodeId, Panel, PanelId, PanelEvent, PanelInfo, PanelState, TabGroupContext, TabGroupRenderer,
    panel_handle, register_panel,
};
use gpui_kit::*;

use crate::{Editor, catalog_panel::CatalogPanel, export_panel::ExportPanel, info_view::InfoView, project_panel::{ProjectPanel, RecipesPanel}, ui};

/// Bump this for incompatible layout changes. Panel names are saved keys.
const LAYOUT_VERSION: usize = 5;

const PANEL_GUTTER: Pixels = px(2.0);
const PANEL_BORDER: Pixels = px(1.0);

#[derive(Clone, Copy)]
enum PaneKind {
    Preview,
    Map,
    Graph,
    Inspector,
}

impl PaneKind {
    const ALL: [Self; 4] = [Self::Preview, Self::Map, Self::Graph, Self::Inspector];

    fn name(self) -> &'static str {
        match self {
            Self::Preview => "Preview",
            Self::Map => "Map",
            Self::Graph => "NodeGraph",
            Self::Inspector => "Inspector",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Graph => "Node graph",
            _ => self.name(),
        }
    }
}

struct EditorPane {
    editor: WeakEntity<Editor>,
    kind: PaneKind,
    focus: FocusHandle,
    _observe: Subscription,
}

impl EditorPane {
    fn new(editor: &Entity<Editor>, kind: PaneKind, cx: &mut Context<Self>) -> Self {
        if matches!(kind, PaneKind::Map) {
            MAP_PANE.set(Some(cx.entity_id()));
        }
        Self {
            editor: editor.downgrade(),
            kind,
            focus: cx.focus_handle(),
            _observe: cx.observe(editor, |_, _, cx| cx.notify()),
        }
    }
}

impl EventEmitter<PanelEvent> for EditorPane {}

impl Focusable for EditorPane {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for EditorPane {
    fn panel_name(&self) -> &'static str {
        self.kind.name()
    }

    fn closable(&self, _: &App) -> bool {
        !matches!(self.kind, PaneKind::Preview)
    }
}

impl Panel for EditorPane {
    fn title(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let node = match self.kind {
            PaneKind::Preview => self.editor.upgrade().and_then(|editor| {
                let editor = editor.read(cx);
                editor.viewed.as_ref().map(|node| editor.node_label(node))
            }),
            _ => None,
        };
        let title = match node {
            Some(node) => format!("Preview · {node}"),
            None => self.kind.title().to_string(),
        };
        div().text_xs().overflow_hidden().text_ellipsis().whitespace_nowrap().child(title)
    }

    fn title_suffix(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        self.editor
            .update(cx, |editor, cx| match self.kind {
                PaneKind::Preview => Some(editor.preview_controls(cx).into_any_element()),
                PaneKind::Map | PaneKind::Graph | PaneKind::Inspector => None,
            })
            .ok()
            .flatten()
    }

    fn toolbar_buttons(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Option<Vec<Button>> {
        self.editor
            .update(cx, |editor, cx| match self.kind {
                PaneKind::Preview => Some(editor.preview_buttons(cx)),
                PaneKind::Map | PaneKind::Graph | PaneKind::Inspector => None,
            })
            .ok()
            .flatten()
    }

    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for EditorPane {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.editor
            .update(cx, |editor, cx| match self.kind {
                PaneKind::Preview => editor.render_preview(cx).into_any_element(),
                PaneKind::Map => editor.map.clone().into_any_element(),
                PaneKind::Graph => editor.render_graph(cx).into_any_element(),
                PaneKind::Inspector => editor.render_inspector(window, cx).into_any_element(),
            })
            .unwrap_or_else(|_| div().into_any_element())
    }
}

// Keep the dock's standard chrome and add the graph controls over the centre
// of its title bar. The skin's title suffix is pinned to the trailing edge.
struct EditorDockSkin {
    dock: Rc<DockSkin>,
    editor: WeakEntity<Editor>,
}

impl DockAreaRenderer for EditorDockSkin {
    fn split_frame(&self, node: NodeId, axis: Axis, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        self.dock.split_frame(node, axis, window, cx).bg(rgb(ui::palette(cx).workspace))
    }

    fn render_split_handle(&self, handle: &ResizeHandleContext, window: &mut Window, cx: &mut App) -> Option<AnyElement> {
        self.dock.render_split_handle(handle, window, cx)
    }

    fn closed_dock_extent(&self, placement: DockPlacement) -> Pixels {
        let strip = self.dock.closed_dock_extent(placement);
        if strip > px(0.0) { strip + (PANEL_GUTTER + PANEL_BORDER) * 2.0 } else { strip }
    }

    fn render_dock(
        &self,
        dock: &DockContext,
        content: AnyElement,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let chrome = self.dock.render_dock(dock, content, window, cx);
        // DockSkin always paints the edge handle's hairline. Cover its one-point
        // strip with the gutter colour. The deferred grip still paints on top.
        let gutter = div().absolute().bg(rgb(ui::palette(cx).workspace));
        let gutter = match dock.placement().physical(LayoutDirection::global(cx)) {
            DockPlacement::Left => gutter.right_0().top_0().bottom_0().w(px(1.0)),
            DockPlacement::Right => gutter.left_0().top_0().bottom_0().w(px(1.0)),
            DockPlacement::Bottom => gutter.top_0().left_0().right_0().h(px(1.0)),
            DockPlacement::Center => return chrome,
        };
        div().relative().flex().size_full().child(chrome).child(gutter).into_any_element()
    }

    fn tab_group_renderer(&self) -> Rc<dyn TabGroupRenderer> {
        Rc::new(EditorTabBar { tabs: self.dock.tab_group_renderer(), editor: self.editor.clone() })
    }
}

struct EditorTabBar {
    tabs: Rc<dyn TabGroupRenderer>,
    editor: WeakEntity<Editor>,
}

impl TabGroupRenderer for EditorTabBar {
    fn frame(&self, group: &TabGroupContext, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        let p = ui::palette(cx);
        // Keep the card inside the dock slot so the gutter shares the existing resize hit area.
        self.tabs
            .frame(group, window, cx)
            .relative()
            .bg(transparent_black())
            .p(PANEL_GUTTER + PANEL_BORDER)
            .child(
                div()
                    .absolute()
                    .inset_0p5()
                    .rounded(px(7.0))
                    .border(PANEL_BORDER)
                    .border_color(rgb(p.border))
                    .bg(rgb(p.panel)),
            )
    }

    fn content_frame(&self, group: &TabGroupContext, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        // The native viewport has a rectangular clip. Inset the body from the curved corners.
        self.tabs.content_frame(group, window, cx).px(px(3.0)).pb(px(3.0))
    }

    fn render_tab_bar(&self, group: &TabGroupContext, window: &mut Window, cx: &mut App) -> AnyElement {
        let bar = div().px(px(3.0)).child(self.tabs.render_tab_bar(group, window, cx));
        if group.is_collapsed()
            || !group.active_panel().is_some_and(|panel| panel.panel_name(cx) == PaneKind::Graph.name())
        {
            return bar.into_any_element();
        }
        let Ok(controls) = self.editor.update(cx, |editor, cx| editor.render_graph_toolbar(cx)) else {
            return bar.into_any_element();
        };
        bar.relative()
            .child(div().absolute().inset_0().flex().items_center().justify_center().child(controls))
            .into_any_element()
    }

    fn render_active_panel(
        &self,
        panel: AnyView,
        group: &TabGroupContext,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        self.tabs.render_active_panel(panel, group, window, cx)
    }

    fn render_drop_indicator(&self, indicator: DropIndicator, window: &mut Window, cx: &mut App) -> Option<AnyElement> {
        self.tabs.render_drop_indicator(indicator, window, cx)
    }
}

thread_local! {
    /// The Map pane, for [`show_map`].
    static MAP_PANE: std::cell::Cell<Option<EntityId>> = const { std::cell::Cell::new(None) };
}

/// Bring the Map tab to the front, wherever it is docked.
pub fn show_map(area: &Entity<DockArea>, window: &mut Window, cx: &mut App) {
    if let Some(id) = MAP_PANE.get() {
        area.update(cx, |area, cx| area.select_panel(PanelId::from(id), window, cx));
    }
}

fn layout_file() -> Option<PathBuf> {
    std::env::home_dir().map(|home| home.join("Library/Application Support/OpenTerrain/dock.json"))
}

fn saved_layout() -> Option<DockAreaState> {
    let bytes = fs::read(layout_file()?).ok()?;
    let state: DockAreaState = serde_json::from_slice(&bytes).ok()?;
    valid_layout(&state).then_some(state)
}

fn valid_layout(state: &DockAreaState) -> bool {
    if state.version != Some(LAYOUT_VERSION) {
        return false;
    }

    fn collect_panels<'a>(state: &'a PanelState, panels: &mut Vec<&'a str>) -> bool {
        match &state.info {
            PanelInfo::Panel(_) if state.children.is_empty() => {
                panels.push(&state.panel_name);
                true
            }
            PanelInfo::Tabs { active_index } if *active_index < state.children.len() => state
                .children
                .iter()
                .all(|child| matches!(child.info, PanelInfo::Panel(_)) && collect_panels(child, panels)),
            PanelInfo::Stack { sizes, axis }
                if *axis <= 1
                    && !state.children.is_empty()
                    && sizes.len() == state.children.len()
                    && sizes.iter().all(|size| f32::from(*size) >= 0.0) =>
            {
                state.children.iter().all(|child| collect_panels(child, panels))
            }
            _ => false,
        }
    }

    let mut panels = Vec::new();
    if !collect_panels(&state.center, &mut panels) {
        return false;
    }
    for (dock, placement) in [
        (&state.left_dock, DockPlacement::Left),
        (&state.right_dock, DockPlacement::Right),
        (&state.bottom_dock, DockPlacement::Bottom),
    ] {
        if let Some(dock) = dock
            && (dock.placement() != placement
                || f32::from(dock.size()) <= 0.0
                || !collect_panels(dock.panel(), &mut panels))
        {
            return false;
        }
    }
    panels.sort_unstable();
    let allowed = ["Catalog", "Export", "Info View", "Inspector", "Map", "NodeGraph", "Preview", "Project", "Samples"];
    panels.contains(&"Preview") && panels.iter().all(|p| allowed.contains(p))
        && panels.windows(2).all(|pair| pair[0] != pair[1])
}

pub fn save(area: &Entity<DockArea>, cx: &App) {
    let Some(path) = layout_file() else { return };
    let folder = path.parent().expect("dock layout has a containing directory");
    let result = (|| -> anyhow::Result<()> {
        fs::create_dir_all(folder)?;
        let mut file = tempfile::NamedTempFile::new_in(folder)?;
        serde_json::to_writer_pretty(&mut file, &area.read(cx).dump(cx))?;
        file.persist(&path)?;
        Ok(())
    })();
    if let Err(error) = result {
        eprintln!("Could not save dock layout: {error:#}");
    }
}

#[derive(Clone)]
pub struct PanelSet {
    project: Entity<ProjectPanel>,
    recipes: Entity<RecipesPanel>,
    info: Entity<InfoView>,
    export: Entity<ExportPanel>,
    pub(crate) catalog: Entity<CatalogPanel>,
    panes: Vec<(PaneKind, Entity<EditorPane>)>,
}

impl PanelSet {
    fn pane(&self, name: &str) -> Option<&Entity<EditorPane>> {
        self.panes.iter().find(|(kind, _)| kind.name() == name).map(|(_, pane)| pane)
    }

    fn id(&self, name: &str) -> Option<PanelId> {
        let id = match name {
            "Project" => self.project.entity_id(),
            "Samples" => self.recipes.entity_id(),
            "Info View" => self.info.entity_id(),
            "Export" => self.export.entity_id(),
            "Catalog" => self.catalog.entity_id(),
            _ => self.pane(name)?.entity_id(),
        };
        Some(PanelId::from(id))
    }

    pub fn contains(&self, area: &DockArea, name: &str) -> bool {
        let Some(id) = self.id(name) else { return false };
        [DockPlacement::Center, DockPlacement::Left, DockPlacement::Right, DockPlacement::Bottom]
            .iter().any(|placement| area.layout(*placement).is_some_and(|tree| tree.panels().any(|p| p == id)))
    }

    pub fn toggle(&self, area: &Entity<DockArea>, name: &str, window: &mut Window, cx: &mut App) {
        if name == "Preview" { return; }
        area.update(cx, |area, cx| {
            if self.contains(area, name) {
                match name {
                    "Project" => area.remove_panel(self.project.clone(), window, cx),
                    "Samples" => area.remove_panel(self.recipes.clone(), window, cx),
                    "Info View" => area.remove_panel(self.info.clone(), window, cx),
                    "Export" => area.remove_panel(self.export.clone(), window, cx),
                    "Catalog" => area.remove_panel(self.catalog.clone(), window, cx),
                    _ => if let Some(pane) = self.pane(name) { area.remove_panel(pane.clone(), window, cx); },
                }
                for placement in [DockPlacement::Left, DockPlacement::Right, DockPlacement::Bottom] {
                    if area.has_dock(placement) && area.is_empty(placement, cx) {
                        area.remove_dock(placement, window, cx);
                    }
                }
            } else {
                let placement = match name {
                    "Inspector" | "Export" => DockPlacement::Right,
                    "NodeGraph" => DockPlacement::Bottom,
                    "Map" => DockPlacement::Center,
                    _ => DockPlacement::Left,
                };
                let handle = match name {
                    "Project" => panel_handle(self.project.clone()),
                    "Samples" => panel_handle(self.recipes.clone()),
                    "Info View" => panel_handle(self.info.clone()),
                    "Export" => panel_handle(self.export.clone()),
                    "Catalog" => panel_handle(self.catalog.clone()),
                    _ => match self.pane(name) { Some(pane) => panel_handle(pane.clone()), None => return },
                };
                area.add_panel_view(handle, placement, None, window, cx);
                if placement != DockPlacement::Center && !area.is_dock_open(placement) {
                    area.toggle_dock(placement, window, cx);
                }
            }
        });
    }
}

impl PanelSet {
    /// Bring a panel to the front, adding it to the dock if it is closed.
    pub fn show(&self, area: &Entity<DockArea>, name: &str, window: &mut Window, cx: &mut App) {
        if !self.contains(area.read(cx), name) {
            self.toggle(area, name, window, cx);
        }
        let Some(id) = self.id(name) else { return };
        area.update(cx, |area, cx| {
            for placement in [DockPlacement::Left, DockPlacement::Right, DockPlacement::Bottom] {
                let here = area.layout(placement).is_some_and(|tree| tree.panels().any(|p| p == id));
                if here && !area.is_dock_open(placement) {
                    area.toggle_dock(placement, window, cx);
                }
            }
            area.select_panel(id, window, cx);
        });
    }
}

pub fn reset(area: &Entity<DockArea>, panels: &PanelSet, window: &mut Window, cx: &mut App) {
    area.update(cx, |area, cx| {
        for placement in [DockPlacement::Left, DockPlacement::Right, DockPlacement::Bottom] {
            area.remove_dock(placement, window, cx);
        }
        let tabs = |panel, cx: &App| DockLayout::tabs().panel_view(panel, cx);
        let pane = |name| panel_handle(panels.pane(name).expect("known pane").clone());
        let center = tabs(pane("Preview"), cx).panel_view(pane("Map"), cx).active_index(0);
        area.set_center(center, window, cx);
        let left = tabs(panel_handle(panels.project.clone()), cx)
            .panel_view(panel_handle(panels.recipes.clone()), cx)
            .panel_view(panel_handle(panels.catalog.clone()), cx).active_index(0);
        let left = DockLayout::v_split().child(left, None).child(tabs(panel_handle(panels.info.clone()), cx), None);
        area.set_dock(DockPlacement::Left, left, window, cx);
        area.set_dock_size(DockPlacement::Left, px(260.0), window, cx);
        let right = tabs(pane("Inspector"), cx).panel_view(panel_handle(panels.export.clone()), cx).active_index(0);
        area.set_dock(DockPlacement::Right, right, window, cx);
        area.set_dock_size(DockPlacement::Right, px(320.0), window, cx);
        area.set_dock(DockPlacement::Bottom, tabs(pane("NodeGraph"), cx), window, cx);
        area.set_dock_size(DockPlacement::Bottom, px(320.0), window, cx);
        for placement in [DockPlacement::Left, DockPlacement::Right, DockPlacement::Bottom] {
            if !area.is_dock_open(placement) { area.toggle_dock(placement, window, cx); }
        }
    });
}

pub fn build(
    editor: &Entity<Editor>,
    project: &Entity<ProjectPanel>,
    info: &Entity<InfoView>,
    registry: Arc<terrain_core::NodeRegistry>,
    window: &mut Window,
    cx: &mut App,
) -> (Entity<DockArea>, PanelSet) {
    let panes: Vec<_> = PaneKind::ALL.into_iter().map(|kind| (kind, cx.new(|cx| EditorPane::new(editor, kind, cx)))).collect();
    for (kind, pane) in &panes {
        let pane = pane.clone();
        register_panel(cx, kind.name(), move |_, _, _| panel_handle(pane.clone()));
    }
    let project_panel = project.downgrade();
    register_panel(cx, project.read(cx).panel_name(), move |_, _, _| {
        panel_handle(project_panel.upgrade().expect("editor retains its project panel"))
    });

    let info_panel = info.clone();
    register_panel(cx, "Info View", move |_, _, _| panel_handle(info_panel.clone()));
    let recipes = cx.new(|cx| RecipesPanel::new(editor, registry.clone(), cx));
    let recipes_panel = recipes.clone();
    register_panel(cx, "Samples", move |_, _, _| {
        panel_handle(recipes_panel.clone())
    });

    let export = cx.new(|cx| ExportPanel::new(editor, cx));
    let export_panel = export.clone();
    register_panel(cx, "Export", move |_, _, _| panel_handle(export_panel.clone()));

    let catalog = cx.new(|cx| CatalogPanel::new(editor, registry, window, cx));
    let catalog_panel = catalog.clone();
    register_panel(cx, "Catalog", move |_, _, _| panel_handle(catalog_panel.clone()));

    let panels = PanelSet { project: project.clone(), recipes, info: info.clone(), export, catalog, panes };
    let editor_handle = editor.downgrade();
    let mut skin = None;
    let area = cx.new(|cx| {
        let dock = DockSkin::new(cx);
        skin = Some(dock.clone());
        let renderer = EditorDockSkin { dock, editor: editor_handle };
        DockArea::new("editor-dock", Some(LAYOUT_VERSION), window, cx).with_renderer(Rc::new(renderer))
    });
    let skin = skin.expect("dock skin is initialized with the area");
    skin.set_split_divider_line_visible(false, cx);
    skin.set_close_button_visible(true, cx);
    let restored = saved_layout().is_some_and(|state| {
        area.update(cx, |area, cx| area.load(state, window, cx))
            .inspect_err(|error| eprintln!("Could not restore dock layout: {error:#}"))
            .is_ok()
    });
    if !restored {
        reset(&area, &panels, window, cx);
    }
    (area, panels)
}
