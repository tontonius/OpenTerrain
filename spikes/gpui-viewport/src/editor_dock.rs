//! Spike: the editor's panes in a gpui-kit dock (`OT_DOCK=1`).
//!
//! Each pane is a dock panel that asks the editor to draw it, so the
//! editor's state and rendering stay where they are. The layout is saved to
//! `~/Library/Application Support/OpenTerrain/dock.json` whenever it changes
//! and restored at start-up.

use std::path::PathBuf;
use std::rc::Rc;

use gpui_kit::component::dock::{
    BasePanel, DockArea, DockAreaState, DockEvent, DockLayout, DockPlacement, DockSkin, Panel, PanelEvent,
    panel_handle, register_panel,
};
use gpui_kit::*;

use crate::Editor;

/// The editor's panes. Their names are what saved layouts find them by:
/// never rename one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaneKind {
    Preview,
    Graph,
    Project,
    Inspector,
}

impl PaneKind {
    const ALL: [Self; 4] = [Self::Preview, Self::Graph, Self::Project, Self::Inspector];

    fn name(self) -> &'static str {
        match self {
            Self::Preview => "Preview",
            Self::Graph => "NodeGraph",
            Self::Project => "Project",
            Self::Inspector => "Inspector",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Preview => "Preview",
            Self::Graph => "Node graph",
            Self::Project => "Project",
            Self::Inspector => "Inspector",
        }
    }
}

pub struct EditorPane {
    editor: WeakEntity<Editor>,
    kind: PaneKind,
    focus: FocusHandle,
    _observe: Subscription,
}

impl EditorPane {
    fn new(editor: &Entity<Editor>, kind: PaneKind, cx: &mut Context<Self>) -> Self {
        Self {
            editor: editor.downgrade(),
            kind,
            focus: cx.focus_handle(),
            // Redraw with the editor.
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
        false
    }
}

impl Panel for EditorPane {
    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.kind.title()
    }

    /// The panes draw their own card and margins.
    fn inner_padding(&self, _: &App) -> bool {
        false
    }
}

impl Render for EditorPane {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let kind = self.kind;
        self.editor
            .update(cx, |editor, cx| editor.pane_element(kind, window, cx))
            .unwrap_or_else(|_| div().into_any_element())
    }
}

fn layout_file() -> Option<PathBuf> {
    std::env::home_dir().map(|home| home.join("Library/Application Support/OpenTerrain/dock.json"))
}

/// Build the dock for `editor`: the saved layout if there is one, else the
/// default (project left, preview with the graph below, inspector right).
pub fn build(editor: &Entity<Editor>, window: &mut Window, cx: &mut App) -> (Entity<DockArea>, Rc<DockSkin>) {
    for kind in PaneKind::ALL {
        let editor = editor.clone();
        register_panel(cx, kind.name(), move |_, _, cx| {
            let editor = editor.clone();
            panel_handle(cx.new(|cx| EditorPane::new(&editor, kind, cx)))
        });
    }
    let (area, skin) = DockSkin::dock_area("editor-dock", Some(1), window, cx);
    let saved = layout_file()
        .and_then(|f| std::fs::read(f).ok())
        .and_then(|bytes| serde_json::from_slice::<DockAreaState>(&bytes).ok());
    let restored = saved.is_some_and(|state| {
        area.update(cx, |area, cx| area.load(state, window, cx))
            .inspect_err(|e| eprintln!("dock layout not restored: {e}"))
            .is_ok()
    });
    if !restored {
        let pane = |kind, cx: &mut App| {
            let editor = editor.clone();
            cx.new(|cx| EditorPane::new(&editor, kind, cx))
        };
        let preview = pane(PaneKind::Preview, cx);
        let graph = pane(PaneKind::Graph, cx);
        let project = pane(PaneKind::Project, cx);
        let inspector = pane(PaneKind::Inspector, cx);
        area.update(cx, |area, cx| {
            let tabs = |panel, cx: &App| DockLayout::tabs().panel_view(panel, cx);
            area.set_center(tabs(panel_handle(preview), cx), window, cx);
            area.set_dock(DockPlacement::Bottom, tabs(panel_handle(graph), cx), window, cx);
            // OT_DOCK=tabs: Project and Inspector share the left dock (a
            // dock's last panel can't be dragged out, so this is the layout
            // to try rearranging in).
            if std::env::var("OT_DOCK").as_deref() == Ok("tabs") {
                let both = DockLayout::tabs()
                    .panel_view(panel_handle(project), cx)
                    .panel_view(panel_handle(inspector), cx);
                area.set_dock(DockPlacement::Left, both, window, cx);
            } else {
                area.set_dock(DockPlacement::Left, tabs(panel_handle(project), cx), window, cx);
                area.set_dock(DockPlacement::Right, tabs(panel_handle(inspector), cx), window, cx);
            }
            area.set_dock_size(DockPlacement::Bottom, px(320.0), window, cx);
            area.set_dock_size(DockPlacement::Left, px(260.0), window, cx);
            area.set_dock_size(DockPlacement::Right, px(320.0), window, cx);
        });
    }
    // Save on every change: fine for a spike, a real one debounces.
    cx.subscribe(&area, |area, event: &DockEvent, cx| {
        if matches!(event, DockEvent::LayoutChanged)
            && let Some(file) = layout_file()
        {
            let state = area.read(cx).dump(cx);
            if let Ok(json) = serde_json::to_vec_pretty(&state) {
                let _ = std::fs::write(file, json);
            }
        }
    })
    .detach();
    (area, skin)
}
