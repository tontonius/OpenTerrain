//! The editor's dock layout, shared by pointer resizing and keyboard controls.

use gpui_kit::{Pixels, Point};
use serde::{Deserialize, Serialize};

pub const MIN_WINDOW_WIDTH: f32 = 760.0;
pub const MIN_WINDOW_HEIGHT: f32 = 480.0;
pub const SIDE_RAIL: f32 = 36.0;
pub const DIVIDER: f32 = 2.0;
pub const WORKSPACE_INSET: f32 = 4.0;
pub const GRAPH_RAIL: f32 = 30.0;
const MIN_VIEWPORT_WIDTH: f32 = 320.0;
const MIN_VIEWPORT_HEIGHT: f32 = 220.0;
const HIDE_DISTANCE: f32 = 48.0;
const REOPEN_DISTANCE: f32 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    Projects,
    Inspector,
    Graph,
}

impl Pane {
    pub fn name(self) -> &'static str {
        match self {
            Self::Projects => "Project sidebar",
            Self::Inspector => "Inspector",
            Self::Graph => "Node graph",
        }
    }

    fn minimum(self) -> f32 {
        match self {
            Self::Projects => 184.0,
            Self::Inspector => 232.0,
            Self::Graph => 146.0,
        }
    }

    fn maximum(self) -> f32 {
        match self {
            Self::Projects => 480.0,
            Self::Inspector => 680.0,
            Self::Graph => f32::INFINITY,
        }
    }

    fn rail(self) -> f32 {
        if self == Self::Graph { GRAPH_RAIL } else { SIDE_RAIL }
    }

    pub fn delta(self, start: Point<Pixels>, end: Point<Pixels>) -> f32 {
        f32::from(match self {
            Self::Projects => end.x - start.x,
            Self::Inspector => start.x - end.x,
            Self::Graph => start.y - end.y,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkspaceLayout {
    project_width: f32,
    inspector_width: f32,
    graph_fraction: f32,
    project_hidden: bool,
    inspector_hidden: bool,
    graph_hidden: bool,
}

impl Default for WorkspaceLayout {
    fn default() -> Self {
        Self {
            project_width: 220.0,
            inspector_width: 300.0,
            graph_fraction: 0.38,
            project_hidden: false,
            inspector_hidden: false,
            graph_hidden: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DockSizes {
    pub project: f32,
    pub inspector: f32,
    pub graph: f32,
}

impl DockSizes {
    pub fn size(self, pane: Pane) -> f32 {
        match pane {
            Pane::Projects => self.project,
            Pane::Inspector => self.inspector,
            Pane::Graph => self.graph,
        }
    }
}

fn side_budget(width: f32) -> f32 {
    width - 2.0 * (WORKSPACE_INSET + DIVIDER) - MIN_VIEWPORT_WIDTH
}

fn dock_height(height: f32) -> f32 {
    height - 2.0 * WORKSPACE_INSET - DIVIDER
}

impl WorkspaceLayout {
    pub fn hidden(self, pane: Pane) -> bool {
        match pane {
            Pane::Projects => self.project_hidden,
            Pane::Inspector => self.inspector_hidden,
            Pane::Graph => self.graph_hidden,
        }
    }

    fn set_hidden(&mut self, pane: Pane, hidden: bool) {
        match pane {
            Pane::Projects => self.project_hidden = hidden,
            Pane::Inspector => self.inspector_hidden = hidden,
            Pane::Graph => self.graph_hidden = hidden,
        }
    }

    pub fn toggle(&mut self, pane: Pane) {
        self.set_hidden(pane, !self.hidden(pane));
    }

    pub fn reset_size(&mut self, pane: Pane) {
        if self.hidden(pane) {
            self.set_hidden(pane, false);
            return;
        }
        let defaults = Self::default();
        match pane {
            Pane::Projects => self.project_width = defaults.project_width,
            Pane::Inspector => self.inspector_width = defaults.inspector_width,
            Pane::Graph => self.graph_fraction = defaults.graph_fraction,
        }
    }

    fn preferred_side(self, pane: Pane, width: f32) -> f32 {
        if self.hidden(pane) { pane.rail() } else { width.clamp(pane.minimum(), pane.maximum()) }
    }

    pub fn sizes(self, width: f32, height: f32) -> DockSizes {
        let project = self.preferred_side(Pane::Projects, self.project_width);
        let inspector = self.preferred_side(Pane::Inspector, self.inspector_width);
        let project_min = if self.project_hidden { SIDE_RAIL } else { Pane::Projects.minimum() };
        let inspector_min = if self.inspector_hidden { SIDE_RAIL } else { Pane::Inspector.minimum() };

        // Squeeze the flexible width of both panels on a smaller display.
        // The saved widths come back when more room is available.
        let flexible = project - project_min + inspector - inspector_min;
        let budget = (side_budget(width) - project_min - inspector_min).max(0.0);
        let scale = if flexible > budget { budget / flexible } else { 1.0 };
        let graph = if self.graph_hidden {
            GRAPH_RAIL
        } else {
            let height = dock_height(height);
            (self.graph_fraction * height)
                .clamp(Pane::Graph.minimum(), (height - MIN_VIEWPORT_HEIGHT).max(Pane::Graph.minimum()))
        };
        DockSizes {
            project: project_min + (project - project_min) * scale,
            inspector: inspector_min + (inspector - inspector_min) * scale,
            graph,
        }
    }

    pub fn resize(&mut self, pane: Pane, size: f32, width: f32, height: f32) {
        let sizes = self.sizes(width, height);
        let available = match pane {
            Pane::Projects => side_budget(width) - sizes.inspector,
            Pane::Inspector => side_budget(width) - sizes.project,
            Pane::Graph => dock_height(height) - MIN_VIEWPORT_HEIGHT,
        };
        let size = size.round().clamp(pane.minimum(), available.min(pane.maximum()).max(pane.minimum()));
        self.set_hidden(pane, false);
        match pane {
            Pane::Projects => {
                self.project_width = size;
                if !self.inspector_hidden && self.inspector_width + size > side_budget(width) {
                    self.inspector_width = sizes.inspector;
                }
            }
            Pane::Inspector => {
                self.inspector_width = size;
                if !self.project_hidden && self.project_width + size > side_budget(width) {
                    self.project_width = sizes.project;
                }
            }
            Pane::Graph => self.graph_fraction = size / dock_height(height).max(1.0),
        }
    }

    pub fn dragged(mut self, pane: Pane, start_size: f32, delta: f32, width: f32, height: f32) -> Self {
        if self.hidden(pane) {
            if delta >= REOPEN_DISTANCE {
                self.resize(pane, pane.minimum() + delta - REOPEN_DISTANCE, width, height);
            }
        } else if start_size + delta <= pane.minimum() - HIDE_DISTANCE {
            self.set_hidden(pane, true);
        } else if delta != 0.0 {
            self.resize(pane, start_size + delta, width, height);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DIVIDER, GRAPH_RAIL, MIN_VIEWPORT_HEIGHT, MIN_VIEWPORT_WIDTH, Pane, SIDE_RAIL, WORKSPACE_INSET,
        WorkspaceLayout,
    };

    #[test]
    fn snapping_hidden_preserves_the_last_open_width() {
        let original = WorkspaceLayout::default();
        let mut hidden = original.dragged(Pane::Inspector, 300.0, -145.0, 1600.0, 1000.0);
        assert_eq!(hidden.sizes(1600.0, 1000.0).inspector, SIDE_RAIL);
        assert!(hidden.dragged(Pane::Inspector, SIDE_RAIL, 14.0, 1600.0, 1000.0).hidden(Pane::Inspector));
        assert!(!hidden.dragged(Pane::Inspector, SIDE_RAIL, 70.0, 1600.0, 1000.0).hidden(Pane::Inspector));
        hidden.reset_size(Pane::Inspector);
        assert_eq!(hidden, original);
    }

    #[test]
    fn viewport_keeps_room_and_small_windows_preserve_preferences() {
        let mut layout = WorkspaceLayout::default();
        layout.resize(Pane::Projects, 800.0, 1600.0, 1000.0);
        layout.resize(Pane::Inspector, 1000.0, 1600.0, 1000.0);
        let small = layout.sizes(760.0, 480.0);
        assert!(760.0 - (WORKSPACE_INSET + DIVIDER) * 2.0 - small.project - small.inspector
            >= MIN_VIEWPORT_WIDTH - 0.01);
        layout.resize(Pane::Graph, 480.0, 760.0, 480.0);
        let small = layout.sizes(760.0, 480.0);
        assert!(480.0 - WORKSPACE_INSET * 2.0 - DIVIDER - small.graph >= MIN_VIEWPORT_HEIGHT - 0.01);
        let big = layout.sizes(1600.0, 1000.0);
        assert_eq!(big.project, 480.0);
        layout.toggle(Pane::Graph);
        assert_eq!(layout.sizes(1600.0, 1000.0).graph, GRAPH_RAIL);
        layout.toggle(Pane::Graph);
        assert_eq!(layout.sizes(1600.0, 1000.0).graph, big.graph);
    }

    #[test]
    fn workspace_json_round_trips_and_missing_fields_get_defaults() {
        let layout: WorkspaceLayout = serde_json::from_str(r#"{"inspector_hidden":true}"#).unwrap();
        assert!(layout.hidden(Pane::Inspector));
        assert_eq!(layout.sizes(1600.0, 1000.0).project, 220.0);
        let saved = serde_json::to_string(&layout).unwrap();
        assert_eq!(serde_json::from_str::<WorkspaceLayout>(&saved).unwrap(), layout);
    }
}
