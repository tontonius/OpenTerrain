//! The Map pane: a top-down 2D map of the world for drawing the shapes of
//! the selected Polygons node, plus its layer list in the inspector.
//!
//! Interaction follows vector editors such as Figma:
//! - **Select (V):** click a shape to select it, drag to move it. Its
//!   corners appear: drag them (Shift-click or a marquee for several),
//!   press on an edge to add a corner there, Delete removes corners or the
//!   shape. Arrows nudge (Shift: ×10), ⌘D duplicates, ⌘A selects all corners.
//! - **Pen (P):** click to place corners, click the first corner, double-
//!   click or press Enter to close the shape; Backspace removes the last
//!   corner, Esc closes it (or cancels under three corners). Shift snaps to
//!   45°.
//! - **Navigation:** trackpad scroll or Space-drag or middle-drag pans;
//!   pinch, ⌘/Ctrl-scroll or the mouse wheel zooms; ⇧1 fits the world.
//!
//! The map keeps a working copy of the polygons and reports each edit with
//! [`MapEvent`]; the editor stores it in the project and pushes the stored
//! value back with [`MapView::sync`] after undo or a new selection.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::component::{Disableable as _, Sizable as _};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::*;
use terrain_core::params::{MAX_POLYGON_POINTS, MAX_POLYGONS};
use terrain_core::{ParamValue, Polygon, Polygons, Value, World};

use crate::number_field::{NumberEdit, NumberField, NumberRange};
use crate::polygon_edit::{self as geo, Hit, Pt, View};
use crate::ui;

/// Selection colour, as in vector editors.
const BLUE: u32 = 0x0d99ff;
/// Longest side of the terrain picture under the shapes.
const BACKDROP_RES: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    Select,
    Pen,
}

pub enum MapEvent {
    /// A drag began: what follows until [`MapEvent::GestureEnded`] is one
    /// undo step with this name.
    GestureStarted(&'static str),
    /// The polygons (setting `key`) changed; `released` = the edit is
    /// finished, evaluate at full resolution.
    Changed { key: String, value: ParamValue, released: bool },
    GestureEnded,
    /// Bring the Map tab to the front.
    Show,
}

enum Gesture {
    Pan { last: Pt },
    /// Corners of one polygon follow the pointer (all of them to move the
    /// whole shape).
    Move { poly: usize, start_q: Pt, start_w: Pt, originals: Vec<(usize, Pt)>, label: &'static str, started: bool },
    Marquee { start: Pt, now: Pt, additive: bool },
}

pub struct MapView {
    focus: FocusHandle,
    /// The Polygons node edited and its setting's key; `None` when the
    /// selected node has no polygons.
    target: Option<(String, String)>,
    polygons: Vec<Polygon>,
    world: [f64; 2],
    /// `None` until the user pans or zooms: fit the world to the canvas.
    view: Option<View>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    tool: Tool,
    active: Option<usize>,
    vertices: BTreeSet<usize>,
    hover: Hit,
    /// Pointer in canvas pixels, while over the map.
    pointer: Option<Pt>,
    gesture: Option<Gesture>,
    /// Corners placed with the pen so far (world metres).
    pen: Vec<Pt>,
    space: bool,
    shift: bool,
    backdrop: Option<(u64, Arc<Image>)>,
    height_field: Option<(usize, Entity<NumberField>)>,
    rename: Option<(usize, Entity<InputState>)>,
}

impl EventEmitter<MapEvent> for MapView {}

impl Focusable for MapView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl MapView {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self {
            focus: cx.focus_handle(),
            target: None,
            polygons: Vec::new(),
            world: [8192.0, 8192.0],
            view: None,
            bounds: Rc::default(),
            tool: Tool::Select,
            active: None,
            vertices: BTreeSet::new(),
            hover: Hit::None,
            pointer: None,
            gesture: None,
            pen: Vec::new(),
            space: false,
            shift: false,
            backdrop: None,
            height_field: None,
            rename: None,
        }
    }

    // ---- state from the editor ------------------------------------------

    /// Show the polygons the project holds for `target` (node, setting key,
    /// stored value), or none. Ignored mid-edit, where the map's own copy is
    /// newer.
    pub fn sync(&mut self, target: Option<(String, String, ParamValue)>, world: [f64; 2], cx: &mut Context<Self>) {
        if matches!(self.gesture, Some(Gesture::Move { .. })) {
            return;
        }
        if world != self.world {
            self.world = world;
            self.view = None;
        }
        match target {
            None => {
                if self.target.take().is_some() {
                    self.polygons.clear();
                    self.pen.clear();
                    self.deselect();
                }
            }
            Some((node, key, value)) => {
                let polygons = Polygons::parse(&value).map(|p| p.0).unwrap_or_default();
                if self.target.as_ref().map(|(n, _)| n) != Some(&node) {
                    self.pen.clear();
                    self.deselect();
                }
                self.target = Some((node, key));
                if polygons != self.polygons {
                    self.polygons = polygons;
                    if self.active.is_some_and(|a| a >= self.polygons.len()) {
                        self.deselect();
                    }
                    if let Some(a) = self.active {
                        let n = self.polygons[a].points.len();
                        self.vertices.retain(|&i| i < n);
                    }
                }
            }
        }
        self.sync_fields(cx);
        cx.notify();
    }

    /// The terrain under the shapes; results older than the one shown are
    /// dropped (they finish out of order).
    pub fn set_backdrop(&mut self, generation: u64, image: Arc<Image>, cx: &mut Context<Self>) {
        if self.backdrop.as_ref().is_none_or(|(g, _)| *g < generation) {
            self.backdrop = Some((generation, image));
            cx.notify();
        }
    }

    // ---- helpers -------------------------------------------------------

    fn canvas(&self) -> [f64; 2] {
        let b = self.bounds.get();
        [f64::from(f32::from(b.size.width)), f64::from(f32::from(b.size.height))]
    }

    fn current_view(&self) -> View {
        self.view.unwrap_or_else(|| View::fit(self.world, self.canvas()))
    }

    fn zoom_limits(&self) -> [f64; 2] {
        [View::fit(self.world, self.canvas()).scale / 8.0, 20.0]
    }

    fn local(&self, p: Point<Pixels>) -> Pt {
        let o = self.bounds.get().origin;
        [f64::from(f32::from(p.x - o.x)), f64::from(f32::from(p.y - o.y))]
    }

    fn value(&self) -> ParamValue {
        Polygons(self.polygons.clone()).to_value()
    }

    fn changed(&mut self, released: bool, cx: &mut Context<Self>) {
        if let Some((_, key)) = &self.target {
            cx.emit(MapEvent::Changed { key: key.clone(), value: self.value(), released });
        }
        cx.notify();
    }

    fn deselect(&mut self) {
        self.active = None;
        self.vertices.clear();
        self.rename = None;
    }

    fn select(&mut self, poly: Option<usize>, cx: &mut Context<Self>) {
        if self.active != poly {
            self.active = poly;
            self.vertices.clear();
            self.rename = None;
            self.sync_fields(cx);
        }
        cx.notify();
    }

    /// Keep the height field showing the active polygon.
    fn sync_fields(&mut self, cx: &mut Context<Self>) {
        let Some(a) = self.active.filter(|&a| a < self.polygons.len()) else {
            self.height_field = None;
            return;
        };
        let height = self.polygons[a].height_m;
        let current = self.height_field.as_ref().filter(|(i, f)| *i == a && f.read(cx).value() == height);
        if current.is_some() {
            return;
        }
        let field = cx.new(|cx| {
            NumberField::new("Height", "m", NumberRange::new(-10_000.0, 20_000.0, 1.0), height, 500.0, cx)
        });
        cx.subscribe(&field, move |this: &mut Self, _, e: &NumberEdit, cx| {
            let Some(p) = this.polygons.get_mut(a) else { return };
            if e.starts_scrub {
                cx.emit(MapEvent::GestureStarted("Change polygon height"));
            }
            p.height_m = e.value;
            this.changed(e.released, cx);
            if e.released {
                cx.emit(MapEvent::GestureEnded);
            }
        })
        .detach();
        self.height_field = Some((a, field));
    }

    fn set_tool(&mut self, tool: Tool, cx: &mut Context<Self>) {
        if tool == Tool::Pen && self.target.is_none() {
            return;
        }
        if self.tool != tool {
            self.tool = tool;
            self.pen.clear();
            self.hover = Hit::None;
        }
        cx.notify();
    }

    fn fit(&mut self, cx: &mut Context<Self>) {
        self.view = None;
        cx.notify();
    }

    // ---- edits ---------------------------------------------------------

    fn close_pen(&mut self, cx: &mut Context<Self>) {
        if self.pen.len() < 3 || self.polygons.len() >= MAX_POLYGONS {
            return;
        }
        let height = self
            .active
            .and_then(|a| self.polygons.get(a))
            .or(self.polygons.last())
            .map_or(500.0, |p| p.height_m);
        let name = geo::next_name(&self.polygons);
        self.polygons.push(Polygon { name, height_m: height, points: std::mem::take(&mut self.pen) });
        self.tool = Tool::Select;
        self.select(Some(self.polygons.len() - 1), cx);
        self.changed(true, cx);
    }

    fn delete_selection(&mut self, cx: &mut Context<Self>) {
        let Some(a) = self.active else { return };
        if self.vertices.is_empty() {
            self.polygons.remove(a);
            self.select(None, cx);
        } else {
            let removed = geo::remove_vertices(&mut self.polygons, a, &self.vertices);
            self.vertices.clear();
            if removed {
                self.select(None, cx);
            }
        }
        self.changed(true, cx);
    }

    fn nudge(&mut self, d: Pt, cx: &mut Context<Self>) {
        let Some(a) = self.active else { return };
        let scale = self.current_view().scale;
        let d = [d[0] / scale, d[1] / scale];
        let all: Vec<usize> = (0..self.polygons[a].points.len()).collect();
        let which: Vec<usize> = if self.vertices.is_empty() { all } else { self.vertices.iter().copied().collect() };
        for i in which {
            let p = &mut self.polygons[a].points[i];
            *p = [p[0] + d[0], p[1] + d[1]];
        }
        self.changed(true, cx);
    }

    fn duplicate(&mut self, cx: &mut Context<Self>) {
        let Some(a) = self.active else { return };
        if self.polygons.len() >= MAX_POLYGONS {
            return;
        }
        let offset = 24.0 / self.current_view().scale;
        let mut copy = self.polygons[a].clone();
        copy.name = format!("{} copy", copy.name);
        for p in &mut copy.points {
            *p = [p[0] + offset, p[1] - offset];
        }
        self.polygons.push(copy);
        self.select(Some(self.polygons.len() - 1), cx);
        self.changed(true, cx);
    }

    // ---- pointer -------------------------------------------------------

    fn begin_move(&mut self, poly: usize, q: Pt, label: &'static str, started: bool) {
        let w = self.current_view().to_world(q, self.canvas());
        let points = &self.polygons[poly].points;
        let originals = if label == "Move polygon" {
            points.iter().copied().enumerate().collect()
        } else {
            self.vertices.iter().map(|&i| (i, points[i])).collect()
        };
        self.gesture = Some(Gesture::Move { poly, start_q: q, start_w: w, originals, label, started });
    }

    fn on_down(&mut self, e: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.focus.focus(window, cx);
        self.rename = None;
        let q = self.local(e.position);
        self.shift = e.modifiers.shift;
        if self.space || self.target.is_none() {
            self.gesture = Some(Gesture::Pan { last: q });
            cx.notify();
            return;
        }
        let (view, canvas) = (self.current_view(), self.canvas());
        match self.tool {
            Tool::Pen => {
                let near = |p: Option<&Pt>| {
                    p.is_some_and(|&p| {
                        let s = view.to_screen(p, canvas);
                        (s[0] - q[0]).hypot(s[1] - q[1]) <= geo::VERTEX_PX
                    })
                };
                // A double-click on the corner just placed: its first click
                // placed it. Quick clicks elsewhere are new corners.
                let double = e.click_count >= 2 && near(self.pen.last());
                if self.pen.len() >= 3 && (near(self.pen.first()) || double) {
                    self.close_pen(cx);
                    return;
                }
                if double {
                    return;
                }
                let mut w = view.to_world(q, canvas);
                if e.modifiers.shift
                    && let Some(&last) = self.pen.last()
                {
                    w = geo::snap45(last, w);
                }
                if self.pen.len() < MAX_POLYGON_POINTS {
                    self.pen.push(w);
                }
                cx.notify();
            }
            Tool::Select => match geo::hit(&self.polygons, self.active, &view, canvas, q) {
                Hit::Vertex { poly, index } => {
                    if e.modifiers.shift {
                        if !self.vertices.remove(&index) {
                            self.vertices.insert(index);
                        }
                    } else if !self.vertices.contains(&index) {
                        self.vertices = BTreeSet::from([index]);
                    }
                    if !self.vertices.is_empty() {
                        self.begin_move(poly, q, "Move corners", false);
                    }
                    cx.notify();
                }
                Hit::Edge { poly, index, at } => {
                    if self.polygons[poly].points.len() >= MAX_POLYGON_POINTS {
                        return;
                    }
                    self.polygons[poly].points.insert(index + 1, at);
                    self.vertices = BTreeSet::from([index + 1]);
                    cx.emit(MapEvent::GestureStarted("Add corner"));
                    self.begin_move(poly, q, "Add corner", true);
                    self.changed(false, cx);
                }
                Hit::Body(poly) => {
                    if self.active != Some(poly) {
                        self.select(Some(poly), cx);
                    } else if !e.modifiers.shift {
                        self.vertices.clear();
                    }
                    self.begin_move(poly, q, "Move polygon", false);
                    cx.notify();
                }
                Hit::None => {
                    self.gesture = Some(Gesture::Marquee { start: q, now: q, additive: e.modifiers.shift });
                    cx.notify();
                }
            },
        }
    }

    fn on_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        let q = self.local(e.position);
        self.pointer = Some(q);
        self.shift = e.modifiers.shift;
        if self.gesture.is_some() && e.pressed_button.is_none() {
            self.on_up(cx);
        }
        let (view, canvas) = (self.current_view(), self.canvas());
        match self.gesture.take() {
            Some(Gesture::Pan { last }) => {
                let mut view = view;
                view.pan([q[0] - last[0], q[1] - last[1]]);
                self.view = Some(view);
                self.gesture = Some(Gesture::Pan { last: q });
                cx.notify();
            }
            Some(Gesture::Move { poly, start_q, start_w, originals, label, mut started }) => {
                if !started && (q[0] - start_q[0]).hypot(q[1] - start_q[1]) >= 3.0 {
                    started = true;
                    cx.emit(MapEvent::GestureStarted(label));
                }
                if started && poly < self.polygons.len() {
                    let w = view.to_world(q, canvas);
                    let mut d = [w[0] - start_w[0], w[1] - start_w[1]];
                    if e.modifiers.shift {
                        d = geo::axis_lock(d);
                    }
                    for &(i, p) in &originals {
                        self.polygons[poly].points[i] = [p[0] + d[0], p[1] + d[1]];
                    }
                    self.changed(false, cx);
                }
                self.gesture = Some(Gesture::Move { poly, start_q, start_w, originals, label, started });
            }
            Some(Gesture::Marquee { start, additive, .. }) => {
                self.gesture = Some(Gesture::Marquee { start, now: q, additive });
                cx.notify();
            }
            None => {
                let hover = if self.tool == Tool::Select && self.target.is_some() && !self.space {
                    geo::hit(&self.polygons, self.active, &view, canvas, q)
                } else {
                    Hit::None
                };
                if hover != self.hover || (self.tool == Tool::Pen && !self.pen.is_empty()) {
                    self.hover = hover;
                    cx.notify();
                }
            }
        }
    }

    fn on_up(&mut self, cx: &mut Context<Self>) {
        match self.gesture.take() {
            Some(Gesture::Move { started: true, .. }) => {
                self.changed(true, cx);
                cx.emit(MapEvent::GestureEnded);
            }
            Some(Gesture::Marquee { start, now, additive }) => {
                if (now[0] - start[0]).hypot(now[1] - start[1]) < 3.0 {
                    if !additive {
                        self.select(None, cx);
                    }
                } else {
                    let (view, canvas) = (self.current_view(), self.canvas());
                    let target = self.active.or_else(|| {
                        (0..self.polygons.len())
                            .rev()
                            .find(|&i| !geo::in_rect(&self.polygons[i].points, &view, canvas, start, now).is_empty())
                    });
                    if let Some(a) = target {
                        let inside = geo::in_rect(&self.polygons[a].points, &view, canvas, start, now);
                        self.select(Some(a), cx);
                        if additive {
                            self.vertices.extend(inside);
                        } else {
                            self.vertices = inside;
                        }
                    }
                }
            }
            _ => {}
        }
        cx.notify();
    }

    fn on_scroll(&mut self, e: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        let q = self.local(e.position);
        let (mut view, canvas, limits) = (self.current_view(), self.canvas(), self.zoom_limits());
        let zoom = e.modifiers.platform || e.modifiers.control;
        match e.delta {
            ScrollDelta::Pixels(d) if !zoom => view.pan([f64::from(f32::from(d.x)), f64::from(f32::from(d.y))]),
            ScrollDelta::Pixels(d) => view.zoom_around(q, canvas, (-f64::from(f32::from(d.y)) * 0.01).exp(), limits),
            ScrollDelta::Lines(l) => view.zoom_around(q, canvas, (-f64::from(l.y) * 0.15).exp(), limits),
        }
        self.view = Some(view);
        cx.stop_propagation();
        window.prevent_default();
        cx.notify();
    }

    fn on_pinch(&mut self, e: &PinchEvent, cx: &mut Context<Self>) {
        let q = self.local(e.position);
        let (mut view, canvas, limits) = (self.current_view(), self.canvas(), self.zoom_limits());
        view.zoom_around(q, canvas, f64::from(e.delta).exp(), limits);
        self.view = Some(view);
        cx.stop_propagation();
        cx.notify();
    }

    // ---- keyboard ------------------------------------------------------

    fn on_key_down(&mut self, e: &KeyDownEvent, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        let m = k.modifiers;
        let cmd = m.platform || m.control;
        self.shift = m.shift;
        let step = if m.shift { 10.0 } else { 1.0 };
        match (k.key.as_str(), cmd) {
            ("space", false) => {
                self.space = true;
                cx.notify();
            }
            ("v", false) => self.set_tool(Tool::Select, cx),
            ("p", false) => self.set_tool(Tool::Pen, cx),
            // ⇧1 arrives as "1" with Shift or as "!" (keyboard layouts differ).
            ("!", false) => self.fit(cx),
            ("1", false) if m.shift => self.fit(cx),
            ("enter", false) if self.tool == Tool::Pen => self.close_pen(cx),
            ("escape", false) => match self.tool {
                Tool::Pen if self.pen.len() >= 3 => self.close_pen(cx),
                Tool::Pen if !self.pen.is_empty() => {
                    self.pen.clear();
                    cx.notify();
                }
                Tool::Pen => self.set_tool(Tool::Select, cx),
                Tool::Select if !self.vertices.is_empty() => {
                    self.vertices.clear();
                    cx.notify();
                }
                Tool::Select => self.select(None, cx),
            },
            ("backspace" | "delete", false) => match self.tool {
                Tool::Pen => {
                    self.pen.pop();
                    cx.notify();
                }
                Tool::Select => self.delete_selection(cx),
            },
            ("left", false) => self.nudge([-step, 0.0], cx),
            ("right", false) => self.nudge([step, 0.0], cx),
            ("up", false) => self.nudge([0.0, step], cx),
            ("down", false) => self.nudge([0.0, -step], cx),
            ("d", true) => self.duplicate(cx),
            ("a", true) if self.active.is_some() => {
                let n = self.active.map_or(0, |a| self.polygons[a].points.len());
                self.vertices = (0..n).collect();
                cx.notify();
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    fn on_key_up(&mut self, e: &KeyUpEvent, cx: &mut Context<Self>) {
        self.shift = e.keystroke.modifiers.shift;
        if e.keystroke.key == "space" {
            self.space = false;
            cx.notify();
        }
    }

    // ---- rendering -----------------------------------------------------

    fn cursor(&self) -> CursorStyle {
        if matches!(self.gesture, Some(Gesture::Pan { .. })) {
            return CursorStyle::ClosedHand;
        }
        if self.space {
            return CursorStyle::OpenHand;
        }
        if self.target.is_none() {
            return CursorStyle::Arrow;
        }
        match (self.tool, self.hover) {
            (Tool::Pen, _) => CursorStyle::Crosshair,
            (_, Hit::Vertex { .. }) => CursorStyle::PointingHand,
            (_, Hit::Edge { .. }) => CursorStyle::Crosshair,
            _ => CursorStyle::Arrow,
        }
    }

    fn hint(&self) -> Option<&'static str> {
        if self.target.is_none() {
            return Some("Select a Polygons node in the graph to draw shapes");
        }
        match self.tool {
            Tool::Pen if self.pen.len() >= 3 => Some("Click the first corner or press Enter to close · Backspace undoes a corner"),
            Tool::Pen if !self.pen.is_empty() => Some("Click to add corners · Shift snaps to 45° · Esc cancels"),
            Tool::Pen => Some("Click on the map to place the first corner"),
            Tool::Select if self.polygons.is_empty() => Some("Press P (or pick the pen) to draw a shape"),
            Tool::Select if self.active.is_some() && self.vertices.is_empty() => {
                Some("Drag to move · drag corners · press on an edge to add a corner · Delete removes")
            }
            Tool::Select => None,
        }
    }

    fn tool_button(&self, tool: Tool, icon: IconName, tip: &'static str, cx: &mut Context<Self>) -> impl IntoElement {
        let on = self.tool == tool;
        ui::choice(
            ui::button(SharedString::from(tip))
                .ghost()
                .icon(icon)
                .accessibility_label(tip)
                .tooltip(tip)
                .disabled(tool == Tool::Pen && self.target.is_none())
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.set_tool(tool, cx);
                    this.focus.focus(window, cx);
                })),
            on,
        )
    }

    fn toolbar(&self, p: ui::Palette, cx: &mut Context<Self>) -> impl IntoElement {
        div().absolute().bottom(px(12.0)).left_0().right_0().flex().justify_center().child(
            div()
                .occlude()
                .flex()
                .items_center()
                .gap_0p5()
                .p_1()
                .rounded_lg()
                .bg(rgb(p.popup))
                .border_1()
                .border_color(rgb(p.popup_border))
                .shadow_md()
                .child(self.tool_button(Tool::Select, IconName::MousePointer2, "Select (V)", cx))
                .child(self.tool_button(Tool::Pen, IconName::PenTool, "Pen (P)", cx))
                .child(div().w(px(1.0)).h(px(16.0)).mx_1().bg(rgb(p.border)))
                .child(
                    ui::button("map-fit")
                        .ghost()
                        .icon(IconName::Scan)
                        .accessibility_label("Zoom to fit")
                        .tooltip("Zoom to fit (⇧1)")
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.fit(cx);
                            this.focus.focus(window, cx);
                        })),
                ),
        )
    }

    /// A scale bar about 100 px long with a round length.
    fn scale_bar(&self, view: &View, p: ui::Palette) -> impl IntoElement {
        let target = 100.0 / view.scale;
        let pow = 10f64.powf(target.log10().floor());
        let metres = [1.0, 2.0, 5.0, 10.0].iter().map(|k| k * pow).rfind(|m| *m <= target).unwrap_or(pow);
        let label = if metres >= 1000.0 { format!("{} km", metres / 1000.0) } else { format!("{metres} m") };
        div()
            .absolute()
            .left(px(12.0))
            .bottom(px(16.0))
            .flex()
            .flex_col()
            .gap_0p5()
            .text_xs()
            .text_color(rgb(p.muted))
            .child(label)
            .child(
                div()
                    .w(px((metres * view.scale) as f32))
                    .h(px(4.0))
                    .border_l_1()
                    .border_r_1()
                    .border_b_1()
                    .border_color(rgb(p.muted)),
            )
    }

    /// Name and height at each shape's centre: the selected one first, then
    /// any that fit without overlapping a label already placed.
    fn labels(&self, view: &View, canvas: [f64; 2]) -> Vec<AnyElement> {
        let mut order: Vec<usize> = (0..self.polygons.len()).collect();
        order.sort_by_key(|&i| (self.active != Some(i), std::cmp::Reverse(i)));
        let mut placed: Vec<[f64; 4]> = Vec::new();
        let mut labels = Vec::new();
        for i in order {
            let poly = &self.polygons[i];
            let xs = poly.points.iter().map(|p| view.to_screen(*p, canvas)[0]);
            let (lo, hi) = xs.fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            if hi - lo < 70.0 {
                continue;
            }
            let text = format!("{} · {}", poly.name, geo::format_height(poly.height_m));
            let c = view.to_screen(geo::centroid(&poly.points), canvas);
            // Roughly the pill's size, to keep labels apart.
            let half_w = text.chars().count() as f64 * 3.3 + 8.0;
            let rect = [c[0] - half_w, c[1] - 10.0, c[0] + half_w, c[1] + 10.0];
            if placed.iter().any(|r| rect[0] < r[2] && r[0] < rect[2] && rect[1] < r[3] && r[1] < rect[3]) {
                continue;
            }
            placed.push(rect);
            let active = self.active == Some(i);
            labels.push(
                div()
                    .absolute()
                    .left(px(c[0] as f32 - 100.0))
                    .top(px(c[1] as f32 - 10.0))
                    .w(px(200.0))
                    .flex()
                    .justify_center()
                    .child(
                        div()
                            .px_1p5()
                            .py_0p5()
                            .rounded_md()
                            .text_xs()
                            .whitespace_nowrap()
                            .bg(if active { rgb(BLUE) } else { rgba(0x000000a0) })
                            .text_color(rgb(0xffffff))
                            .child(text),
                    )
                    .into_any_element(),
            );
        }
        labels
    }

    // ---- inspector -----------------------------------------------------

    fn start_rename(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        let name = self.polygons[i].name.clone();
        let input = cx.new(|cx| InputState::new(window, cx).default_value(name));
        cx.subscribe_in(&input, window, move |this, input, event, _, cx| {
            if this.rename.as_ref().map(|(_, e)| e) != Some(input) {
                return;
            }
            match event {
                InputEvent::PressEnter { .. } | InputEvent::Blur => {
                    let name = input.read(cx).value().trim().to_string();
                    this.rename = None;
                    if let Some(p) = this.polygons.get_mut(i)
                        && !name.is_empty()
                        && p.name != name
                    {
                        p.name = name;
                        this.changed(true, cx);
                    }
                    cx.notify();
                }
                _ => {}
            }
        })
        .detach();
        // Focus once the click is over: the dock focuses its panel on mouse
        // down, after this handler.
        let field = input.clone();
        window.defer(cx, move |window, cx| {
            field.update(cx, |input, cx| {
                input.focus(window, cx);
                input.select_all(window, cx);
            });
        });
        self.rename = Some((i, input));
        cx.notify();
    }

    /// The polygons' layer list and the selected one's height, for the
    /// inspector.
    pub fn render_inspector(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let p = ui::palette(cx);
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .child(div().text_sm().child("Polygons"))
            .child(
                ui::button("polygons-draw")
                    .icon(IconName::PenTool)
                    .label("Draw")
                    .tooltip("Draw a polygon on the map (P)")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.select(None, cx);
                        this.set_tool(Tool::Pen, cx);
                        this.focus.focus(window, cx);
                        cx.emit(MapEvent::Show);
                    })),
            );
        let mut list = div().flex().flex_col().gap_px().rounded_md().border_1().border_color(rgb(p.border)).p_0p5();
        if self.polygons.is_empty() {
            list = list.child(
                div().px_2().py_1p5().text_xs().text_color(rgb(p.muted)).child("No polygons yet. Press Draw, then click on the map."),
            );
        }
        for (i, poly) in self.polygons.iter().enumerate() {
            let active = self.active == Some(i);
            let name: AnyElement = match &self.rename {
                Some((r, input)) if *r == i => {
                    Input::new(input).appearance(false).xsmall().w_full().aria_label("Polygon name").into_any_element()
                }
                _ => div().flex_1().min_w_0().truncate().child(poly.name.clone()).into_any_element(),
            };
            list = list.child(
                div()
                    .id(("polygon-row", i))
                    .flex()
                    .items_center()
                    .gap_2()
                    .h(px(26.0))
                    .px_2()
                    .rounded_sm()
                    .text_sm()
                    .when(active, |row| row.bg(rgb(p.selected)).text_color(rgb(p.text)))
                    .when(!active, |row| row.hover(|row| row.bg(rgb(p.hover))))
                    .child(
                        div()
                            .size(px(8.0))
                            .rounded_sm()
                            .border_1()
                            .border_color(rgb(if active { BLUE } else { p.muted })),
                    )
                    .child(div().flex_1().min_w_0().child(name))
                    .child(div().text_xs().text_color(rgb(p.muted)).child(geo::format_height(poly.height_m)))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                            if this.rename.as_ref().is_some_and(|(r, _)| *r == i) {
                                return;
                            }
                            this.select(Some(i), cx);
                            if e.click_count >= 2 {
                                this.start_rename(i, window, cx);
                            }
                        }),
                    ),
            );
        }
        let selected = self.height_field.clone().map(|(_, field)| {
            div()
                .flex()
                .flex_col()
                .gap_1p5()
                .child(field)
                .child(
                    div()
                        .flex()
                        .gap_1()
                        .child(ui::button("polygon-show").label("Show on map").on_click(cx.listener(
                            |this, _, window, cx| {
                                this.set_tool(Tool::Select, cx);
                                this.focus.focus(window, cx);
                                cx.emit(MapEvent::Show);
                            },
                        )))
                        .child(ui::button("polygon-delete").label("Delete").on_click(cx.listener(
                            |this, _, _, cx| {
                                this.vertices.clear();
                                this.delete_selection(cx);
                            },
                        ))),
                )
        });
        div()
            .flex()
            .flex_col()
            .gap_1p5()
            .child(header)
            .child(list)
            .child(div().text_xs().text_color(rgb(p.muted)).child("Double-click a name to rename it."))
            .children(selected)
            .into_any_element()
    }
}

impl Render for MapView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let canvas_size = self.canvas();
        if canvas_size[0] <= 1.0 {
            // The canvas has not been laid out yet: lay it out, then draw.
            window.request_animation_frame();
        }
        let view = self.current_view();
        let world = self.world;
        let bounds = self.bounds.clone();

        let backdrop = self.backdrop.as_ref().map(|(_, image)| {
            let tl = view.to_screen([-world[0] / 2.0, world[1] / 2.0], canvas_size);
            let br = view.to_screen([world[0] / 2.0, -world[1] / 2.0], canvas_size);
            img(image.clone())
                .absolute()
                .left(px(tl[0] as f32))
                .top(px(tl[1] as f32))
                .w(px((br[0] - tl[0]) as f32))
                .h(px((br[1] - tl[1]) as f32))
        });

        let polygons = self.polygons.clone();
        let (active, vertices, hover, tool) = (self.active, self.vertices.clone(), self.hover, self.tool);
        let pen = self.pen.clone();
        let pointer = self.pointer.filter(|_| self.gesture.is_none());
        let shift = self.shift;
        let marquee = match &self.gesture {
            Some(Gesture::Marquee { start, now, .. }) => Some((*start, *now)),
            _ => None,
        };
        let fitted = self.view.is_none();
        let paint = canvas(
            move |b, window, _| {
                if bounds.get() != b {
                    bounds.set(b);
                    window.request_animation_frame();
                }
            },
            move |b, _, window, _| {
                let dims = [f64::from(f32::from(b.size.width)), f64::from(f32::from(b.size.height))];
                let view = if fitted { View::fit(world, dims) } else { view };
                let at = |s: Pt| point(b.origin.x + px(s[0] as f32), b.origin.y + px(s[1] as f32));
                let screen = |w: Pt| at(view.to_screen(w, dims));
                let stroke = |pts: &[Pt], close: bool, width: f32, colour: Hsla, window: &mut Window| {
                    let mut path = PathBuilder::stroke(px(width));
                    for (i, w) in pts.iter().enumerate() {
                        if i == 0 { path.move_to(screen(*w)) } else { path.line_to(screen(*w)) }
                    }
                    if close && let Some(first) = pts.first() {
                        path.line_to(screen(*first));
                    }
                    if let Ok(path) = path.build() {
                        window.paint_path(path, colour);
                    }
                };
                let dot = |c: Point<Pixels>, r: f32, fill: Hsla, border: Hsla, window: &mut Window| {
                    let r = px(r);
                    window.paint_quad(quad(
                        Bounds::new(point(c.x - r, c.y - r), size(r * 2.0, r * 2.0)),
                        r,
                        fill,
                        px(1.5),
                        border,
                        BorderStyle::default(),
                    ));
                };
                let blue: Hsla = rgb(BLUE).into();
                let white: Hsla = rgb(0xffffff).into();

                // The world's edge.
                let tl = screen([-world[0] / 2.0, world[1] / 2.0]);
                let br = screen([world[0] / 2.0, -world[1] / 2.0]);
                window.paint_quad(quad(
                    Bounds::from_corners(tl, br),
                    px(0.0),
                    transparent_black(),
                    px(1.0),
                    rgba(0xffffff40),
                    BorderStyle::default(),
                ));

                for (i, poly) in polygons.iter().enumerate() {
                    let is_active = active == Some(i);
                    let hovered = matches!(hover, Hit::Body(h) if h == i);
                    let mut fill = PathBuilder::fill();
                    for (k, w) in poly.points.iter().enumerate() {
                        if k == 0 { fill.move_to(screen(*w)) } else { fill.line_to(screen(*w)) }
                    }
                    fill.close();
                    if let Ok(path) = fill.build() {
                        let colour = if is_active { rgba(0x0d99ff26) } else if hovered { rgba(0xffffff33) } else { rgba(0xffffff1f) };
                        window.paint_path(path, colour);
                    }
                    let (width, colour) = if is_active || hovered { (1.5, blue) } else { (1.0, rgba(0xffffffcc).into()) };
                    stroke(&poly.points, true, width, colour, window);
                }

                if let Some(a) = active.filter(|&a| a < polygons.len()) {
                    if let Hit::Edge { at, .. } = hover {
                        dot(screen(at), 3.5, rgba(0xffffffb0).into(), blue, window);
                    }
                    for (i, w) in polygons[a].points.iter().enumerate() {
                        let selected = vertices.contains(&i);
                        let hot = matches!(hover, Hit::Vertex { index, .. } if index == i);
                        let r = if hot { 5.0 } else { 4.0 };
                        dot(screen(*w), r, if selected { blue } else { white }, blue, window);
                    }
                }

                if tool == Tool::Pen && !pen.is_empty() {
                    stroke(&pen, false, 1.5, blue, window);
                    if let (Some(q), Some(&last)) = (pointer, pen.last()) {
                        let mut w = view.to_world(q, dims);
                        if shift {
                            w = geo::snap45(last, w);
                        }
                        stroke(&[last, w], false, 1.0, rgba(0x0d99ffaa).into(), window);
                    }
                    let near_first = pen.len() >= 3
                        && pointer.is_some_and(|q| {
                            let s = view.to_screen(pen[0], dims);
                            (s[0] - q[0]).hypot(s[1] - q[1]) <= geo::VERTEX_PX
                        });
                    for (i, w) in pen.iter().enumerate() {
                        let r = if i == 0 && near_first { 6.0 } else { 4.0 };
                        dot(screen(*w), r, white, blue, window);
                    }
                }

                if let Some((a, c)) = marquee {
                    window.paint_quad(quad(
                        Bounds::from_corners(at([a[0].min(c[0]), a[1].min(c[1])]), at([a[0].max(c[0]), a[1].max(c[1])])),
                        px(0.0),
                        rgba(0x0d99ff14),
                        px(1.0),
                        blue,
                        BorderStyle::default(),
                    ));
                }
            },
        )
        .absolute()
        .inset_0()
        .size_full();

        let labels = if canvas_size[0] > 1.0 { self.labels(&view, canvas_size) } else { Vec::new() };
        let hint = self.hint().map(|text| {
            div().absolute().top(px(12.0)).left_0().right_0().flex().justify_center().child(
                div()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .text_xs()
                    .bg(rgb(p.popup))
                    .border_1()
                    .border_color(rgb(p.popup_border))
                    .text_color(rgb(p.muted))
                    .child(text),
            )
        });
        let scale_bar = (canvas_size[0] > 1.0).then(|| self.scale_bar(&view, p));
        let toolbar = self.target.is_some().then(|| self.toolbar(p, cx));

        div()
            .id("polygon-map")
            .key_context("PolygonMap")
            .track_focus(&self.focus)
            .relative()
            .size_full()
            .overflow_hidden()
            .bg(rgb(p.canvas))
            .cursor(self.cursor())
            .children(backdrop)
            .child(paint)
            .children(labels)
            .children(hint)
            .children(scale_bar)
            .children(toolbar)
            .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, window, cx| this.on_down(e, window, cx)))
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(|this, e: &MouseDownEvent, window, cx| {
                    this.focus.focus(window, cx);
                    this.gesture = Some(Gesture::Pan { last: this.local(e.position) });
                    cx.notify();
                }),
            )
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| this.on_move(e, cx)))
            .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
            .on_mouse_up_out(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
            .on_mouse_up(MouseButton::Middle, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
            .on_mouse_up_out(MouseButton::Middle, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                if !*hovered {
                    this.pointer = None;
                    this.hover = Hit::None;
                    cx.notify();
                }
            }))
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.on_scroll(e, window, cx)))
            .on_pinch(cx.listener(|this, e: &PinchEvent, _, cx| this.on_pinch(e, cx)))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| this.on_key_down(e, cx)))
            .on_key_up(cx.listener(|this, e: &KeyUpEvent, _, cx| this.on_key_up(e, cx)))
    }
}

// ---- backdrop ---------------------------------------------------------------

/// A grey shaded relief of `heights` (row 0 = the south edge) for the map,
/// north up, at most [`BACKDROP_RES`] a side, as RGBA.
pub fn relief(heights: &[f32], width: usize, height: usize, world: [f64; 2]) -> Option<(usize, usize, Vec<u8>)> {
    if width < 2 || height < 2 || heights.len() < width * height {
        return None;
    }
    let step = (width.max(height) as f64 / BACKDROP_RES as f64).max(1.0);
    let (w, h) = (((width as f64) / step).round() as usize, ((height as f64) / step).round() as usize);
    let (w, h) = (w.max(2), h.max(2));
    let sample = |x: usize, y: usize| {
        let sx = ((x as f64 * (width - 1) as f64 / (w - 1) as f64).round() as usize).min(width - 1);
        let sy = ((y as f64 * (height - 1) as f64 / (h - 1) as f64).round() as usize).min(height - 1);
        heights[sy * width + sx]
    };
    let grid: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| sample(x, y)).collect();
    let (lo, hi) = grid.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let span = (hi - lo).max(1.0);
    let cell = [(world[0] / (w - 1) as f64) as f32, (world[1] / (h - 1) as f64) as f32];
    let at = |x: usize, y: usize| grid[y.min(h - 1) * w + x.min(w - 1)];
    // Light from the north-west, 45° up. Rows run south to north, so north
    // is +y here.
    let light = [-0.5f32, 0.5, std::f32::consts::FRAC_1_SQRT_2];
    let mut rgba = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        let y = h - 1 - row;
        for x in 0..w {
            let dx = (at(x + 1, y) - at(x.saturating_sub(1), y)) / (2.0 * cell[0]);
            let dy = (at(x, y + 1) - at(x, y.saturating_sub(1))) / (2.0 * cell[1]);
            let len = (dx * dx + dy * dy + 1.0).sqrt();
            let lambert = ((-dx * light[0] - dy * light[1] + light[2]) / len).max(0.0);
            let t = (at(x, y) - lo) / span;
            let v = ((0.28 + 0.32 * t) * (0.45 + 0.75 * lambert) * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
    }
    Some((w, h, rgba))
}

/// The terrain picture for the map, from an evaluated heightfield. Run it
/// off the main thread: a result on the GPU is read back first.
pub fn backdrop(value: &Value, world: &World) -> Option<Arc<Image>> {
    let (w, h, rgba) = match value {
        Value::Gpu(_, grid) => {
            let heights = grid.buffer.download().ok()?;
            relief(&heights, grid.spec.width as usize, grid.spec.height as usize, world.size_m)?
        }
        Value::Heightfield(grid) | Value::Mask(grid) => {
            relief(&grid.data, grid.spec.width as usize, grid.spec.height as usize, world.size_m)?
        }
        _ => return None,
    };
    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, w as u32, h as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().ok()?;
        writer.write_image_data(&rgba).ok()?;
    }
    Some(Arc::new(Image::from_bytes(ImageFormat::Png, png_bytes)))
}

#[cfg(test)]
mod tests {
    use super::relief;

    // `gpui_kit::*` brings GPUI's own `test` macro into scope.
    #[core::prelude::v1::test]
    fn relief_puts_north_at_the_top_and_shrinks_big_grids() {
        // Heights rise to the north (row index): the top row of the picture
        // is the highest ground, so the brightest.
        let (w, h) = (1024usize, 1024usize);
        let heights: Vec<f32> = (0..h).flat_map(|y| (0..w).map(move |_| y as f32)).collect();
        let (pw, ph, rgba) = relief(&heights, w, h, [8192.0, 8192.0]).unwrap();
        assert_eq!((pw, ph), (512, 512));
        let top = rgba[(pw / 2) * 4];
        let bottom = rgba[((ph - 1) * pw + pw / 2) * 4];
        assert!(top > bottom, "top {top} bottom {bottom}");
    }
}
