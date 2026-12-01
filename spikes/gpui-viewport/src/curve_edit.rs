//! Editors for curve and gradient parameters in the settings panel.
//!
//! Both are small GPUI views that emit [`EditEvent::Changed`] with the new
//! parameter value: continuously while dragging (`released: false`), and once
//! more when the gesture ends (`released: true`), like the numeric fields.
//!
//! - Curve: drag points; double-click empty space to add one, double-click
//!   (or right-click) a point to remove it. At least two points stay.
//! - Gradient: click a stop marker to select it, drag to move it,
//!   double-click the bar to add a stop; hue, saturation and brightness
//!   numeric fields edit the selected stop.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::*;
use terrain_core::{Curve, Gradient, ParamValue};

use crate::number_field::{NumberEdit, NumberField, NumberRange};

pub enum EditEvent {
    Changed { value: ParamValue, released: bool },
}

/// Pick radius around a point or stop, in pixels.
const PICK_PX: f32 = 9.0;

fn colour(rgb: [f64; 3]) -> Hsla {
    Rgba { r: rgb[0] as f32, g: rgb[1] as f32, b: rgb[2] as f32, a: 1.0 }.into()
}

// ---- curve ----------------------------------------------------------------

pub struct CurveEditor {
    points: Vec<[f64; 2]>,
    drag: Option<usize>,
    bounds: Rc<Cell<Bounds<Pixels>>>,
}

impl EventEmitter<EditEvent> for CurveEditor {}

impl CurveEditor {
    pub fn new(value: &ParamValue) -> Self {
        let points = Curve::parse(value)
            .map(|c| c.points().map(|(x, y)| [x, y]).collect())
            .unwrap_or_else(|_| vec![[0.0, 0.0], [1.0, 1.0]]);
        Self { points, drag: None, bounds: Rc::default() }
    }

    fn value(&self) -> ParamValue {
        ParamValue::Other(serde_json::Value::Array(
            self.points.iter().map(|p| serde_json::json!([p[0], p[1]])).collect(),
        ))
    }

    /// `p` in curve space (0..1, y up), unclamped.
    fn to_curve(&self, p: Point<Pixels>) -> [f64; 2] {
        let b = self.bounds.get();
        let x = (f32::from(p.x - b.origin.x) / f32::from(b.size.width).max(1.0)) as f64;
        let y = 1.0 - (f32::from(p.y - b.origin.y) / f32::from(b.size.height).max(1.0)) as f64;
        [x, y]
    }

    fn to_screen(b: Bounds<Pixels>, p: [f64; 2]) -> Point<Pixels> {
        point(
            b.origin.x + b.size.width * p[0] as f32,
            b.origin.y + b.size.height * (1.0 - p[1]) as f32,
        )
    }

    fn point_at(&self, p: Point<Pixels>) -> Option<usize> {
        let b = self.bounds.get();
        self.points
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let s = Self::to_screen(b, *q);
                let (dx, dy) = (f32::from(s.x - p.x), f32::from(s.y - p.y));
                (i, (dx * dx + dy * dy).sqrt())
            })
            .filter(|(_, d)| *d <= PICK_PX)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    fn emit(&mut self, released: bool, cx: &mut Context<Self>) {
        cx.emit(EditEvent::Changed { value: self.value(), released });
        cx.notify();
    }

    fn remove(&mut self, i: usize, cx: &mut Context<Self>) {
        if self.points.len() > 2 {
            self.points.remove(i);
            self.emit(true, cx);
        }
    }

    fn on_down(&mut self, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let hit = self.point_at(e.position);
        match (hit, e.click_count >= 2) {
            (Some(i), true) => self.remove(i, cx),
            (Some(i), false) => self.drag = Some(i),
            (None, true) => {
                let [x, _] = self.to_curve(e.position);
                let x = x.clamp(0.0, 1.0);
                let y = Curve::parse(&self.value()).map_or(x, |c| c.eval(x));
                let at = self.points.iter().position(|p| p[0] > x).unwrap_or(self.points.len());
                if self.points.iter().all(|p| (p[0] - x).abs() > 1e-3) && self.points.len() < 64 {
                    self.points.insert(at, [x, y]);
                    self.emit(true, cx);
                }
            }
            (None, false) => {}
        }
    }

    fn on_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(i) = self.drag else { return };
        if e.pressed_button != Some(MouseButton::Left) {
            self.drag = None;
            return;
        }
        let [x, y] = self.to_curve(e.position);
        // Stay between the neighbours so the order (and the drag) holds.
        let lo = if i == 0 { 0.0 } else { self.points[i - 1][0] + 0.005 };
        let hi = if i + 1 == self.points.len() { 1.0 } else { self.points[i + 1][0] - 0.005 };
        self.points[i] = [x.clamp(lo, hi.max(lo)), y.clamp(0.0, 1.0)];
        self.emit(false, cx);
    }

    fn on_up(&mut self, cx: &mut Context<Self>) {
        if self.drag.take().is_some() {
            self.emit(true, cx);
        }
    }
}

impl Render for CurveEditor {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = crate::ui::palette(cx);
        let bounds = self.bounds.clone();
        let points = self.points.clone();
        let curve = Curve::parse(&self.value()).ok();
        let drag = self.drag;
        div()
            .id("curve-editor")
            .h(px(160.0))
            .w_full()
            .rounded_md()
            .bg(rgb(palette.canvas))
            .border_1()
            .border_color(rgb(palette.border))
            .child(
                canvas(
                    move |b, _, _| bounds.set(b),
                    move |b, _, window, _| {
                        let grid: Hsla = rgb(palette.border).into();
                        for k in 1..4 {
                            let t = k as f32 / 4.0;
                            let x = b.origin.x + b.size.width * t;
                            let y = b.origin.y + b.size.height * t;
                            window.paint_quad(fill(Bounds::new(point(x, b.origin.y), size(px(1.0), b.size.height)), grid));
                            window.paint_quad(fill(Bounds::new(point(b.origin.x, y), size(b.size.width, px(1.0))), grid));
                        }
                        if let Some(curve) = &curve {
                            let mut path = PathBuilder::stroke(px(2.0));
                            const N: usize = 96;
                            for i in 0..=N {
                                let x = i as f64 / N as f64;
                                let p = Self::to_screen(b, [x, curve.eval(x)]);
                                if i == 0 { path.move_to(p) } else { path.line_to(p) }
                            }
                            if let Ok(path) = path.build() {
                                window.paint_path(path, rgb(palette.accent));
                            }
                        }
                        for (i, p) in points.iter().enumerate() {
                            let c = Self::to_screen(b, *p);
                            let r = px(if drag == Some(i) { 6.0 } else { 4.5 });
                            window.paint_quad(quad(
                                Bounds::new(point(c.x - r, c.y - r), size(r * 2.0, r * 2.0)),
                                r,
                                rgb(0xffffff),
                                px(1.5),
                                rgb(palette.accent),
                                BorderStyle::default(),
                            ));
                        }
                    },
                )
                .size_full(),
            )
            .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, _, cx| this.on_down(e, cx)))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    if let Some(i) = this.point_at(e.position) {
                        this.remove(i, cx);
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| this.on_move(e, cx)))
            .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
            .on_mouse_up_out(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)))
    }
}

// ---- gradient ---------------------------------------------------------------

/// Heights of the gradient bar and the stop markers below it.
const BAR_H: f32 = 26.0;
const MARKER_H: f32 = 14.0;

pub struct GradientEditor {
    stops: Vec<[f64; 4]>,
    /// Original HSV values, indexed alongside the stops.
    stop_defaults: Vec<[f64; 3]>,
    selected: usize,
    drag: bool,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    /// Hue, saturation, value of the selected stop.
    hsv: [Entity<NumberField>; 3],
}

impl EventEmitter<EditEvent> for GradientEditor {}

fn rgb_to_hsv([r, g, b]: [f64; 3]) -> [f64; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } * 60.0;
    let s = if max == 0.0 { 0.0 } else { d / max };
    [h, s, max]
}

fn hsv_to_rgb([h, s, v]: [f64; 3]) -> [f64; 3] {
    let c = v * s;
    let hp = (h.rem_euclid(360.0)) / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r + m, g + m, b + m]
}

impl GradientEditor {
    pub fn new(value: &ParamValue, cx: &mut Context<Self>) -> Self {
        let stops = Gradient::parse(value)
            .map(|g| g.stops().to_vec())
            .unwrap_or_else(|_| vec![[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]);
        let stop_defaults: Vec<_> = stops.iter().map(|&[_, r, g, b]| rgb_to_hsv([r, g, b])).collect();
        let hsv = Self::fields(stops[0], stop_defaults[0], cx);
        Self { stops, stop_defaults, selected: 0, drag: false, bounds: Rc::default(), hsv }
    }

    fn fields(stop: [f64; 4], defaults: [f64; 3], cx: &mut Context<Self>) -> [Entity<NumberField>; 3] {
        let hsv = rgb_to_hsv([stop[1], stop[2], stop[3]]);
        let channels = [("Hue", "°", 360.0, 1.0), ("Saturation", "", 1.0, 0.01), ("Brightness", "", 1.0, 0.01)];
        std::array::from_fn(|k| {
            let (label, unit, max, step) = channels[k];
            let state = cx.new(|cx| {
                NumberField::new(label, unit, NumberRange::new(0.0, max, step), hsv[k], defaults[k], cx)
            });
            cx.subscribe(&state, move |this: &mut Self, _, edit: &NumberEdit, cx| {
                this.set_channel(k, edit.value, edit.released, cx);
            })
            .detach();
            state
        })
    }

    fn set_channel(&mut self, k: usize, v: f64, released: bool, cx: &mut Context<Self>) {
        // Read all three from the numeric fields, so hue and saturation survive the
        // colour passing through grey or black.
        let mut hsv: [f64; 3] = std::array::from_fn(|i| self.hsv[i].read(cx).value());
        hsv[k] = v;
        let [r, g, b] = hsv_to_rgb(hsv);
        let s = &mut self.stops[self.selected];
        (s[1], s[2], s[3]) = (r, g, b);
        self.emit(released, cx);
    }

    fn select(&mut self, i: usize, cx: &mut Context<Self>) {
        if i != self.selected {
            self.selected = i;
            self.hsv = Self::fields(self.stops[i], self.stop_defaults[i], cx);
        }
    }

    fn value(&self) -> ParamValue {
        Gradient::from_stops(self.stops.clone()).to_value()
    }

    fn emit(&mut self, released: bool, cx: &mut Context<Self>) {
        cx.emit(EditEvent::Changed { value: self.value(), released });
        cx.notify();
    }

    fn t_at(&self, p: Point<Pixels>) -> f64 {
        let b = self.bounds.get();
        ((f32::from(p.x - b.origin.x) / f32::from(b.size.width).max(1.0)) as f64).clamp(0.0, 1.0)
    }

    fn stop_at(&self, p: Point<Pixels>) -> Option<usize> {
        let b = self.bounds.get();
        let w = f32::from(b.size.width).max(1.0);
        self.stops
            .iter()
            .enumerate()
            .map(|(i, s)| (i, (f32::from(p.x - b.origin.x) - s[0] as f32 * w).abs()))
            .filter(|(_, d)| *d <= PICK_PX)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    fn on_down(&mut self, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let b = self.bounds.get();
        let in_markers = f32::from(e.position.y - b.origin.y) > BAR_H;
        match self.stop_at(e.position) {
            Some(i) if in_markers || e.click_count < 2 => {
                self.select(i, cx);
                self.drag = true;
                cx.notify();
            }
            _ if e.click_count >= 2 && self.stops.len() < 64 => {
                let t = self.t_at(e.position);
                let [r, g, bl] = Gradient::from_stops(self.stops.clone()).eval(t);
                let [r, g, b] = [r, g, bl].map(f64::from);
                self.stops.push([t, r, g, b]);
                self.stop_defaults.push(rgb_to_hsv([r, g, b]));
                let i = self.stops.len() - 1;
                self.selected = usize::MAX;
                self.select(i, cx);
                self.emit(true, cx);
            }
            _ => {}
        }
    }

    fn on_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        if !self.drag {
            return;
        }
        if e.pressed_button != Some(MouseButton::Left) {
            self.drag = false;
            return;
        }
        self.stops[self.selected][0] = self.t_at(e.position);
        self.emit(false, cx);
    }

    fn on_up(&mut self, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.drag) {
            self.emit(true, cx);
        }
    }

    fn remove_selected(&mut self, cx: &mut Context<Self>) {
        if self.stops.len() > 1 {
            self.stops.remove(self.selected);
            self.stop_defaults.remove(self.selected);
            self.selected = usize::MAX;
            self.select(0, cx);
            self.emit(true, cx);
        }
    }
}

impl Render for GradientEditor {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = crate::ui::palette(cx);
        let bounds = self.bounds.clone();
        let stops = self.stops.clone();
        let several = stops.len() > 1;
        let selected = self.selected;
        let gradient = Gradient::from_stops(stops.clone());
        let controls = div().flex().flex_col().gap_2().children(self.hsv.iter().cloned());
        div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .id("gradient-editor")
                    .h(px(BAR_H + MARKER_H))
                    .w_full()
                    .child(
                        canvas(
                            move |b, _, _| bounds.set(b),
                            move |b, _, window, _| {
                                const N: usize = 128;
                                let w = b.size.width / N as f32;
                                for i in 0..N {
                                    let t = (i as f64 + 0.5) / N as f64;
                                    let [r, g, bl] = gradient.eval(t);
                                    window.paint_quad(fill(
                                        Bounds::new(
                                            point(b.origin.x + w * i as f32, b.origin.y),
                                            size(w + px(0.5), px(BAR_H)),
                                        ),
                                        colour([r as f64, g as f64, bl as f64]),
                                    ));
                                }
                                for (i, s) in stops.iter().enumerate() {
                                    let x = b.origin.x + b.size.width * s[0] as f32;
                                    let y = b.origin.y + px(BAR_H + 2.0);
                                    let half = px(5.0);
                                    window.paint_quad(quad(
                                        Bounds::new(point(x - half, y), size(half * 2.0, px(MARKER_H - 3.0))),
                                        px(2.0),
                                        colour([s[1], s[2], s[3]]),
                                        px(if i == selected { 2.0 } else { 1.0 }),
                                        if i == selected {
                                            rgb(palette.accent)
                                        } else {
                                            rgb(palette.muted)
                                        },
                                        BorderStyle::default(),
                                    ));
                                }
                            },
                        )
                        .size_full(),
                    )
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e: &MouseDownEvent, _, cx| this.on_down(e, cx)),
                    )
                    .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| this.on_move(e, cx)))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)),
                    )
                    .on_mouse_up_out(
                        MouseButton::Left,
                        cx.listener(|this, _: &MouseUpEvent, _, cx| this.on_up(cx)),
                    ),
            )
            .child(controls)
            .children(several.then(|| {
                crate::ui::button("remove-stop")
                    .self_start()
                    .label("Remove stop")
                    .on_click(cx.listener(|this, _, _, cx| this.remove_selected(cx)))
            }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `gpui_kit::*` brings GPUI's own `test` macro into scope.
    #[core::prelude::v1::test]
    fn hsv_round_trips() {
        for rgb in [[0.2, 0.4, 0.6], [1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [0.9, 0.8, 0.1]] {
            let back = hsv_to_rgb(rgb_to_hsv(rgb));
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 1e-9, "{rgb:?} -> {back:?}");
            }
        }
    }
}
