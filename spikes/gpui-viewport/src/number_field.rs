//! A compact numeric field with relative scrubbing and exact text entry.

use gpui_kit::assets::IconName;
use gpui_kit::component::Sizable as _;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use objc2_app_kit::NSCursor;

use crate::ui;

const CONTROL_HEIGHT: Pixels = px(19.0);
const SCRUB_PIXELS: f64 = 240.0;
const FINE_SPEED: f64 = 0.1;

#[derive(Clone, Copy, Debug)]
pub struct NumberRange {
    pub min: f64,
    max: f64,
    step: f64,
    integer: bool,
    logarithmic: bool,
}

impl NumberRange {
    pub fn new(min: f64, max: f64, step: f64) -> Self {
        Self { min, max, step, integer: false, logarithmic: false }
    }

    pub fn integer(mut self) -> Self {
        self.integer = true;
        self
    }

    pub fn logarithmic(mut self) -> Self {
        self.logarithmic = self.min > 0.0 && self.max > self.min;
        self
    }

    fn clamp(self, value: f64) -> f64 {
        let value = if self.integer { value.round() } else { value };
        value.clamp(self.min, self.max)
    }

    fn parse(self, text: &str) -> Option<f64> {
        let value = text.trim().parse::<f64>().ok()?;
        value.is_finite().then(|| self.clamp(value))
    }

    fn fraction(self, value: f64) -> f32 {
        if self.min == self.max {
            return 0.0;
        }
        let fraction = if self.logarithmic {
            (value / self.min).ln() / (self.max / self.min).ln()
        } else {
            (value - self.min) / (self.max - self.min)
        };
        fraction.clamp(0.0, 1.0) as f32
    }

    // Keep an unrounded accumulator, so small movements still add up when
    // scrubbing integers. Clamp it at the edges so reversing responds at once.
    fn scrub(self, raw: f64, pixels: f64, fine: bool) -> f64 {
        let fraction = pixels * if fine { FINE_SPEED } else { 1.0 } / SCRUB_PIXELS;
        let next = if self.logarithmic {
            raw * (self.max / self.min).powf(fraction)
        } else {
            raw + (self.max - self.min) * fraction
        };
        next.clamp(self.min, self.max)
    }
}

fn round_significant(value: f64, digits: i32) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    let scale = 10f64.powi(digits - 1 - value.abs().log10().floor() as i32);
    if scale.is_finite() && scale > 0.0 { (value * scale).round() / scale } else { value }
}

#[derive(Clone, Copy)]
pub struct NumberEdit {
    pub value: f64,
    pub released: bool,
    pub starts_scrub: bool,
}

#[derive(Clone, Copy)]
struct ScrubDrag(EntityId);

/// Owns the cursor hide for the lifetime of GPUI's active drag.
struct ScrubPreview;

impl Drop for ScrubPreview {
    fn drop(&mut self) {
        NSCursor::unhide();
    }
}

impl Render for ScrubPreview {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

struct Drag {
    x: Pixels,
    raw: f64,
    started: bool,
    changed: bool,
    _activation: Subscription,
}

pub struct NumberField {
    label: SharedString,
    unit: SharedString,
    range: NumberRange,
    value: f64,
    default_value: f64,
    focus: FocusHandle,
    drag: Option<Drag>,
    input: Option<Entity<InputState>>,
    invalid: bool,
}

impl EventEmitter<NumberEdit> for NumberField {}

impl NumberField {
    pub fn new(
        label: impl Into<SharedString>,
        unit: impl Into<SharedString>,
        range: NumberRange,
        value: f64,
        default_value: f64,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            label: label.into(),
            unit: unit.into(),
            range,
            value: range.clamp(value),
            default_value: range.clamp(default_value),
            focus: cx.focus_handle(),
            drag: None,
            input: None,
            invalid: false,
        }
    }

    pub fn value(&self) -> f64 {
        self.value
    }

    /// Synchronize with values changed by a preset, project switch, or undo.
    pub fn set_value(&mut self, value: f64, cx: &mut Context<Self>) {
        let value = self.range.clamp(value);
        if value != self.value {
            self.value = value;
            self.drag = None;
            self.input = None;
            self.invalid = false;
            cx.notify();
        }
    }

    fn commit(&mut self, value: f64, cx: &mut Context<Self>) {
        let value = self.range.clamp(value);
        if value != self.value {
            self.value = value;
            cx.emit(NumberEdit { value, released: true, starts_scrub: false });
            cx.notify();
        }
    }

    fn nudge(&mut self, direction: f64, fine: bool, cx: &mut Context<Self>) {
        let step = self.range.step * if fine && !self.range.integer { FINE_SPEED } else { 1.0 };
        self.commit(round_significant(self.value + direction * step, 12), cx);
    }

    fn scrub(&mut self, x: Pixels, fine: bool, cx: &mut Context<Self>) {
        let Some(drag) = &mut self.drag else { return };
        let pixels = f32::from(x - drag.x) as f64;
        if pixels == 0.0 {
            return;
        }
        drag.x = x;
        drag.raw = self.range.scrub(drag.raw, pixels, fine);
        let value = self.range.clamp(round_significant(drag.raw, 9));
        if value != self.value {
            self.value = value;
            let starts_scrub = !drag.changed;
            drag.changed = true;
            cx.emit(NumberEdit { value, released: false, starts_scrub });
            cx.notify();
        }
    }

    fn end_scrub(&mut self, cx: &mut Context<Self>) {
        if let Some(drag) = self.drag.take() {
            if drag.changed {
                cx.emit(NumberEdit { value: self.value, released: true, starts_scrub: false });
            }
            cx.notify();
        }
    }

    fn begin_typing(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.input.is_some() {
            return;
        }
        let input = cx.new(|cx| InputState::new(window, cx).default_value(self.value.to_string()));
        cx.subscribe_in(&input, window, |this, input, event, window, cx| {
            if this.input.as_ref() != Some(&input) {
                return;
            }
            match event {
                InputEvent::PressEnter { .. } => this.accept_text(true, window, cx),
                InputEvent::Blur => this.accept_text(false, window, cx),
                InputEvent::Change if this.invalid => {
                    this.invalid = false;
                    cx.notify();
                }
                _ => {}
            }
        })
        .detach();
        input.update(cx, |input, cx| {
            input.focus(window, cx);
            input.select_all(window, cx);
        });
        self.input = Some(input);
        cx.notify();
    }

    fn accept_text(&mut self, enter: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some(input) = &self.input else { return };
        if let Some(value) = self.range.parse(&input.read(cx).value()) {
            self.commit(value, cx);
        } else if enter {
            self.invalid = true;
            cx.notify();
            return;
        }
        self.end_typing(enter, window, cx);
    }

    fn end_typing(&mut self, restore_focus: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.input = None;
        self.invalid = false;
        if restore_focus {
            self.focus.focus(window, cx);
        }
        cx.notify();
    }
}

impl Render for NumberField {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let border = if self.invalid { p.error } else { p.border };
        let reset_slot = div().w(px(28.0)).flex_shrink_0();
        let row = div().flex().w_full().items_center().gap_1();
        let control = div()
            .h(CONTROL_HEIGHT)
            .flex_1()
            .min_w_0()
            .rounded_md()
            .border_1()
            .border_color(rgb(border))
            .bg(rgb(p.canvas))
            .overflow_hidden();
        if let Some(input) = &self.input {
            return div()
                .child(
                    row.child(
                        control
                            .id("number-entry")
                            .flex()
                            .items_center()
                            .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                                if event.keystroke.key == "escape" {
                                    this.end_typing(true, window, cx);
                                    window.prevent_default();
                                    cx.stop_propagation();
                                }
                            }))
                            .child(
                                Input::new(input)
                                    .appearance(false)
                                    .xsmall()
                                    .w_full()
                                    .aria_label(self.label.clone())
                                    .suffix(div().text_xs().text_color(rgb(p.muted)).child(self.unit.clone())),
                            ),
                    )
                    .child(reset_slot),
                )
                .children(
                    self.invalid
                        .then(|| div().text_xs().text_color(rgb(p.error)).child("Enter a finite number.")),
                );
        }
        let value = round_significant(self.value, 10);
        let value_text =
            if self.unit.is_empty() { value.to_string() } else { format!("{value} {}", self.unit) };
        let id = cx.entity_id();
        let drag_field = cx.weak_entity();
        let increment = cx.weak_entity();
        let decrement = cx.weak_entity();
        let set_value = cx.weak_entity();
        let pressed = self.drag.is_some();
        let track = if pressed { p.scrub_track_pressed } else { p.scrub_track };
        let fill = self.range.fraction(self.value);
        // Coincident color stops create the hard edge while the field keeps its rounded corners.
        let background = linear_gradient(
            90.0,
            linear_color_stop(rgb(p.scrub_fill), fill),
            linear_color_stop(rgb(track), fill),
        );
        let reset = (self.value != self.default_value).then(|| {
            let label = format!("Reset {} to default", self.label);
            ui::button("reset-number")
                .ghost()
                .size(CONTROL_HEIGHT)
                .icon(IconName::RotateCcw)
                .accessibility_label(label.clone())
                .tooltip(label)
                .tab_stop(true)
                .on_click(cx.listener(|this, _, window, cx| {
                    this.focus.focus(window, cx);
                    this.commit(this.default_value, cx);
                }))
        });
        row.child(
            control
                .id("number-scrub")
                .role(accesskit::Role::SpinButton)
                .aria_label(self.label.clone())
                .aria_numeric_value(self.value)
                .aria_min_numeric_value(self.range.min)
                .aria_max_numeric_value(self.range.max)
                .aria_numeric_value_step(self.range.step)
                .track_focus(&self.focus)
                .tab_index(0)
                .cursor_col_resize()
                .bg(background)
                .when(!pressed, |control| {
                    control
                        .hover(|style| style.border_color(rgb(p.muted)))
                        .focus_visible(|style| style.border_color(rgb(p.accent)))
                })
                .child(
                    div()
                        .flex()
                        .size_full()
                        .px_1p5()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .text_xs()
                        .font_weight(FontWeight::NORMAL)
                        .child(div().min_w_0().text_ellipsis().child(self.label.clone()))
                        .child(div().flex_shrink_0().text_color(rgb(p.scrub_value)).child(value_text)),
                )
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, event: &MouseDownEvent, window, cx| {
                        this.focus.focus(window, cx);
                        let activation = cx.observe_window_activation(window, |this, window, cx| {
                            if !window.is_window_active() {
                                if this.drag.as_ref().is_some_and(|drag| drag.started) {
                                    cx.stop_active_drag(window);
                                }
                                this.end_scrub(cx);
                            }
                        });
                        this.drag = Some(Drag {
                            x: event.position.x,
                            raw: this.value,
                            started: false,
                            changed: false,
                            _activation: activation,
                        });
                        cx.notify();
                    }),
                )
                .on_drag(ScrubDrag(id), move |_, _, window, cx| {
                    let _ = drag_field.update(cx, |this, cx| {
                        if let Some(drag) = &mut this.drag {
                            drag.started = true;
                        }
                        this.scrub(window.mouse_position().x, window.modifiers().shift, cx);
                    });
                    cx.stop_propagation();
                    NSCursor::hide();
                    cx.new(|_| ScrubPreview)
                })
                .on_drag_move(cx.listener(move |this, event: &DragMoveEvent<ScrubDrag>, _, cx| {
                    if event.drag(cx).0 == id {
                        this.scrub(event.event.position.x, event.event.modifiers.shift, cx);
                    }
                }))
                .on_mouse_up(MouseButton::Left, cx.listener(|this, _, _, cx| this.end_scrub(cx)))
                .on_mouse_up_out(MouseButton::Left, cx.listener(|this, _, _, cx| this.end_scrub(cx)))
                .on_click(cx.listener(|this, _, window, cx| this.begin_typing(window, cx)))
                .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
                    let fine = event.keystroke.modifiers.shift;
                    match event.keystroke.key.as_str() {
                        "left" | "down" => this.nudge(-1.0, fine, cx),
                        "right" | "up" => this.nudge(1.0, fine, cx),
                        "enter" => this.begin_typing(window, cx),
                        _ => return,
                    }
                    window.prevent_default();
                    cx.stop_propagation();
                }))
                .on_a11y_action(accesskit::Action::Increment, move |_, _, cx| {
                    let _ = increment.update(cx, |this, cx| this.nudge(1.0, false, cx));
                })
                .on_a11y_action(accesskit::Action::Decrement, move |_, _, cx| {
                    let _ = decrement.update(cx, |this, cx| this.nudge(-1.0, false, cx));
                })
                .on_a11y_action(accesskit::Action::SetValue, move |data, _, cx| {
                    if let Some(accesskit::ActionData::NumericValue(value)) = data
                        && value.is_finite()
                    {
                        let _ = set_value.update(cx, |this, cx| this.commit(*value, cx));
                    }
                }),
        )
        .child(reset_slot.children(reset))
    }
}

#[cfg(test)]
mod tests {
    use super::NumberRange;

    #[test]
    fn precise_entry_clamps_ranges_and_rejects_nonfinite_values() {
        let range = NumberRange::new(-1.0, 1.0, 0.1);
        assert_eq!(range.parse(" 1.23456e-3 "), Some(0.00123456));
        assert_eq!(range.parse("4"), Some(1.0));
        assert_eq!(range.integer().parse("-0.6"), Some(-1.0));
        assert_eq!(range.parse("inf"), None);
        assert_eq!(range.parse("NaN"), None);
        assert_eq!(range.parse("-"), None);
    }

    #[test]
    fn scrubbing_is_relative_with_fine_motion_and_reversible_bounds() {
        let range = NumberRange::new(0.0, 240.0, 1.0);
        assert_eq!(range.scrub(40.0, 10.0, false), 50.0);
        assert_eq!(range.scrub(40.0, 10.0, true), 41.0);
        let end = range.scrub(235.0, 30.0, false);
        assert_eq!(end, 240.0);
        assert_eq!(range.scrub(end, -1.0, false), 239.0);

        let log = NumberRange::new(1.0, 10_000.0, 0.1).logarithmic();
        assert!((log.scrub(1.0, 120.0, false) - 100.0).abs() < 1e-12);
        assert_eq!(log.fraction(100.0), 0.5);
    }
}
