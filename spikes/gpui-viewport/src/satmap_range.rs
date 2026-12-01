//! Select a subrange of the SatMap's source palette.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use terrain_nodes::satmap::{PALETTE_END, PALETTE_START};

use crate::ui::Palette;

const HEIGHT: f32 = 30.0;
const GRIP_WIDTH: f32 = 14.0;
const STEP: f64 = 0.01;

pub enum RangeEdit {
    Drag {
        key: &'static str,
        value: f64,
        first: bool,
    },
    Set {
        key: &'static str,
        value: f64,
    },
    Finish,
}

pub type OnEdit = Rc<dyn Fn(RangeEdit, &mut App)>;

struct RangeState {
    bounds: Rc<Cell<Bounds<Pixels>>>,
    grab_offset: Rc<Cell<Pixels>>,
    focus: [FocusHandle; 2],
}

#[derive(Clone, Copy)]
struct Edge {
    is_start: bool,
    interval: [f64; 2],
    key: &'static str,
}

impl Edge {
    fn value(self) -> f64 {
        self.interval[usize::from(!self.is_start)]
    }

    fn clamp(self, value: f64) -> f64 {
        if self.is_start {
            value.clamp(0.0, self.interval[1])
        } else {
            value.clamp(self.interval[0], 1.0)
        }
    }

    fn set(self, value: f64, on_edit: &OnEdit, cx: &mut App) {
        let value = self.clamp(value);
        if value != self.value() {
            on_edit(RangeEdit::Set { key: self.key, value }, cx);
        }
    }
}

#[derive(Clone)]
struct PaletteDrag {
    control: EntityId,
    edge: Edge,
    offset: Rc<Cell<Pixels>>,
    last: Rc<Cell<Option<f64>>>,
    on_edit: OnEdit,
}

impl PaletteDrag {
    fn update(&self, x: Pixels, bounds: Bounds<Pixels>, cx: &mut App) {
        let width = f32::from(track_width(bounds));
        if width <= 0.0 {
            return;
        }
        let offset = x - self.offset.get() - bounds.origin.x - px(GRIP_WIDTH);
        let value = self.edge.clamp(f64::from(f32::from(offset) / width));
        let last = self.last.get();
        if value != last.unwrap_or(self.edge.value()) {
            self.last.set(Some(value));
            (self.on_edit)(
                RangeEdit::Drag {
                    key: self.edge.key,
                    value,
                    first: last.is_none(),
                },
                cx,
            );
        }
    }
}

struct DragPreview {
    _activation: Subscription,
}

impl Render for DragPreview {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

fn track_width(bounds: Bounds<Pixels>) -> Pixels {
    bounds.size.width - px(GRIP_WIDTH * 2.0)
}

pub fn palette_range(
    node_id: &str,
    colours: &'static [[f32; 3]],
    mut interval: [f64; 2],
    p: Palette,
    on_edit: OnEdit,
    window: &mut Window,
    cx: &mut App,
) -> impl IntoElement {
    let id = SharedString::from(format!("satmap-range-{node_id}"));
    let state = window.use_keyed_state(id.clone(), cx, |_, cx| RangeState {
        bounds: Rc::default(),
        grab_offset: Rc::default(),
        focus: [cx.focus_handle(), cx.focus_handle()],
    });
    let control = state.entity_id();
    let state = state.read(cx);
    let bounds = state.bounds.clone();
    let mut keys = [PALETTE_START, PALETTE_END];
    if interval[0] > interval[1] {
        interval.swap(0, 1);
        keys.swap(0, 1);
    }
    let [start, end] = interval.map(|t| t as f32);
    let drag_bounds = bounds.clone();
    let grips = [true, false]
        .into_iter()
        .enumerate()
        .map(|(i, is_start)| {
            grip(
                state.focus[i].clone(),
                bounds.clone(),
                PaletteDrag {
                    control,
                    edge: Edge {
                        is_start,
                        interval,
                        key: keys[i],
                    },
                    offset: state.grab_offset.clone(),
                    last: Rc::default(),
                    on_edit: on_edit.clone(),
                },
                p,
            )
        })
        .collect::<Vec<_>>();

    div()
        .flex()
        .flex_col()
        .gap_0p5()
        .child(
            div()
                .id(id)
                .relative()
                .w_full()
                .h(px(HEIGHT))
                .rounded_md()
                .bg(rgb(p.canvas))
                .overflow_hidden()
                .on_drag_move(move |event: &DragMoveEvent<PaletteDrag>, _, cx| {
                    let drag = event.drag(cx).clone();
                    if drag.control == control {
                        drag.update(event.event.position.x, event.bounds, cx);
                    }
                })
                .child(
                    canvas(
                        move |bounds, _, _| drag_bounds.set(bounds),
                        move |bounds, _, window, _| {
                            let width = track_width(bounds);
                            if width <= px(0.0) {
                                return;
                            }
                            let origin = bounds.origin + point(px(GRIP_WIDTH), px(0.0));
                            let paint = |window: &mut Window, x, width, colour: Hsla| {
                                window.paint_quad(fill(
                                    Bounds::new(origin + point(x, px(0.0)), size(width, bounds.size.height)),
                                    colour,
                                ));
                            };
                            let stripe = width / colours.len() as f32;
                            for (i, &[r, g, b]) in colours.iter().enumerate() {
                                paint(window, stripe * i as f32, stripe, Rgba { r, g, b, a: 1.0 }.into());
                            }
                            let shade = rgba(0x111111b0).into();
                            paint(window, px(0.0), width * start, shade);
                            paint(window, width * end, width * (1.0 - end), shade);
                        },
                    )
                    .absolute()
                    .inset_0()
                    .size_full(),
                )
                .child(
                    div()
                        .absolute()
                        .top_0()
                        .bottom_0()
                        .left(px(GRIP_WIDTH))
                        .right(px(GRIP_WIDTH))
                        .children(grips),
                ),
        )
        .child(
            div()
                .flex()
                .justify_between()
                .text_xs()
                .text_color(rgb(p.muted))
                .child(format!("{:.0}%", interval[0] * 100.0))
                .child("Palette range")
                .child(format!("{:.0}%", interval[1] * 100.0)),
        )
}

fn grip(
    focus: FocusHandle,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    drag: PaletteDrag,
    p: Palette,
) -> impl IntoElement {
    let edge = drag.edge;
    let grab_offset = drag.offset.clone();
    let keyboard_edit = drag.on_edit.clone();
    let a11y_edit = drag.on_edit.clone();
    let press_bounds = bounds.clone();
    div()
        .id(edge.key)
        .absolute()
        .top_0()
        .left(relative(edge.value() as f32))
        .when(edge.is_start, |grip| grip.ml(px(-GRIP_WIDTH)))
        .w(px(GRIP_WIDTH))
        .h_full()
        .flex()
        .items_center()
        .justify_center()
        .bg(rgba(0x151515e0))
        .hover(|style| style.bg(rgb(0x474747)))
        .focus_visible(|style| style.border_1().border_color(rgb(p.accent)))
        .cursor_col_resize()
        .track_focus(&focus)
        .tab_index(0)
        .role(accesskit::Role::Slider)
        .aria_label(if edge.is_start {
            "Palette start"
        } else {
            "Palette end"
        })
        .aria_numeric_value(edge.value())
        .aria_min_numeric_value(edge.clamp(0.0))
        .aria_max_numeric_value(edge.clamp(1.0))
        .aria_numeric_value_step(STEP)
        .child(div().w(px(2.0)).h(px(16.0)).rounded_full().bg(rgb(0xfafafa)))
        .on_mouse_down(MouseButton::Left, move |event, _, _| {
            let bounds = press_bounds.get();
            let anchor = bounds.origin.x + px(GRIP_WIDTH) + track_width(bounds) * edge.value() as f32;
            grab_offset.set(event.position.x - anchor);
        })
        .on_drag(drag, move |drag, _, window, cx| {
            let preview = cx.new(|cx| DragPreview {
                _activation: cx.observe_window_activation(window, |_, window, cx| {
                    if !window.is_window_active() {
                        cx.stop_active_drag(window);
                    }
                }),
            });
            let (last, on_edit) = (drag.last.clone(), drag.on_edit.clone());
            cx.observe_release(&preview, move |_, cx| {
                if last.get().is_some() {
                    on_edit(RangeEdit::Finish, cx);
                }
            })
            .detach();
            drag.update(window.mouse_position().x, bounds.get(), cx);
            cx.stop_propagation();
            preview
        })
        .on_key_down(move |event, window, cx| {
            let value = match event.keystroke.key.as_str() {
                "left" | "down" => edge.value() - STEP,
                "right" | "up" => edge.value() + STEP,
                "home" => 0.0,
                "end" => 1.0,
                _ => return,
            };
            edge.set(value, &keyboard_edit, cx);
            window.prevent_default();
            cx.stop_propagation();
        })
        .on_a11y_action(accesskit::Action::SetValue, move |data, _, cx| {
            if let Some(accesskit::ActionData::NumericValue(value)) = data
                && value.is_finite()
            {
                edge.set(*value, &a11y_edit, cx);
            }
        })
}
