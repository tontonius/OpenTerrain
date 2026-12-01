//! Dock controls for the native editor.

use gpui_kit::component::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;

use crate::Editor;
use crate::ui;
use crate::workspace::{DIVIDER, Pane, WorkspaceLayout};

const RESIZE_HIT_SIZE: f32 = 8.0;

#[derive(Clone, Copy, Debug)]
pub struct PaneResize {
    pane: Pane,
    before: WorkspaceLayout,
    origin: Point<Pixels>,
    size: f32,
}

#[derive(Clone, Copy)]
struct DockDrag(Pane);

impl Render for DockDrag {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
    }
}

fn dimensions(window: &Window) -> (f32, f32) {
    let size = window.viewport_size();
    (f32::from(size.width), f32::from(size.height))
}

impl Editor {
    pub(crate) fn save_workspace(&mut self, cx: &mut Context<Self>) {
        let workspace = self.workspace;
        self.preferences.update(cx, |store, cx| {
            store.change(|values| values.workspace = workspace);
            cx.notify();
        });
        cx.notify();
    }

    fn start_resize(&mut self, pane: Pane, event: &MouseDownEvent, window: &Window, cx: &mut Context<Self>) {
        if event.click_count == 2 {
            self.workspace_resize = None;
            self.workspace.reset_size(pane);
            self.save_workspace(cx);
            return;
        }
        let (width, height) = dimensions(window);
        self.workspace_resize = Some(PaneResize {
            pane,
            before: self.workspace,
            origin: event.position,
            size: self.workspace.sizes(width, height).size(pane),
        });
        cx.notify();
    }

    fn resize_pane(&mut self, pane: Pane, position: Point<Pixels>, window: &Window, cx: &mut Context<Self>) {
        let Some(drag) = self.workspace_resize.filter(|drag| drag.pane == pane) else { return };
        let (width, height) = dimensions(window);
        let workspace =
            drag.before.dragged(pane, drag.size, pane.delta(drag.origin, position), width, height);
        if workspace != self.workspace {
            self.workspace = workspace;
            cx.notify();
        }
    }

    pub(crate) fn finish_workspace_resize(&mut self, cx: &mut Context<Self>) {
        if let Some(drag) = self.workspace_resize.take() {
            if drag.before != self.workspace {
                self.save_workspace(cx);
            } else {
                cx.notify();
            }
        }
    }

    pub(crate) fn pane_toggle(&self, pane: Pane, cx: &Context<Self>) -> Button {
        let hidden = self.workspace.hidden(pane);
        let icon = match (pane, hidden) {
            (Pane::Projects, true) => IconName::PanelLeftOpen,
            (Pane::Projects, false) => IconName::PanelLeftClose,
            (Pane::Inspector, true) => IconName::PanelRightOpen,
            (Pane::Inspector, false) => IconName::PanelRightClose,
            (Pane::Graph, true) => IconName::PanelBottomOpen,
            (Pane::Graph, false) => IconName::PanelBottom,
        };
        let label = format!("{} {}", if hidden { "Show" } else { "Hide" }, pane.name());
        ui::button(("toggle-pane", pane as usize))
            .ghost()
            .icon(icon)
            .accessibility_label(label.clone())
            .aria_expanded(!hidden)
            .tooltip(label)
            .on_click(cx.listener(move |this, _, _, cx| {
                this.workspace.toggle(pane);
                this.save_workspace(cx);
            }))
    }

    pub(crate) fn pane_handle(&self, pane: Pane, size: f32, cx: &Context<Self>) -> impl IntoElement {
        let p = ui::palette(cx);
        let active = self.workspace_resize.is_some_and(|drag| drag.pane == pane);
        let band = div()
            .id(("resize-pane", pane as usize))
            .flex()
            .flex_shrink_0()
            .items_center()
            .justify_center()
            .occlude();
        let grip = div().rounded_full().bg(rgb(if active { p.accent } else { p.muted }));
        let overlap = px((RESIZE_HIT_SIZE - DIVIDER) / 2.0);
        let (band, grip) = if pane == Pane::Graph {
            (band.w_full().h(px(RESIZE_HIT_SIZE)).my(-overlap).cursor_row_resize(), grip.h(px(2.0)).w(px(30.0)))
        } else {
            (band.h_full().w(px(RESIZE_HIT_SIZE)).mx(-overlap).cursor_col_resize(), grip.w(px(2.0)).h(px(30.0)))
        };
        let drag_editor = cx.weak_entity();
        let accessible_editor = cx.weak_entity();
        let band = band.group(pane.name())
            .focus_visible(|style| style.rounded_full().bg(rgb(p.border)))
            .child(
                grip.opacity(if active { 1.0 } else { 0.0 })
                    .group_hover(pane.name(), |style| style.opacity(1.0)),
            )
            .role(accesskit::Role::Splitter)
            .aria_label(format!("Resize {}", pane.name()))
            .aria_orientation(if pane == Pane::Graph {
                accesskit::Orientation::Horizontal
            } else {
                accesskit::Orientation::Vertical
            })
            .aria_numeric_value(f64::from(size))
            .tab_index(0)
            .tooltip(|window, cx| {
                Tooltip::new("Drag to resize or hide. Double-click to reset.").build(window, cx)
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, window, cx| {
                    this.start_resize(pane, event, window, cx);
                }),
            )
            .on_drag(DockDrag(pane), move |drag, _, window, cx| {
                let _ = drag_editor.update(cx, |this, cx| {
                    this.resize_pane(pane, window.mouse_position(), window, cx);
                });
                cx.new(|_| *drag)
            })
            .on_drag_move(cx.listener(move |this, event: &DragMoveEvent<DockDrag>, window, cx| {
                if event.drag(cx).0 == pane {
                    this.resize_pane(pane, event.event.position, window, cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    if this.workspace_resize.is_some_and(|drag| drag.pane == pane) {
                        this.finish_workspace_resize(cx);
                    }
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    if this.workspace_resize.is_some_and(|drag| drag.pane == pane) {
                        this.finish_workspace_resize(cx);
                    }
                }),
            )
            .on_a11y_action(accesskit::Action::SetValue, move |data, window, cx| {
                if let Some(accesskit::ActionData::NumericValue(size)) = data
                    && size.is_finite()
                {
                    let (width, height) = dimensions(window);
                    let _ = accessible_editor.update(cx, |this, cx| {
                        this.workspace.resize(pane, *size as f32, width, height);
                        this.save_workspace(cx);
                    });
                }
            })
            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, window, cx| {
                let (width, height) = dimensions(window);
                let step = if event.keystroke.modifiers.shift { 48.0 } else { 12.0 };
                let delta = match (pane, event.keystroke.key.as_str()) {
                    (_, "escape") if this.workspace_resize.is_some_and(|drag| drag.pane == pane) => {
                        if let Some(drag) = this.workspace_resize.take() {
                            this.workspace = drag.before;
                        }
                        cx.stop_active_drag(window);
                        cx.notify();
                        window.prevent_default();
                        cx.stop_propagation();
                        return;
                    }
                    (_, "enter") => {
                        this.workspace.toggle(pane);
                        this.save_workspace(cx);
                        window.prevent_default();
                        cx.stop_propagation();
                        return;
                    }
                    (Pane::Projects, "right") | (Pane::Inspector, "left") | (Pane::Graph, "up") => step,
                    (Pane::Projects, "left") | (Pane::Inspector, "right") | (Pane::Graph, "down") => -step,
                    _ => return,
                };
                if this.workspace.hidden(pane) {
                    if delta > 0.0 {
                        this.workspace.toggle(pane);
                    }
                } else {
                    let size = this.workspace.sizes(width, height).size(pane);
                    this.workspace.resize(pane, size + delta, width, height);
                }
                this.save_workspace(cx);
                window.prevent_default();
                cx.stop_propagation();
            }));
        // Keep the overlapping part of the hit target above both card edges.
        deferred(band)
    }
}
