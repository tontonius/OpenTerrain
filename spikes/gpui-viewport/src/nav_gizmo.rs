//! Navigation gizmo: the world axes as the camera sees them. Click an axis
//! to look along it; the view turns orthographic until you orbit again.
//! Below it, buttons to switch orthographic/perspective and to frame the
//! terrain.

use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::time::{Duration, Instant};

use gpui_kit::component::Icon;
use gpui_kit::component::button::ButtonVariants as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use viewport::Camera;
use viewport::glam::Vec3;

use crate::Editor;
use crate::ui::{self, Palette};

const PERSPECTIVE: &[u8] = include_bytes!("../assets/icons/perspective.svg");
const ORTHO: &[u8] = include_bytes!("../assets/icons/ortho.svg");
const FRAME: &[u8] = include_bytes!("../assets/icons/frame.svg");

/// Side of the gizmo, and how far the axis ends reach from its centre.
const SIZE: f32 = 96.0;
const RADIUS: f32 = 34.0;
const SNAP_TIME: Duration = Duration::from_millis(220);

/// A press on the gizmo. Past a few pixels it becomes a drag: the cursor
/// hides and is put back where the press began after every move.
pub struct GizmoGrab {
    start: Point<Pixels>,
    screen: Option<crate::cursor::ScreenPoint>,
    moved: bool,
    hidden: bool,
}

/// A camera move in progress.
pub struct Snap {
    from: Camera,
    to: Camera,
    started: Instant,
}

struct Axis {
    /// Direction in the world (y up).
    dir: Vec3,
    /// Shown Z-up, like most 3D tools: X east, Y north (−z), Z up.
    label: &'static str,
    color: u32,
    /// Where the eye goes to look along the axis, towards the target.
    yaw: f32,
    pitch: f32,
}

const RED: u32 = 0xf2545b;
const GREEN: u32 = 0x8cc63f;
const BLUE: u32 = 0x4a90e2;

fn axes() -> [Axis; 6] {
    [
        Axis { dir: Vec3::X, label: "X", color: RED, yaw: 0.0, pitch: 0.0 },
        Axis { dir: Vec3::NEG_Z, label: "Y", color: GREEN, yaw: -FRAC_PI_2, pitch: 0.0 },
        Axis { dir: Vec3::Y, label: "Z", color: BLUE, yaw: FRAC_PI_2, pitch: FRAC_PI_2 },
        Axis { dir: Vec3::NEG_X, label: "", color: RED, yaw: PI, pitch: 0.0 },
        Axis { dir: Vec3::Z, label: "", color: GREEN, yaw: FRAC_PI_2, pitch: 0.0 },
        Axis { dir: Vec3::NEG_Y, label: "", color: BLUE, yaw: FRAC_PI_2, pitch: -FRAC_PI_2 },
    ]
}

/// `angle` moved by a whole number of turns to lie within half a turn of
/// `near`, so the camera takes the short way round.
fn nearest_turn(angle: f32, near: f32) -> f32 {
    near + (angle - near + PI).rem_euclid(TAU) - PI
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

impl Editor {
    /// Orbit (left drag) or pan (right drag) for a mouse move during a drag
    /// that started in the viewport or on the gizmo. True if the camera
    /// moved.
    pub fn drag_camera(&mut self, e: &MouseMoveEvent) -> bool {
        let Some((from, button)) = self.drag else { return false };
        if e.pressed_button.is_none() {
            self.drag = None;
            return false;
        }
        let d = e.position - from;
        let (dx, dy) = (f32::from(d.x), f32::from(d.y));
        if button == MouseButton::Right {
            // A metre of ground moves about as far on screen whatever the lens.
            let k = self.camera.half_height_m() * 0.0036;
            self.camera.pan(-dx * k, dy * k);
        } else {
            self.leave_axis_view();
            self.camera.orbit(dx * 0.006, dy * 0.006);
        }
        self.drag = Some((e.position, button));
        true
    }

    /// A mouse move anywhere in the window: carry on a camera drag.
    pub fn window_mouse_move(&mut self, e: &MouseMoveEvent, cx: &mut Context<Self>) {
        if self.drag.is_none() {
            return;
        }
        if e.pressed_button.is_none() {
            self.end_drag();
            return;
        }
        if let Some(grab) = &mut self.gizmo_grab
            && !grab.moved
        {
            let d = e.position - grab.start;
            if f32::from(d.x).abs() + f32::from(d.y).abs() > 3.0 {
                grab.moved = true;
                if grab.screen.is_some() {
                    crate::cursor::hide();
                    grab.hidden = true;
                }
            }
        }
        if self.drag_camera(e) {
            // Pinned: the cursor goes back to where the drag began, so the
            // next move is measured from there again.
            if let Some(grab) = &self.gizmo_grab
                && grab.hidden
                && let Some(screen) = grab.screen
            {
                crate::cursor::warp(screen);
                self.drag = Some((grab.start, MouseButton::Left));
            }
            cx.notify();
        }
    }

    /// The mouse button came up: stop dragging and bring the cursor back.
    pub fn end_drag(&mut self) {
        self.drag = None;
        if let Some(grab) = &mut self.gizmo_grab
            && grab.hidden
        {
            crate::cursor::show();
            grab.hidden = false;
        }
    }

    /// Advance a camera move; call once per frame before drawing.
    pub fn step_snap(&mut self, window: &mut Window) {
        let Some(snap) = &self.snap else { return };
        let t = (snap.started.elapsed().as_secs_f32() / SNAP_TIME.as_secs_f32()).min(1.0);
        if t >= 1.0 {
            self.camera = snap.to;
            self.snap = None;
            return;
        }
        let e = t * t * (3.0 - 2.0 * t);
        let (from, to) = (snap.from, snap.to);
        self.camera.yaw = mix(from.yaw, to.yaw, e);
        self.camera.pitch = mix(from.pitch, to.pitch, e);
        self.camera.target = from.target.lerp(to.target, e);
        self.camera.distance = from.distance * (to.distance / from.distance).powf(e);
        window.request_animation_frame();
    }

    fn move_camera(&mut self, mut to: Camera) {
        to.yaw = nearest_turn(to.yaw, self.camera.yaw);
        self.spinning = false;
        self.snap = Some(Snap { from: self.camera, to, started: Instant::now() });
    }

    /// Look along an axis. A perspective view turns orthographic for it, and
    /// orbiting by hand turns it back.
    fn look_along(&mut self, axis: &Axis) {
        let mut to = self.camera;
        to.yaw = axis.yaw;
        to.pitch = axis.pitch;
        if !to.ortho {
            to.ortho = true;
            self.auto_ortho = true;
        }
        self.move_camera(to);
    }

    /// Orbiting by hand leaves an orthographic view that an axis click
    /// turned on.
    pub fn leave_axis_view(&mut self) {
        self.snap = None;
        if self.auto_ortho {
            self.camera.ortho = false;
            self.auto_ortho = false;
        }
    }

    pub fn render_nav_gizmo(&self, p: Palette, cx: &Context<Self>) -> Div {
        let (right, up, forward) = self.camera.basis();
        let c = SIZE * 0.5;
        // Farthest first, so nearer ends draw over them.
        let mut placed: Vec<(usize, Axis, f32, f32, f32)> = axes()
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                let (x, y) = (c + a.dir.dot(right) * RADIUS, c - a.dir.dot(up) * RADIUS);
                let depth = a.dir.dot(forward);
                (i, a, x, y, depth)
            })
            .collect();
        placed.sort_by(|a, b| b.4.total_cmp(&a.4));

        let lines: Vec<(f32, f32, u32)> =
            placed.iter().filter(|(_, a, ..)| !a.label.is_empty()).map(|(_, a, x, y, _)| (*x, *y, a.color)).collect();
        let stems = canvas(
            |_, _, _| (),
            move |bounds, _, window, _| {
                let o = bounds.origin;
                for (x, y, color) in &lines {
                    let mut path = PathBuilder::stroke(px(2.0));
                    path.move_to(o + point(px(c), px(c)));
                    path.line_to(o + point(px(*x), px(*y)));
                    if let Ok(path) = path.build() {
                        window.paint_path(path, rgb(*color));
                    }
                }
            },
        )
        .absolute()
        .size_full();

        let ends = placed.into_iter().map(|(i, axis, x, y, _)| {
            let positive = !axis.label.is_empty();
            let d = if positive { 20.0 } else { 15.0 };
            let color = axis.color;
            div()
                .id(("nav-axis", i))
                .absolute()
                .left(px(x - d * 0.5))
                .top(px(y - d * 0.5))
                .size(px(d))
                .rounded_full()
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .map(|end| {
                    if positive {
                        end.bg(rgb(color))
                            .text_color(rgb(0x141414))
                            .text_size(px(11.0))
                            .font_weight(FontWeight::BOLD)
                            .hover(|s| s.border_2().border_color(rgb(0xffffff)))
                            .child(axis.label)
                    } else {
                        end.border_2().border_color(rgba((color << 8) | 0xcc)).bg(rgba((color << 8) | 0x33)).hover(
                            move |s| s.bg(rgb(color)),
                        )
                    }
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    // The end of a drag that started here orbits; it isn't a click.
                    if !this.gizmo_grab.take().is_some_and(|grab| grab.moved) {
                        this.look_along(&axes()[i]);
                    }
                    cx.notify();
                }))
        });

        let gizmo = div()
            .id("nav-gizmo")
            .relative()
            .size(px(SIZE))
            .rounded_full()
            .hover(|s| s.bg(rgba(0xffffff1f)))
            .occlude()
            .cursor_grab()
            // Drag anywhere on the gizmo to orbit, as in the viewport.
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, _| {
                    this.end_drag();
                    this.drag = Some((e.position, MouseButton::Left));
                    this.gizmo_grab = Some(GizmoGrab {
                        start: e.position,
                        screen: crate::cursor::location(),
                        moved: false,
                        hidden: false,
                    });
                }),
            )
            .child(stems)
            .children(ends);

        let ortho = self.camera.ortho;
        let buttons = div()
            .id("nav-buttons")
            .flex()
            .flex_col()
            .gap_0p5()
            .p_0p5()
            .rounded(px(8.0))
            .border_1()
            .border_color(rgb(p.border))
            .bg(rgba((p.panel << 8) | 0xe6))
            .occlude()
            .child(
                ui::button("nav-projection")
                    .ghost()
                    .icon(Icon::default().data(if ortho { ORTHO } else { PERSPECTIVE }))
                    .accessibility_label("Orthographic / perspective")
                    .tooltip(if ortho { "Orthographic (click for perspective)" } else { "Perspective (click for orthographic)" })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.camera.ortho = !this.camera.ortho;
                        this.auto_ortho = false;
                        cx.notify();
                    })),
            )
            .child(
                ui::button("nav-frame")
                    .ghost()
                    .icon(Icon::default().data(FRAME))
                    .accessibility_label("Frame terrain")
                    .tooltip("Frame terrain")
                    .on_click(cx.listener(|this, _, _, cx| {
                        let mut to = this.renderer.borrow().viewport.default_camera();
                        to.ortho = this.camera.ortho;
                        to.set_focal_length_mm(this.camera.focal_length_mm());
                        this.move_camera(to);
                        cx.notify();
                    })),
            );

        div()
            .absolute()
            .top(px(2.0))
            .right(px(2.0))
            .flex()
            .flex_col()
            .items_center()
            .gap_2()
            .child(gizmo)
            .child(buttons)
    }
}
