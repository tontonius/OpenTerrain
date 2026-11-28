//! M0 spike: a wgpu terrain viewport inside a GPUI window on macOS.
//!
//! wgpu renders into a plain `NSView` that GPUI hosts with `NativeView`.
//! GPUI composites its own content over that view, so the transparent layer
//! on top takes mouse input for the orbit camera and draws the stats overlay.

mod renderer;

use std::cell::RefCell;
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState};
use gpui_kit::*;
use objc2::rc::Retained;
use objc2::{MainThreadMarker, MainThreadOnly as _};
use objc2_app_kit::NSView;
use objc2_foundation::{NSPoint, NSRect, NSSize};

use renderer::{Camera, Heightfield, Lighting, Renderer};

/// Sample projects: (label, file, node, port).
const SAMPLES: &[(&str, &str, &str, &str)] = &[
    ("River coast", "tests/format/v1/river_coast.lterrain", "n_0006", "height"),
    ("Asterfall crown", "tests/format/v1/asterfall_crown.lterrain", "n_0016", "height"),
    ("Alpine range", "tests/format/v1/alpine_range.lterrain", "n_000d", "out"),
];
const RESOLUTION: u32 = 1024;

fn load_sample(index: usize) -> anyhow::Result<(Heightfield, Duration)> {
    let (_, file, node, port) = SAMPLES[index];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let registry = terrain_nodes::registry();
    let (project, _) = terrain_core::Project::load(&root.join(file), &registry)?;
    let spec = terrain_core::GridSpec::full_world(&project.world, RESOLUTION)?;
    let start = Instant::now();
    let outputs = terrain_core::evaluate_node(
        &project.graph,
        &registry,
        &project.world,
        spec,
        node,
        &Default::default(),
    )?;
    let took = start.elapsed();
    let grid = outputs
        .get(port)
        .ok_or_else(|| anyhow::anyhow!("{node} has no output {port}"))?
        .grid();
    Ok((
        Heightfield {
            res: RESOLUTION,
            heights: grid.data.clone(),
            size: project.world.size_m[0] as f32,
        },
        took,
    ))
}

struct Viewport {
    renderer: Rc<RefCell<Renderer>>,
    native: NativeView,
    _ns_view: Retained<NSView>,
    camera: Camera,
    drag_from: Option<Point<Pixels>>,
    spinning: bool,
    last_spin: Option<Instant>,
    sun_azimuth: Entity<SliderState>,
    sun_elevation: Entity<SliderState>,
    exaggeration: Entity<SliderState>,
    sample: usize,
    eval_time: Duration,
    /// Smoothed frame interval, for the overlay.
    avg_interval: f32,
    error: Option<String>,
    bench: Option<Bench>,
}

/// `OT_BENCH_SECS=N`: spin for N seconds, print frame timings, quit.
struct Bench {
    seconds: f32,
    started: Option<Instant>,
    intervals_ms: Vec<f32>,
    cpu_ms: Vec<f32>,
}

impl Bench {
    fn from_env() -> Option<Self> {
        let seconds = std::env::var("OT_BENCH_SECS").ok()?.parse().ok()?;
        Some(Self { seconds, started: None, intervals_ms: Vec::new(), cpu_ms: Vec::new() })
    }

    fn report(&self, size: (u32, u32)) {
        let mut sorted = self.intervals_ms.clone();
        sorted.sort_by(f32::total_cmp);
        let pct = |p: f32| sorted[((sorted.len() - 1) as f32 * p) as usize];
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        let over = |ms: f32| sorted.iter().filter(|&&v| v > ms).count();
        println!(
            "bench: {} frames at {}x{} px over {:.1} s\n  \
             frame interval ms: mean {:.2}  p50 {:.2}  p95 {:.2}  p99 {:.2}  max {:.2}  ({:.0} fps)\n  \
             frames > 8.33 ms: {}   > 16.7 ms: {}\n  \
             wgpu encode+present ms: mean {:.2}  max {:.2}",
            sorted.len(),
            size.0,
            size.1,
            self.seconds,
            mean(&sorted),
            pct(0.5),
            pct(0.95),
            pct(0.99),
            sorted[sorted.len() - 1],
            1000.0 / mean(&sorted),
            over(8.34),
            over(16.7),
            mean(&self.cpu_ms),
            self.cpu_ms.iter().copied().fold(0.0, f32::max),
        );
    }
}

impl Viewport {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mtm = MainThreadMarker::new().expect("GPUI runs windows on the main thread");
        let rect = NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(800.0, 600.0));
        let ns_view = NSView::initWithFrame(NSView::alloc(mtm), rect);
        ns_view.setWantsLayer(true);
        let ptr = NonNull::new(Retained::as_ptr(&ns_view) as *mut _).expect("view pointer");

        // SAFETY: `_ns_view` keeps the view alive as long as the renderer.
        let mut renderer = unsafe { Renderer::new(ptr) }.expect("wgpu renderer");
        let (field, eval_time) = load_sample(0).expect("load sample project");
        renderer.set_heightfield(&field);
        // SAFETY: the view is live and in no other view hierarchy.
        let native = unsafe { NativeView::new(ptr, window, cx) }.expect("native views need macOS");
        native.set_background(rgb(0xb8cce4), cx);

        let slider = |min: f32, max: f32, value: f32, cx: &mut Context<Self>| {
            let state = cx.new(|_| SliderState::new().min(min).max(max).step(0.1).default_value(value));
            cx.subscribe(&state, |_, _, _: &SliderEvent, cx| cx.notify()).detach();
            state
        };
        let bench = Bench::from_env();
        Self {
            spinning: bench.is_some(),
            bench,
            renderer: Rc::new(RefCell::new(renderer)),
            native,
            _ns_view: ns_view,
            camera: Camera::default(),
            drag_from: None,
            last_spin: None,
            sun_azimuth: slider(0.0, 360.0, 300.0, cx),
            sun_elevation: slider(2.0, 80.0, 25.0, cx),
            exaggeration: slider(0.5, 4.0, 1.5, cx),
            sample: 0,
            eval_time,
            avg_interval: 0.0,
            error: None,
        }
    }

    fn lighting(&self, cx: &App) -> Lighting {
        Lighting {
            sun_azimuth_deg: self.sun_azimuth.read(cx).value().start(),
            sun_elevation_deg: self.sun_elevation.read(cx).value().start(),
            exaggeration: self.exaggeration.read(cx).value().start(),
        }
    }

    fn select_sample(&mut self, index: usize, cx: &mut Context<Self>) {
        match load_sample(index) {
            Ok((field, took)) => {
                self.renderer.borrow_mut().set_heightfield(&field);
                self.sample = index;
                self.eval_time = took;
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
        cx.notify();
    }
}

fn labelled(label: &str, value: String, slider: &Entity<SliderState>) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .justify_between()
                .text_sm()
                .child(label.to_string())
                .child(div().text_color(rgb(0x8a8f98)).child(value)),
        )
        .child(Slider::new(slider))
}

impl Render for Viewport {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.spinning {
            let now = Instant::now();
            if let Some(last) = self.last_spin {
                self.camera.yaw += (now - last).as_secs_f32() * 0.4;
            }
            self.last_spin = Some(now);
            window.request_animation_frame();
        } else {
            self.last_spin = None;
        }

        let lighting = self.lighting(cx);
        let camera = self.camera;
        let stats = self.renderer.borrow().stats;
        let interval_ms = stats.interval.as_secs_f32() * 1000.0;
        if interval_ms > 0.0 && interval_ms < 200.0 {
            self.avg_interval = if self.avg_interval == 0.0 {
                interval_ms
            } else {
                self.avg_interval * 0.9 + interval_ms * 0.1
            };
        }
        if let Some(bench) = &mut self.bench {
            let now = Instant::now();
            let started = *bench.started.get_or_insert(now);
            // Skip the first half second while the window settles.
            if (now - started).as_secs_f32() > 0.5 && interval_ms > 0.0 {
                bench.intervals_ms.push(interval_ms);
                bench.cpu_ms.push(stats.cpu.as_secs_f32() * 1000.0);
            }
            if (now - started).as_secs_f32() > bench.seconds + 0.5 && !bench.intervals_ms.is_empty() {
                bench.report(stats.size);
                self.bench = None;
                cx.quit();
            }
        }
        let fps = if self.spinning && self.avg_interval > 0.0 { 1000.0 / self.avg_interval } else { 0.0 };
        let overlay_text = format!(
            "{}  ·  {}×{} px\nencode+present {:.2} ms  ·  {}\n{} at {RESOLUTION}² evaluated in {} ms (CPU)",
            self.renderer.borrow().adapter_name,
            stats.size.0,
            stats.size.1,
            stats.cpu.as_secs_f32() * 1000.0,
            if self.spinning { format!("{fps:.0} fps ({:.2} ms/frame)", self.avg_interval) } else { "idle (renders on change)".into() },
            SAMPLES[self.sample].0,
            self.eval_time.as_millis(),
        );

        let renderer = self.renderer.clone();
        let viewport = div()
            .relative()
            .flex_1()
            .h_full()
            .child(self.native.clone())
            .child(
                div()
                    .id("viewport-input")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, e: &MouseDownEvent, _, _| this.drag_from = Some(e.position)),
                    )
                    .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, _| this.drag_from = None))
                    .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| {
                        let (Some(from), Some(MouseButton::Left)) = (this.drag_from, e.pressed_button) else {
                            return;
                        };
                        let d = e.position - from;
                        this.camera.yaw += f32::from(d.x) * 0.006;
                        this.camera.pitch = (this.camera.pitch + f32::from(d.y) * 0.006).clamp(0.05, 1.5);
                        this.drag_from = Some(e.position);
                        cx.notify();
                    }))
                    .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| {
                        let dy = f32::from(e.delta.pixel_delta(px(16.0)).y);
                        this.camera.distance = (this.camera.distance * (1.0 - dy * 0.004)).clamp(0.4, 8.0);
                        cx.notify();
                    }))
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, _, window, _| {
                                let scale = window.scale_factor();
                                let w = (f32::from(bounds.size.width) * scale).round() as u32;
                                let h = (f32::from(bounds.size.height) * scale).round() as u32;
                                if let Err(e) = renderer.borrow_mut().render(w, h, camera, lighting) {
                                    eprintln!("frame skipped: {e}");
                                }
                            },
                        )
                        .size_full(),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_3()
                            .left_3()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .bg(hsla(0.0, 0.0, 0.0, 0.55))
                            .text_color(rgb(0xffffff))
                            .text_xs()
                            .font_family("Menlo")
                            .whitespace_normal()
                            .children(overlay_text.lines().map(|l| div().child(l.to_string())).collect::<Vec<_>>()),
                    ),
            );

        let mut samples = div().flex().flex_col().gap_1();
        for (i, (label, ..)) in SAMPLES.iter().enumerate() {
            let mut button = Button::new(("sample", i)).label(*label).on_click(cx.listener(move |this, _, _, cx| {
                this.select_sample(i, cx)
            }));
            if i == self.sample {
                button = button.primary();
            }
            samples = samples.child(button);
        }

        let panel = div()
            .w(px(280.0))
            .h_full()
            .flex()
            .flex_col()
            .gap_4()
            .p_4()
            .bg(rgb(0x1d1f23))
            .text_color(rgb(0xe6e6e6))
            .child(div().text_lg().child("OpenTerrain · M0"))
            .child(div().text_sm().text_color(rgb(0x8a8f98)).child("Project"))
            .child(samples)
            .child(labelled("Sun azimuth", format!("{:.0}°", lighting.sun_azimuth_deg), &self.sun_azimuth))
            .child(labelled("Sun elevation", format!("{:.0}°", lighting.sun_elevation_deg), &self.sun_elevation))
            .child(labelled("Vertical exaggeration", format!("{:.1}×", lighting.exaggeration), &self.exaggeration))
            .child(
                Button::new("spin")
                    .label(if self.spinning { "Stop spinning" } else { "Spin (measure fps)" })
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.spinning = !this.spinning;
                        cx.notify();
                    })),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(0x8a8f98))
                    .child("Drag to orbit, scroll to zoom."),
            )
            .children(self.error.clone().map(|e| div().text_xs().text_color(rgb(0xff6b6b)).child(e)));

        div().flex().size_full().child(panel).child(viewport)
    }
}

fn main() {
    gpui_kit::application().run(|cx| {
        gpui_kit::init(cx);
        let bounds = Bounds::centered(None, size(px(1400.0), px(900.0)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some("OpenTerrain M0".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| Viewport::new(window, cx)))
            .expect("open window");
        cx.activate(true);
    });
}
