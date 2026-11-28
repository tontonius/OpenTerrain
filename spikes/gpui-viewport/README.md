# GPUI app spike

> **Update (M2):** the spike now hosts the `viewport` crate (clipmap LOD,
> shadow map, sky) on one wgpu device shared with `terrain-wgpu`. It has
> controls for resolution (1024–4096²), CPU or GPU evaluation, panning and
> shadows. It holds 120 fps at 4096²; see
> [crates/viewport](../../crates/viewport/README.md).
> `OT_RES=4096 OT_GPU=1 OT_BENCH_SECS=8` benchmarks it, and `OT_BENCH_SUN=1`
> also moves the sun every frame.
>
> ![The app at M2](screenshot-m2.jpg)
>
> The M0 write-up follows.

# M0 spike: wgpu terrain inside a GPUI window

**Result: passed.** A wgpu-rendered heightfield runs inside a GPUI window on
macOS at a steady 120 fps, with GPUI UI drawn on top of it and handling its
input.

![Asterfall crown in the spike](screenshot.jpg)

## How it works

GPUI's own Metal renderer can't display an arbitrary wgpu texture on macOS:

- `surface()` only takes YUV 4:2:0 `CVPixelBuffer`s, because it was built for
  Zed's screen sharing.
- `gpui_interop` has no macOS backend yet.

But `gpui-pre` (the GPUI line that gpui-kit 0.11 builds on) has
**`NativeView`**, which hosts a real `NSView` inside the window. So:

1. Create a plain layer-backed `NSView`.
2. Point a wgpu `Surface` at it. wgpu adds its own `CAMetalLayer`.
3. Hand the view to GPUI with `NativeView::new`. GPUI positions it and
   composites its own content over it.
4. A transparent GPUI `div` over the viewport takes mouse input (orbit, zoom).
   Its `canvas` paint callback renders the wgpu frame at the element's exact
   device-pixel size.
5. A GPUI text overlay sits on the 3D view to prove that UI can draw over it.

There are no copies and no colour conversion, and wgpu presents on its own
layer.

## Numbers

MacBook Pro M5 Pro, 2240×1800 device pixels, 1024² heightfield,
1M-vertex grid, spinning camera, `OT_BENCH_SECS=6`.

| Variant | Mean | p95 | p99 | Frames > 16.7 ms | wgpu encode + present |
|---|---|---|---|---|---|
| Shadows ray-marched per pixel (first try) | 9.76 ms (103 fps) | 17.1 ms | 24.7 ms | 60 / 615 | 6.6 ms |
| No shadows | 8.33 ms (120 fps) | 9.1 ms | 9.5 ms | 0 / 720 | 2.5 ms |
| **Shadow map from a compute pass, rerun only when the sun or heights change** | **8.33 ms (120 fps)** | **9.2 ms** | **9.6 ms** | **0 / 721** | **0.48 ms** |

The first try was bound by the per-pixel shadow ray-march on the GPU. GPUI and
the embedding added no measurable cost. The idle viewport renders only when
something changes.

## Checked by hand

- Switching sample projects re-evaluates the graph on the CPU and uploads the
  new heights.
- Dragging orbits the camera, and scrolling zooms.
- The sun slider moves the shadows straight away.
- GPUI buttons and sliders work while the viewport is showing.

**Not checked:** live window resizing (the code reconfigures the surface from
the element's bounds each frame), and multiple monitors with different scale
factors.

## Caveats and follow-ups

- **GPUI ecosystem split.** gpui-kit and gpui-component use `gpui-pre`
  (a snapshot of Zed's GPUI), not crates.io `gpui` 0.2. `NativeView` is a
  `gpui-pre` feature: pin it, and expect to follow that line.
- **Toolchain.** `gpui-pre` 0.3.14 needs a newer Rust than 1.95, so this folder
  pins 1.100.1 in `rust-toolchain.toml`. The engine workspace still builds on
  1.95.
- `NativeView` is macOS-only. Linux and Windows would need another path later
  (`gpui_interop` handles those).
- Visuals are placeholder: hazy lighting, nearest-texel normals, a flat
  snowline. The M2 viewport work replaces them.
- Evaluating the graph blocks the UI (about 0.05–0.7 s at 1024²). The M3
  editor needs that on a background thread.

## Run it

```bash
./bundle.sh && open target/OpenTerrainM0.app
```

Benchmark (spins for N seconds, prints timings, quits):

```bash
OT_BENCH_SECS=6 ./target/OpenTerrainM0.app/Contents/MacOS/gpui-viewport-spike
```

`OT_NO_SHADOWS=1` turns shadows off. `bundle.sh` wraps the binary in a
minimal `.app` so macOS treats it as a normal application.
