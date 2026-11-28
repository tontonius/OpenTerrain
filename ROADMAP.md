# OpenTerrain roadmap

**Goal:** erosion that looks as good as Gaea's, an editor that responds as fast as
Zed, and everything open: the file format, the CLI, and running without the UI.
The forked engine (see [UPSTREAM.md](UPSTREAM.md)) already covers graph
evaluation, caching, tiling and export, so the work goes into erosion quality,
speed, and how the editor feels.

## Milestones

### M0: GPUI test (1–2 weeks). The first decision point. ✅ Passed

**Result (2026-11-28):** steady 120 fps at 2240×1800 inside GPUI, using
gpui-pre's `NativeView` instead of IOSurface sharing. GPUI stays as the UI
framework. Details in [spikes/gpui-viewport](spikes/gpui-viewport/README.md).

- Show a wgpu-rendered texture inside a GPUI window at 120 fps, with resizing
  and mouse/keyboard input working.
- On macOS, GPUI renders with Metal, so frames pass from wgpu to GPUI through
  IOSurface.
- **Done when:** a heightfield you can orbit sits inside a GPUI panel with a
  frame time under 8 ms. If that fails, use egui instead.

### M1: GPU backend (2–3 weeks). ✅ Done

**Result (2026-11-28):** `terrain-wgpu` runs all engine kernels on Metal,
and all 36 GPU-vs-CPU parity checks pass under `cargo test`.
- Thermal erosion runs 5–6× faster than the 18-core CPU, and heavy noise
  about 2×.
- Cheap per-cell nodes are slower alone, because the hand-over dominates.
- Whole projects are 0.9–1.3×, because their time goes to CPU-only nodes.

Details in [crates/terrain-wgpu](crates/terrain-wgpu/README.md).

- `terrain-wgpu` implements `terrain_core::GpuDevice`, so the existing GLSL
  kernels run on Metal (compiled through naga, or ported to WGSL).
- Tests that check GPU results match the CPU versions within tolerance, and
  benchmarks of the two.
- **Done when:** every GPU node passes its parity test on Apple Silicon.

### M2: Viewport (3–4 weeks). ✅ Target met

**Result (2026-11-28):** the `viewport` crate renders a 4096² terrain at a
steady 120 fps (2240×1800, shadows on, p99 9.7 ms) inside the GPUI app.
- Geometry clipmaps, a GPU height mipmap and a compute shadow map.
- One wgpu device is shared with `terrain-wgpu`, so GPU-evaluated heights
  never leave the GPU.
- The material, edges and anti-aliasing are still basic (see
  [crates/viewport](crates/viewport/README.md)).

- One wgpu device shared by compute and rendering.
- A clipmap terrain mesh, a material built from the graph's splat and colour
  outputs, sun shadows, sky, and an orbit camera.
- **Done when:** a 4096² terrain renders at 120 fps.

### M3: Editor MVP (4–6 weeks)
- Node graph canvas, a panel for editing node settings, save/load, and export.
- Low-resolution previews while a slider is dragged, full resolution when it's
  released.
- A new edit cancels work still in flight; undo works (`history.rs` upstream).
- **Done when:** alpine_range can be rebuilt from scratch in the UI, and
  dragging a slider takes under 50 ms at preview resolution.

### M4: Erosion. What sets OpenTerrain apart; runs alongside everything else. 🚧 In progress

**Status (2026-11-28): first slice built, look not there yet.**

Built:
- **`simulate.fluvial`** (GPU kernel plus CPU reference):
  - multiple-flow-direction routing;
  - parallel lake filling;
  - implicit stream-power erosion with a channel threshold;
  - rock strata evaluated inside the loop, slumping angle by rock type, creep
    and uplift;
  - Flow, Wear, Deposition, Strata and Rock masks.
- **Speed and parity:** 6× faster on the GPU than the CPU, matching to ~1e-6
  on identical inputs.
- **Viewport:** colours from the masks (banded rock, sediment, channels,
  water) and a snowline setting.
- **Samples and diagnostics:** `assets/samples/`, and the `fluvial_health`
  example for checking the drainage network.

**Diagnosis (2026-11-28, second pass):**
- The flat, blotchy results were mostly **badly scaled defaults**. Soil creep
  (0.01 m²/yr) smoothed away every gully, the channel threshold (2 ha) was 10×
  too high, and slumping started at 32°.
- New defaults (creep 0.002, threshold 2,000 m², soft-rock angle 40°,
  erosion 3) give dense radial gullies to the summit of a cone
  (`assets/samples/cone.jlterrain`), similar in character to the
  McDonald & Cordonnier reference.
- **Uplift with fixed edges** builds relief faster than rivers can cut back
  into a wide plateau in 1 Myr, and the lake solver then traps rain (it
  raises lakes only ~1.6 mm per pass). The canyon sample now uses base-level
  fall (a plateau beside a low outlet) instead.

Still missing compared with the references:
- sediment transport: braided rivers, fans, deltas;
- texture finer than the simulation cell;
- a lake solver that keeps up with uplift.


- Reference scenes with golden images, so changes in quality can be measured.
- On the GPU:
  - multiple-flow-direction routing, which removes the staircase artifacts;
  - shallow-water (virtual-pipe) hydraulics with sediment;
  - particle erosion for fine detail.
- Rock layering and hardness, and sediment fans.
- **Done when:** side-by-sides against Gaea-style reference images hold up,
  with no grid-aligned artifacts.
- Can start straight away without a UI: prototype on the CPU in `terrain-sim`
  and compare results with `openterrain render`.

### M5: Release 0.1
- Final name and icon; a signed, notarized macOS build.
- Presets and docs.
- Export helpers for Unreal, Unity and Blender; CI.

## Risks
- **GPUI:** embedding a viewport may not work on macOS, and Zed changes GPUI
  without considering outside users. M0 settles the first part early.
- **Upstream drift:** the fork will diverge from LibreTerrain over time.
  UPSTREAM.md records the fork point so changes can be brought over by hand.
- **Erosion quality:** genuinely hard, and the long pole.
- **Scope creep:** the vegetation and ecology nodes came with the fork; hide
  them in 0.1.

## Decisions to make
- Whether "OpenTerrain" is the final name.
- ~~GPUI or egui (after M0).~~ GPUI, via gpui-kit / gpui-pre.
- Whether vegetation is part of 0.1.
