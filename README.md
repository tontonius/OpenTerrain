# OpenTerrain

An open-source, node-based terrain generator, written in Rust and built to be
fast on Apple Silicon.

You build a landscape as a graph of nodes: shapes and noise for the base
relief, erosion and water simulations that weather it, then masks, colours
and vegetation on top. The result is heightmaps, masks and colour maps for
games, film and visualisation. Everything is open: the project format, the
engine, and a command-line tool that builds terrains without the editor.

> **Status: early and moving fast.** The engine and CLI work today. The
> editor is usable but still a prototype, and nothing is released yet. See
> [ROADMAP.md](ROADMAP.md).

## What it does

- **About 100 nodes**, in these groups:
  - **Terrain and shapes:** mountains, ridges, canyons, craters, dunes,
    islands and plateaus, plus primitives and imported heightmaps.
  - **Noise:** Perlin, simplex, value, fBm, ridged, billow, domain warp and
    Voronoi.
  - **Adjust and combine:** levels, curves, terraces, rock strata, warp,
    blur and sharpen; Combine and Insert merge terrains.
  - **Simulate:**
    - erosion (thermal, hydraulic, fluvial, multiscale, and transport
      erosion after McDonald & Cordonnier 2026);
    - water (lakes, rivers, sea and coasts);
    - snow, and sediments (sand, scree and snow settling on slopes).
  - **Surface detail:** rock fields, shattered rock floors, and scattered
    stamps.
  - **Data masks:** slope, aspect, curvature, flow, wetness, soil, climate,
    sun exposure and occlusion.
  - **Colour:** gradients, layered materials, and ground colours sampled
    from Copernicus Sentinel-2 satellite imagery. For sediment-like streaks,
    connect a heightfield and a colour map (such as SatMap) to **Colour Erosion**.
    Carry distance controls how far pigment travels and Strength controls the
    tint. An optional application mask, such as an erosion node's Deposition
    output, limits where the tint appears.
  - **Vegetation:** biome classification, ecosystem simulation and plant
    placement.
  - **Output:** normal maps, splat maps and packed masks.
- **GPU evaluation.** Noise, erosion, sediments and the heavier filters run as
  compute shaders on the GPU, through wgpu on Metal. Each one has a CPU
  reference implementation, and tests check that the two agree.
- **Resolution-independent results.** Parameters are in metres and degrees,
  so a quick 512² preview looks like the 4096² build.
- **Large builds.** A graph evaluates in tiles, up to 65,537² samples. Results
  are cached by content, so changing one node only re-evaluates what depends
  on it.
- **A real-time 3D viewport:** clipmap level of detail, shadows, sky, and
  water shaded by depth. It runs at 120 fps on a 4096² terrain.
- **An open project format.** `.lterrain` is compact binary, and `.jlterrain`
  is the same project as readable JSON, for diffs and review.

## The CLI

`openterrain` creates, edits, checks and renders projects with no window.
That makes it scriptable, and easy for AI agents to drive (see
[the agent skill](.claude/skills/openterrain/SKILL.md)).

```bash
# Build a terrain from scratch
cargo run --release -p openterrain-cli -- new output/demo.jlterrain --size 8192 --height 2000
cargo run --release -p openterrain-cli -- add output/demo.jlterrain terrain.mountain
cargo run --release -p openterrain-cli -- add output/demo.jlterrain simulate.multiscale --from n_0001
cargo run --release -p openterrain-cli -- shot output/demo.jlterrain output/demo.png --node n_0002 --res 2048

# Explore the nodes, and render an existing project
cargo run --release -p openterrain-cli -- nodes --search erosion
cargo run --release -p openterrain-cli -- shot tests/format/v1/river_coast.lterrain output/river.png --node n_0006 --res 4096
```

Run `openterrain help` for every command:
- `new`, `add`, `connect`, `set` and `export` edit a project;
- `validate` and `stats` check one;
- `render` writes an image of any output;
- `shot` renders a 3D view.

## The editor

The editor is a native macOS app built with GPUI, the UI framework of the Zed
editor.
The 3D viewport sits on top, the node graph below, and the selected node's
settings beside them. It evaluates in the background, so dragging a slider
never blocks the UI. It lives in [`spikes/gpui-viewport`](spikes/gpui-viewport),
pins Rust 1.100.1, and is built and launched with:

```bash
spikes/gpui-viewport/bundle.sh && open spikes/gpui-viewport/target/OpenTerrainM0.app
```

## Building

- **Engine and CLI:** stable Rust 1.94 or newer, and `cargo build --release`.
  GPU evaluation and `shot` need a wgpu-capable GPU. Without one, nodes
  evaluate on the CPU (`--cpu` forces it).
- **Editor:** macOS (Apple Silicon is the target).
- **Tests:** `cargo test --release`.

## Layout

| Path | What it is |
|---|---|
| `crates/terrain-field` | Grids, point sets, noise, seeds |
| `crates/terrain-sim` | Simulations: erosion, sediments, hydrology, ecosystems |
| `crates/terrain-core` | Node graph, evaluator, cache, tiling, project files, export |
| `crates/terrain-nodes` | The node library |
| `crates/terrain-wgpu` | Runs the engine's GPU kernels through wgpu |
| `crates/viewport` | The real-time 3D terrain renderer |
| `crates/openterrain-cli` | The `openterrain` command-line tool |
| `shaders/` | GPU compute kernels (GLSL and WGSL) |
| `spikes/gpui-viewport` | The editor app |
| `assets/` | Example projects, test scenes and the satellite colour library |

## Origins

The engine (graph evaluation, caching, tiling, project files, export and the
first node library) is forked from
[LibreTerrain](https://gitlab.com/libreterrain/libreterrain). See
[UPSTREAM.md](UPSTREAM.md) for what was taken and what has changed since.
OpenTerrain adds the GPU backend, the viewport, the editor, the CLI, and the
newer erosion, water and surface nodes.

## License

MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE). Work this project includes or derives
from is credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
