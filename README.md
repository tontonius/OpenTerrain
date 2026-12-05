# OpenTerrain

OpenTerrain is an open-source, node-based terrain generator for games, film, and
visualisation, built in Rust. Build a landscape from shapes and noise, carve it
with erosion and water, then use the resulting masks to drive colour and
vegetation. Edit the graph in a native macOS app or run it headlessly from the
command line.

[Quick start](#quick-start) · [Sample projects](#sample-projects) · [Contribute](#contribute) · [Roadmap](ROADMAP.md)

![The OpenTerrain editor showing a mountain with lakes and rivers in the 3D viewport, with the node graph below and the Inspector on the right](docs/images/openterrain-editor.jpeg)

**Early development.** The engine and CLI can be built from source today. The
GPUI editor is a prototype focused on Apple Silicon. See the [roadmap](ROADMAP.md)
for current priorities and known limitations.

## What you can build

- **Shape the landscape.** Combine mountains, ridges, canyons, islands, imported
  heightmaps, and procedural noise. Refine them with curves, warps, terraces,
  and rock strata.
- **Simulate natural processes.** Use hydraulic, thermal, fluvial, multiscale, and
  sediment transport erosion. Add rivers, lakes, coastlines, and snow.
- **Turn terrain into usable assets.** Use slope, flow, wetness, and other masks
  to drive colour and vegetation. Export heightmaps, colour maps, masks, normal
  maps, and placement points. The editor includes heightmap presets for Unreal
  Landscape and Unity Terrain.
- **Iterate in 3D.** Inspect the terrain, water, and colour in a real-time
  viewport. The engine caches intermediate results, supports tiled builds, and
  accelerates supported nodes with wgpu.

## Quick start

Clone the repository and run the commands below from its root.

```sh
git clone https://github.com/tontonius/OpenTerrain.git
cd OpenTerrain
```

### Render a heightmap from the CLI

The Rust workspace declares Rust **1.94 or newer**. This command builds the CLI
and writes a 16-bit PNG heightmap from the fluvial erosion node in the bundled
Alpine Valleys project. `--cpu` runs the graph without a GPU.

```sh
mkdir -p output
cargo run --release --locked -p openterrain-cli -- render \
  assets/samples/alpine_valleys.jlterrain output/alpine-height.png \
  --node n_0004 --port height --res 513 --png16 --cpu
```

The CLI can also create and edit graphs, inspect node types, validate projects,
and render 3D views with `shot`. The 3D renderer needs a compatible wgpu adapter,
even when graph evaluation runs on the CPU. Run `help` to browse the commands.

```sh
cargo run --release --locked -p openterrain-cli -- help
```

Projects use either `.jlterrain` (readable JSON for diffs and review) or
`.lterrain` (compact binary). Both the CLI and editor can open either format.
For scripted workflows, see the [CLI recipes](.claude/skills/openterrain/SKILL.md).

### Launch the macOS editor

On macOS, install the Xcode command-line tools and use `rustup` to pick up the
editor's pinned Rust **1.100.1** toolchain. Build and open the app from the
repository root.

```sh
./spikes/gpui-viewport/bundle.sh && open spikes/gpui-viewport/target/OpenTerrainM0.app
```

Open a project from **Samples**, select a node to preview its output, and change
its settings in the **Inspector**. Use **Export** to choose outputs, formats,
and build resolution.

## Sample projects

| Project | What to explore |
| --- | --- |
| [Alpine Valleys](assets/samples/alpine_valleys.jlterrain) | Compare fluvial and hydraulic erosion on the same mountain. |
| [Island Coast](assets/samples/island_coast.jlterrain) | Follow an island shape through shoreline erosion and water depth. |
| [Scottish Highlands](assets/examples/scottish_highlands.jlterrain) | Explore a larger graph with lochs, snow, vegetation, and colour. |

## Contribute

OpenTerrain is looking for collaborators. Whether you build landscapes, work on
simulation or rendering, or enjoy making tools easier to use, there are ways to
help.

- **Share a terrain.** Post a screenshot and a `.jlterrain` project. A small scene
  that shows what works or where a result breaks down is a great starting point.
- **Test a workflow.** Try a sample, an editor interaction, or an import into
  Unreal or Unity. In a bug report, include the commit, your OS and GPU, the
  steps to reproduce it, and a small project or screenshot if possible.
- **Improve the project.** Sample graphs, tutorials, editor fixes, export checks,
  GPU/CPU parity tests, and erosion experiments are all welcome. If you have a
  larger change in mind or want to collaborate on an area over time, open an
  issue describing what you'd like to work on.

[Browse issues](https://github.com/tontonius/OpenTerrain/issues) · [Open an issue](https://github.com/tontonius/OpenTerrain/issues/new)

### Develop locally

Build and test the Rust workspace from the repository root.

```sh
cargo build --release --locked
cargo test --release --locked
```

For pull requests, describe the change and how you checked it. Include a
before-and-after image for terrain or editor changes when it helps reviewers see
what changed. If you touch node behaviour or project files, read the compatibility
notes for [node schemas and outputs](tests/golden/README.md) and the
[project format](tests/format/README.md).

| Area | Where to start |
| --- | --- |
| Graph evaluation, caching, project files, and export | [`terrain-core`](crates/terrain-core) |
| Grids, seeds, and noise | [`terrain-field`](crates/terrain-field) |
| Erosion, hydrology, climate, and ecosystems | [`terrain-sim`](crates/terrain-sim) and [`terrain-nodes`](crates/terrain-nodes) |
| GPU evaluation and shaders | [`terrain-wgpu`](crates/terrain-wgpu) and [`shaders`](shaders) |
| 3D rendering and macOS editor | [`viewport`](crates/viewport) and [`gpui-viewport`](spikes/gpui-viewport) |
| Headless tooling | [`openterrain-cli`](crates/openterrain-cli) |

## Origins and license

OpenTerrain's engine starts from the [LibreTerrain](https://gitlab.com/libreterrain/libreterrain)
engine by EllisonDigital. OpenTerrain adds the wgpu backend, 3D viewport, GPUI
editor, CLI, and additional terrain nodes. See the [upstream notes](UPSTREAM.md)
for the fork point and the [third-party notices](THIRD_PARTY_NOTICES.md) for
attribution.

OpenTerrain is dual-licensed under [MIT](LICENSE-MIT) or
[Apache 2.0](LICENSE-APACHE), at your option.
