# OpenTerrain

An open-source, node-based terrain generator in Rust, built to be fast on
Apple Silicon.

The engine (graph evaluation, caching, tiling, project files, export and the
current node library) is forked from LibreTerrain; see [UPSTREAM.md](UPSTREAM.md).

## Layout

| Crate | Role |
|---|---|
| `terrain-field` | Grids, point sets, noise, seeds (forked) |
| `terrain-sim` | Erosion, hydrology, ecosystems (forked) |
| `terrain-core` | Node graph, evaluator, cache, tiling, project files, export, `GpuDevice` trait (forked) |
| `terrain-nodes` | Node library (forked) |
| `terrain-wgpu` | wgpu `GpuDevice`: runs the engine's GPU nodes on Metal |
| `viewport` | Real-time wgpu terrain renderer: clipmap LOD, shadows, sky |
| `openterrain-cli` | Headless `openterrain` binary |

## Try it

```bash
cargo run --release -p openterrain-cli -- info tests/format/v1/river_coast.lterrain
cargo run --release -p openterrain-cli -- render tests/format/v1/river_coast.lterrain output/river.png --res 2048 --node n_0006 --port height
cargo run --release -p openterrain-cli -- shot tests/format/v1/river_coast.lterrain output/shot.png --res 4096 --node n_0006 --port height
```

The CLI can also build and check projects without the GUI: `nodes` (catalogue),
`new` / `add` / `connect` / `set` / `export` (edit), `validate` and `stats`.
Run `openterrain help` for all commands. Agents working in this repo should
follow [.claude/skills/openterrain/SKILL.md](.claude/skills/openterrain/SKILL.md).

The interactive app (GPUI, macOS) lives in [spikes/gpui-viewport](spikes/gpui-viewport/README.md).

## Roadmap

See [ROADMAP.md](ROADMAP.md). Done so far: M0 (wgpu inside GPUI), M1 (GPU
nodes on wgpu) and M2 (4096² viewport at 120 fps).

## License

MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE).
