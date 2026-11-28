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
| `terrain-wgpu` | wgpu `GpuDevice` and OpenTerrain's GPU erosion (to do) |
| `viewport` | Real-time wgpu terrain renderer (to do) |
| `openterrain-cli` | Headless `openterrain` binary |

## Try it

```bash
cargo run --release -p openterrain-cli -- info tests/format/v1/river_coast.lterrain
cargo run --release -p openterrain-cli -- render tests/format/v1/river_coast.lterrain output/river.png --res 2048 --node n_0006 --port height
```

## Roadmap

1. Spike: show a wgpu texture inside a GPUI view on macOS at 120 fps (fallback: egui).
2. `terrain-wgpu`: run the existing GPU nodes on wgpu.
3. Viewport on the shared wgpu device.
4. GPU erosion without grid-aligned artifacts.

## License

MIT OR Apache-2.0, at your option. See [LICENSE-MIT](LICENSE-MIT) and
[LICENSE-APACHE](LICENSE-APACHE).
