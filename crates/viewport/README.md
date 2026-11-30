# viewport

OpenTerrain's real-time terrain renderer on wgpu. It records into the caller's
command encoder and draws into any texture view, so a UI host (the GPUI
spike, the `openterrain shot` command, tests) only supplies the target.

![asterfall_crown at 4096², rendered headless by `openterrain shot`](shot-asterfall.png)

## What it does

- **Geometry clipmaps.** Nested 256 × 256-cell rings around the camera, each
  twice as coarse as the last: 6 levels and about 0.6 M triangles for a 4096²
  heightfield. Every ring's index buffer is built once; there are 9 variants
  for where the finer ring sits inside it. Vertices are generated in the
  shader, so there's no vertex buffer.
- **No cracks or popping.** Near its edge each ring slides its odd vertices
  onto the next ring's grid, and blends its height towards the next mip.
  Neighbouring rings therefore meet exactly.
- **A height mipmap built on the GPU** (2 × 2 averages). Distant rings and
  normals sample the mip that fits their footprint, so they don't alias.
- **Shadow map** (up to 2048²) from a compute pass. It marches towards the
  sun, reads coarser mips further out, and gives a soft edge. It is
  recomputed only when the sun, the heights or the exaggeration change.
- **Shading:**
  - a slope- and height-based material, or an albedo map from the graph
    (`set_albedo`);
  - hemisphere sky light, an analytic sky and height-dependent haze;
  - ACES tone mapping and reversed infinite depth.
- **Heights from the CPU or the GPU.** `set_heightfield_from_buffer` takes a
  storage buffer on the same device, for example a `terrain-wgpu` result, so a
  GPU-evaluated terrain reaches the screen without a read-back.

The device needs `viewport::REQUIRED_FEATURES` (32-bit float filtering).
Combine it with `terrain_wgpu::WgpuDevice::device_descriptor` to share one
device between compute and rendering.

## Performance

M5 Pro, 2240×1800 device pixels inside the GPUI window, camera spinning,
shadows on (`OT_BENCH_SECS=8` in `spikes/gpui-viewport`):

| Heightfield | Mean | p99 | Frames > 16.7 ms | wgpu encode + present |
|---|---|---|---|---|
| 4096², evaluated on the GPU (heights stay on the GPU) | 8.33 ms (120 fps) | 9.7 ms | 1 / 961 | 0.47 ms |
| 2048², evaluated on the CPU | 8.33 ms (120 fps) | 9.5 ms | 1 / 720 | 0.55 ms |
| 4096² with the sun moving every frame (shadow map recomputed each frame) | 8.33 ms (120 fps) | 8.8 ms | 0 / 721 | 6.8 ms |

The last row leaves the GPU little headroom. Dragging the sun slider is fine
at 120 fps, but a slower Mac would drop frames there.

## Known gaps

- **Material:** placeholder colours. There are no detail textures, water or
  vegetation, and colour maps aren't wired into the GPUI app yet.
- **Terrain edges:** a hard cut. There are no skirts or an infinite ground
  plane.
- **Square heightfields only.**
- **Off-terrain detail:** when the camera is far outside the terrain, the
  finest rings are clamped to its edge rather than culled.
- **Anti-aliasing:** none (no MSAA or TAA), and the ambient light has no
  occlusion.

## Try it

```bash
cargo run --release -p openterrain-cli -- shot tests/format/v1/asterfall_crown.lterrain output/shot.png \
  --res 4096 --node n_0016 --port height --gpu --exaggeration 2 --pitch 22 --zoom 1.4
```
