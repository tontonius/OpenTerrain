# terrain-wgpu

The engine's GPU backend on wgpu (Metal on macOS). `WgpuDevice` implements
`terrain_core::GpuDevice`, the trait that LibreTerrain's Godot app
implemented with Godot's RenderingDevice.

```rust
let gpu = terrain_core::Gpu::new(std::sync::Arc::new(terrain_wgpu::WgpuDevice::new()?));
let opts = terrain_core::EvalOptions { gpu: Some(&gpu), ..Default::default() };
```

## How it works

- **Kernels:** the engine's GLSL kernels (`shaders/`) are parsed with naga's
  GLSL frontend. Each pipeline's bind group layout is built from the storage
  buffers declared in naga's IR.
- **Parameters:** the 128-byte parameter block is a GLSL push-constant
  block, which wgpu calls immediate data (`Features::IMMEDIATES`).
- **Recording:** dispatches go into one command encoder. It is submitted at
  `flush`, at a download, or every 256 dispatches.
- **Errors:** wgpu validation and out-of-memory errors come back as
  `CoreError::Gpu`, so the evaluator falls back to the CPU instead of
  panicking.
- **Sharing a device:** `WgpuDevice::from_device` uses an already-open
  device, and `raw_buffer(id)` exposes a result's buffer, so a viewport on the
  same device can use results without a CPU round trip.

Changes the kernels needed for naga and WebGPU:

| Problem | Fix |
|---|---|
| `writeonly buffer` is not allowed in WebGPU | widened to read-write in naga's IR before compiling |
| naga's GLSL frontend lacks `uaddCarry` / `umulExtended` | `shaders/common/hash.glsl` rewritten with plain 32-bit maths (bit-identical) |
| naga's GLSL frontend lacks `precise` | stripped. Metal doesn't reorder the box blur's Kahan sums, and the parity tests confirm it |

## Parity

`cargo test -p terrain-wgpu` runs the engine's GPU-vs-CPU checks
(`terrain_nodes::gpu_check::check_all`, upstream only run inside Godot) on the
real device at 512².

**36 of 36 outputs pass:** all 13 GPU node types plus 23 parameter
variants. Most differ from the CPU by 1e-5 to 1e-7 of the value range.

The one tolerance change: thermal erosion's `debris` mask may have up to
0.001% of samples just past 1e-4. It is the difference of two nearly equal
heights, so f32 against f64 rounding shows. The heights themselves match to
about 1e-7.

## Speed

`cargo run --release -p terrain-wgpu --example bench`, Apple M5 Pro
(18-core CPU). Times are cold, best of three, and include uploading the input
and reading the result back. Single nodes are timed without the mountain that
feeds them.

| Node | 1024² CPU / GPU | 4096² CPU / GPU | Speed-up at 4096² |
|---|---|---|---|
| Thermal erosion, 200 s | 406 / 67 ms | 60.4 / 11.7 s | **5.1×** |
| Ridged, 12 octaves | 8.5 / 5.2 ms | 143 / 54 ms | 2.7× |
| Warp | 6.1 / 3.6 ms | 103 / 58 ms | 1.8× |
| Voronoi | 4.8 / 2.6 ms | 74 / 42 ms | 1.8× |
| fBm, 8 octaves | 3.4 / 6.8 ms | 57 / 38 ms | 1.5× |
| Blur 500 m | 2.3 / 4.4 ms | 42 / 59 ms | 0.7× |
| Curvature | 3.4 / 5.5 ms | 43 / 74 ms | 0.6× |
| Slope | 2.0 / 2.4 ms | 18 / 34 ms | 0.5× |

| Whole project | 4096² CPU / GPU |
|---|---|
| alpine_range (no erosion) | 773 / 642 ms (1.2×) |
| asterfall_crown (hydraulic + thermal) | 1732 / 1322 ms (1.3×) |
| river_coast (rivers, coast) | 1389 / 1518 ms (0.9×) |

What the numbers say:

- **Iterative simulations are where the GPU pays off.** Thermal erosion runs
  5–6× faster, so the M4 erosion work belongs on the GPU.
- **Cheap per-cell nodes lose on their own.** The 18-core CPU computes slope or
  blur faster than the data can be handed to the GPU and read back. They only
  win when their input is already on the GPU and the output stays there.
- **Whole projects barely move.** Their time goes to CPU-only nodes (terrain
  shapes, hydraulic erosion, rivers), plus a CPU/GPU hand-over around each
  GPU node.

## Next

- **Decide per node where it runs:** keep a cheap node on the CPU when its
  input is on the CPU.
- **Fewer read-backs:** skip the read-back when the next consumer is the
  viewport or another GPU node (the evaluator already keeps `Value::Gpu`).
- **More GPU nodes:** port the CPU-only heavy hitters, starting with
  erosion (M4).
- **Faster hand-over:** on unified memory, map buffers instead of copying
  through a staging buffer.
