//! GPU compute on wgpu (Metal on macOS).
//!
//! Planned:
//! - `WgpuDevice`: implements [`terrain_core::GpuDevice`] so the forked
//!   evaluator runs its GPU nodes on wgpu instead of Godot's RenderingDevice.
//!   The upstream kernels are GLSL with a 128-byte push-constant block; either
//!   compile them through naga's GLSL frontend or port them to WGSL with the
//!   parameters in a uniform buffer.
//! - The same `wgpu::Device` is shared with the `viewport` crate, so a node's
//!   output can be displayed without a round trip through the CPU.
//! - OpenTerrain's own erosion kernels (shallow-water / particle hydraulics,
//!   multiple-flow-direction routing) live here, each with a CPU reference
//!   implementation in the engine crates for tests.
