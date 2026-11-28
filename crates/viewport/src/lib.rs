//! Real-time terrain viewport on wgpu.
//!
//! Planned: heightfield rendering with clipmap LOD, a PBR-lite terrain
//! material driven by the graph's masks, sun shadows and a sky. It renders
//! into a texture owned by the shared wgpu device so any UI host (GPUI via
//! IOSurface, or egui) can composite it.
