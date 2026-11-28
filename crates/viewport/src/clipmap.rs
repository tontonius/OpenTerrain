//! Geometry clipmap index buffers and per-frame level placement.
//!
//! Every level is the same grid of `GRID_N` × `GRID_N` cells, centred on the
//! camera and spaced `2^level` heightmap texels apart. Level 0 is drawn whole.
//! Every coarser level is drawn as a ring with a hole where the next finer
//! level is.
//!
//! The finer level is snapped to half the coarser level's snapping step, so
//! the hole sits up to one coarse cell off-centre in each axis. That gives 3 ×
//! 3 ring variants, built once. Vertices are generated from `vertex_index` in
//! the shader, so no vertex buffer is needed.
//!
//! Near its outer edge each level morphs its odd vertices onto the next
//! level's grid (see `terrain.wgsl`), so neighbouring levels meet without
//! cracks.

/// Cells per level side. Must be a multiple of 4.
pub const GRID_N: u32 = 256;
/// Width, in cells, of the band at a level's edge where it morphs into the next.
pub const MORPH_CELLS: f32 = 32.0;
/// Most levels a heightfield can need.
pub const MAX_LEVELS: usize = 12;

pub struct ClipmapMesh {
    /// Level 0: the whole grid.
    pub full: wgpu::Buffer,
    pub full_count: u32,
    /// Rings by hole offset: index `(oy + 1) * 3 + (ox + 1)`.
    pub rings: Vec<wgpu::Buffer>,
    pub ring_counts: Vec<u32>,
}

fn vertex(i: u32, j: u32) -> u32 {
    j * (GRID_N + 1) + i
}

fn indices(skip: impl Fn(u32, u32) -> bool) -> Vec<u32> {
    let mut out = Vec::new();
    for j in 0..GRID_N {
        for i in 0..GRID_N {
            if skip(i, j) {
                continue;
            }
            let (a, b, c, d) = (vertex(i, j), vertex(i + 1, j), vertex(i, j + 1), vertex(i + 1, j + 1));
            out.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    out
}

impl ClipmapMesh {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::util::DeviceExt as _;
        let make = |label: &str, data: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::INDEX,
            })
        };
        let full = indices(|_, _| false);
        let mut rings = Vec::new();
        let mut ring_counts = Vec::new();
        let (half, quarter) = (GRID_N / 2, GRID_N / 4);
        for oy in -1i32..=1 {
            for ox in -1i32..=1 {
                let lo_x = (half - quarter) as i32 + ox;
                let lo_y = (half - quarter) as i32 + oy;
                let hole = |i: u32, j: u32| {
                    let (i, j) = (i as i32, j as i32);
                    i >= lo_x && i < lo_x + half as i32 && j >= lo_y && j < lo_y + half as i32
                };
                let ring = indices(hole);
                ring_counts.push(ring.len() as u32);
                rings.push(make("clipmap ring", &ring));
            }
        }
        Self {
            full_count: full.len() as u32,
            full: make("clipmap full", &full),
            rings,
            ring_counts,
        }
    }
}

/// One level's placement for a frame, as the shader reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Level {
    /// Centre, in heightmap texels.
    pub center: [f32; 2],
    /// Texels between neighbouring vertices: `2^level`.
    pub spacing: f32,
    /// 1 to morph into the next level near the edge, 0 for the last level.
    pub morph: f32,
}

/// Levels needed so the coarsest covers the terrain from anywhere on it.
pub fn level_count(res: u32) -> usize {
    let mut levels = 1;
    while (GRID_N << (levels - 1)) < 2 * res && levels < MAX_LEVELS {
        levels += 1;
    }
    levels
}

/// Place every level around `focus` (texels), and pick each ring's variant.
pub fn place(focus: [f32; 2], levels: usize) -> (Vec<Level>, Vec<usize>) {
    let mut out = Vec::with_capacity(levels);
    for l in 0..levels {
        let spacing = (1u32 << l) as f32;
        let step = spacing * 2.0;
        out.push(Level {
            center: [(focus[0] / step).round() * step, (focus[1] / step).round() * step],
            spacing,
            morph: if l + 1 < levels { 1.0 } else { 0.0 },
        });
    }
    let mut variants = vec![0; levels];
    for l in 1..levels {
        let (fine, coarse) = (out[l - 1], out[l]);
        let ox = ((fine.center[0] - coarse.center[0]) / coarse.spacing).round() as i32;
        let oy = ((fine.center[1] - coarse.center[1]) / coarse.spacing).round() as i32;
        debug_assert!(ox.abs() <= 1 && oy.abs() <= 1, "hole offset out of range");
        variants[l] = ((oy.clamp(-1, 1) + 1) * 3 + (ox.clamp(-1, 1) + 1)) as usize;
    }
    (out, variants)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hole_offsets_stay_in_range() {
        for k in 0..2000 {
            let f = [k as f32 * 3.37 - 400.0, k as f32 * 1.91 + 17.5];
            let (levels, _) = place(f, 8);
            for l in 1..levels.len() {
                for a in 0..2 {
                    let o = (levels[l - 1].center[a] - levels[l].center[a]) / levels[l].spacing;
                    assert!(o.abs() <= 1.0 && o.fract() == 0.0, "level {l}: offset {o}");
                }
            }
        }
    }

    #[test]
    fn coarsest_level_covers_the_terrain() {
        for res in [257, 1024, 2048, 4096, 8192] {
            let l = level_count(res);
            assert!(GRID_N << (l - 1) >= 2 * res, "res {res}: {l} levels");
        }
    }

    #[test]
    fn ring_hole_is_a_quarter() {
        let full = indices(|_, _| false).len();
        let ring = indices(|i, j| (64..192).contains(&i) && (64..192).contains(&j)).len();
        assert_eq!(ring * 4, full * 3);
    }
}
