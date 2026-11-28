//! Sea: everything below sea level that the sea can reach from the world's
//! edges is flooded, and land just above it is worn into beaches.

use rayon::prelude::*;
use terrain_field::Grid;
use terrain_field::ops::{distance_to, smoothstep};

use crate::common::waterline_band;
use crate::{Monitor, Result, check};

/// Settings, as on the Sea node.
pub struct Settings {
    pub sea_level_m: f32,
    /// Flood only ground reachable from the world's edges.
    pub from_edges: bool,
    /// Depth at which the Shallows mask fades to black.
    pub shallow_depth_m: f32,
    /// Width of the Shoreline mask, and how far inland the coast is worn.
    pub shore_width_m: f64,
    /// Land up to this far above sea level near the coast becomes beach.
    pub beach_height_m: f32,
    /// How much the coast is flattened towards sea level, 0..1.
    pub coastal_erosion: f32,
}

/// Coast-worn terrain, water and masks.
pub struct Output {
    pub height: Grid,
    pub water_surface: Grid,
    pub sea: Grid,
    pub shallow: Grid,
    pub shoreline: Grid,
}

/// Cells below `level` connected (4-neighbour) to the grid's edge.
fn flood_from_edges(h: &[f32], w: usize, ht: usize, level: f32) -> Vec<bool> {
    let mut sea = vec![false; h.len()];
    let mut queue: Vec<usize> = (0..h.len())
        .filter(|&i| {
            let (x, y) = (i % w, i / w);
            (x == 0 || y == 0 || x + 1 == w || y + 1 == ht) && h[i] < level
        })
        .collect();
    for &i in &queue {
        sea[i] = true;
    }
    while let Some(c) = queue.pop() {
        let (x, y) = (c % w, c / w);
        let near = [
            (x > 0).then(|| c - 1),
            (x + 1 < w).then(|| c + 1),
            (y > 0).then(|| c - w),
            (y + 1 < ht).then(|| c + w),
        ];
        for j in near.into_iter().flatten() {
            if !sea[j] && h[j] < level {
                sea[j] = true;
                queue.push(j);
            }
        }
    }
    sea
}

/// Flood `t` to sea level and wear its coast.
pub fn solve(t: &Grid, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    let spec = t.spec;
    let (w, ht) = (spec.width as usize, spec.height as usize);
    let level = s.sea_level_m;
    let sea = if s.from_edges {
        flood_from_edges(&t.data, w, ht, level)
    } else {
        t.data.iter().map(|&h| h < level).collect()
    };
    check(monitor)?;
    let (shore_w, beach, erosion) = (s.shore_width_m, s.beach_height_m, s.coastal_erosion);
    let shoreline = waterline_band(spec, &sea, shore_w);
    let to_sea = distance_to(spec, &sea);
    let shallow_depth = s.shallow_depth_m;
    let n = spec.len();
    let (mut height, mut surface, mut sea_mask, mut shallow) =
        (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    height
        .par_iter_mut()
        .zip(surface.par_iter_mut())
        .zip(sea_mask.par_iter_mut())
        .zip(shallow.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((hgt, surf), m), sh))| {
            let h = t.data[i];
            if sea[i] {
                let depth = level - h;
                *hgt = h;
                *surf = level;
                *m = (depth / 0.1).min(1.0);
                *sh = 1.0 - smoothstep(0.0, shallow_depth, depth);
            } else {
                // Beaches: land just above the sea, near it, is worn
                // towards sea level (most at the waterline).
                let above = h - level;
                let near = 1.0 - smoothstep(0.0, shore_w.max(1.0e-3) as f32, to_sea.data[i]);
                let worn = if above > 0.0 && above < beach && beach > 0.0 {
                    let fade = 1.0 - above / beach;
                    level + above * (1.0 - erosion * near * fade)
                } else {
                    h
                };
                *hgt = worn;
                *surf = worn;
            }
        });
    Ok(Output {
        height: Grid { spec, data: height },
        water_surface: Grid { spec, data: surface },
        sea: Grid { spec, data: sea_mask },
        shallow: Grid { spec, data: shallow },
        shoreline,
    })
}
