//! Sea: everything below sea level that the sea can reach from the world's
//! edges is flooded, and the coast is worn into beaches and cliffs.
//!
//! Within Shore width of the sea, land is cut down to a beach: a concave
//! slope rising from sea level at the waterline to Beach height at the
//! beach's inner edge. Behind the beach, land higher than that is cut back
//! into a steep sea cliff. So gentle coasts get wide beaches and steep coasts
//! retreat into cliffs with a beach at their foot. Nothing is filled in, and
//! the sea floor is unchanged. Coastal erosion blends from the original coast
//! (0) to the full beach and cliff (1).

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
    /// How much the coast is worn to the beach and cliff, 0..1.
    pub coastal_erosion: f32,
    /// Sea version 1's beaches (a slight lowering of land just above the
    /// sea, at most a quarter of Beach height), for projects saved with it.
    pub legacy_beaches: bool,
}

/// Slope of the sea cliff behind a beach (rise over run, about 55°).
const CLIFF_SLOPE: f32 = 1.43;

/// The worn coast's surface at `d` metres from the sea: a beach up to
/// `beach` metres above sea level `level` over `width` metres, then a cliff.
fn coast_profile(level: f32, d: f32, width: f32, beach: f32) -> f32 {
    let width = width.max(1.0e-3);
    if d <= width {
        level + beach * (d / width).powf(1.5)
    } else {
        level + beach + CLIFF_SLOPE * (d - width)
    }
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
            } else if s.legacy_beaches {
                // Version 1: land just above the sea, near it, lowered
                // slightly towards sea level (most at the waterline).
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
            } else {
                // Cut down to the beach and cliff; never raised.
                let target = h.min(coast_profile(level, to_sea.data[i], shore_w as f32, beach));
                let worn = h + erosion * (target - h);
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

#[cfg(test)]
mod beach_tests {
    use super::*;
    use terrain_field::GridSpec;

    struct Quiet;
    impl Monitor for Quiet {}

    /// A ramp rising 1 m per metre (45°) eastwards from 20 m below sea
    /// level, 1 m cells.
    fn ramp() -> Grid {
        let spec = GridSpec::new(200, 3, [0.0, 0.0], [199.0, 2.0]);
        Grid { spec, data: (0..600).map(|i| (i % 200) as f32 - 20.0).collect() }
    }

    fn settings(erosion: f32) -> Settings {
        Settings {
            sea_level_m: 0.0,
            from_edges: true,
            shallow_depth_m: 10.0,
            shore_width_m: 40.0,
            beach_height_m: 5.0,
            coastal_erosion: erosion,
            legacy_beaches: false,
        }
    }

    #[test]
    fn a_steep_coast_becomes_a_beach_below_a_cliff() {
        let out = solve(&ramp(), &settings(1.0), &Quiet).unwrap();
        let h = |x: usize| out.height.data[200 + x];
        // The waterline is at x = 20. 20 m inland the beach is still low
        // (the original slope was 20 m up there); at its inner edge it
        // reaches Beach height.
        assert!(h(40) < 2.5, "{}", h(40));
        assert!((h(60) - 5.0).abs() < 1.5, "{}", h(60));
        // Behind it a cliff steeper than the beach but cut back from the
        // original 45° slope, meeting it further inland.
        assert!(h(80) > 20.0 && h(80) < 60.0, "{}", h(80));
        assert!((h(199) - 179.0).abs() < 1e-3, "far inland is untouched: {}", h(199));
        // Nothing is raised, and the sea floor is unchanged.
        let t = ramp();
        assert!(out.height.data.iter().zip(&t.data).all(|(a, b)| a <= b));
        assert_eq!(h(5), t.data[205]);
    }

    #[test]
    fn coastal_erosion_zero_leaves_the_coast() {
        let t = ramp();
        let out = solve(&t, &settings(0.0), &Quiet).unwrap();
        assert_eq!(out.height.data, t.data);
    }
}
