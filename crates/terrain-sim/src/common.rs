//! Helpers shared by several simulations.

use terrain_field::ops::{distance_to, smoothstep};
use terrain_field::{Grid, GridSpec};

/// White at the waterline, fading to black `width_m` away from it on both
/// sides (in the water and on land).
pub(crate) fn waterline_band(spec: GridSpec, water: &[bool], width_m: f64) -> Grid {
    if !water.contains(&true) {
        return Grid::filled(spec, 0.0);
    }
    let land: Vec<bool> = water.iter().map(|w| !w).collect();
    let to_water = distance_to(spec, water);
    let to_land = distance_to(spec, &land);
    let width = width_m.max(1.0e-3) as f32;
    Grid::from_fn_indexed(spec, |i, _, _| {
        let d = if water[i] {
            to_land.data[i]
        } else {
            to_water.data[i]
        };
        1.0 - smoothstep(0.0, width, d)
    })
}
