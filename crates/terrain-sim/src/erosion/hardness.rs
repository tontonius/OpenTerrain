//! Horizontal rock beds sampled from terrain elevation, with thickness in
//! metres. The map is static during a simulation; chain nodes to expose new
//! strata.

use terrain_field::{Grid, GridSpec};

use crate::{Result, invalid};

/// Settings, as on the Rock Hardness node.
pub struct Settings {
    /// Thickness of each soft or hard bed; one repeat contains two beds.
    pub layer_thickness_m: f64,
    pub offset_m: f64,
    pub soft_hardness: f32,
    pub hard_hardness: f32,
}

/// Hardness (0..1) of the bed at each height of `terrain`, which must match
/// `spec` and be finite.
pub fn solve(spec: GridSpec, terrain: &Grid, s: &Settings) -> Result<Grid> {
    if terrain.spec != spec || terrain.data.len() != spec.len() || terrain.data.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "rock hardness requires a finite terrain matching the evaluation grid",
        ));
    }
    let (thickness, offset) = (s.layer_thickness_m, s.offset_m);
    let (soft, hard) = (s.soft_hardness, s.hard_hardness);
    Ok(terrain.map(|height| {
        let wave = libm::sin((height as f64 - offset) / thickness * std::f64::consts::PI);
        let t = (wave as f32 * 2.0 + 0.5).clamp(0.0, 1.0);
        soft + (hard - soft) * t * t * (3.0 - 2.0 * t)
    }))
}
