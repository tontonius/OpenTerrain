//! Snow: cover by altitude, slope and aspect, with melt.

use terrain_field::Grid;
use terrain_field::ops::{gaussian_blur, gradient, smoothstep};

/// Settings, as on the Snow node.
pub struct Settings {
    /// Height above which snow settles.
    pub snow_line_m: f32,
    /// Height over which snow thins out around the snow line.
    pub transition_m: f32,
    /// Snow slides off ground steeper than this.
    pub max_slope_deg: f32,
    /// Direction shaded slopes face (0° = +X, 90° = +Y).
    pub shade_direction_deg: f64,
    /// How much lower the snow line is on shaded slopes (higher on sunny ones).
    pub shade_m: f32,
    /// Clears thin snow first; 1 melts everything.
    pub melt: f32,
    /// Depth of full snow cover, added to the height.
    pub depth_m: f32,
    /// Softens the cover's edges over this distance.
    pub smoothing_m: f64,
}

/// Snow-covered terrain and the snow mask.
pub struct Output {
    pub height: Grid,
    pub snow: Grid,
}

/// Snow cover on `t`.
pub fn solve(t: &Grid, s: &Settings) -> Output {
    let (gx, gy) = gradient(t);
    let (fx, fy) = {
        let r = s.shade_direction_deg.to_radians();
        (libm::cos(r), libm::sin(r))
    };
    let (line, band) = (s.snow_line_m, s.transition_m.max(1.0e-3));
    let max_slope = s.max_slope_deg;
    let shade = s.shade_m;
    let melt = s.melt;
    let cover = t.map_indexed(|i, h| {
        let (dx, dy) = (gx.data[i], gy.data[i]);
        let steep = (dx * dx + dy * dy).sqrt();
        let slope = libm::atanf(steep).to_degrees();
        // +1 on slopes facing the shaded side, -1 facing the sun; flat
        // ground counts as neither.
        let facing = if steep > 0.0 {
            (-(dx * fx as f32) - dy * fy as f32) / steep * smoothstep(0.0, 0.1, steep)
        } else {
            0.0
        };
        let altitude = smoothstep(line - 0.5 * band, line + 0.5 * band, h + shade * facing);
        let settles = 1.0 - smoothstep(max_slope - 5.0, max_slope + 5.0, slope);
        altitude * settles
    });
    let cover = match s.smoothing_m {
        sigma if sigma > 0.0 => gaussian_blur(&cover, sigma),
        _ => cover,
    };
    let snow = cover.map(|a| {
        if melt >= 1.0 {
            0.0
        } else {
            ((a - melt) / (1.0 - melt)).clamp(0.0, 1.0)
        }
    });
    let depth = s.depth_m;
    let height = t.map_indexed(|i, h| h + depth * snow.data[i]);
    Output { height, snow }
}
