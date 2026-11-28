//! Wetness: how damp the ground is, from the topographic wetness index and
//! distance to streams and water.

use terrain_field::Grid;
use terrain_field::ops::{distance_to, gaussian_blur, gradient, smoothstep};

use super::flow::accumulate;
use crate::hydrology::drainage::Drainage;
use crate::{Monitor, Result, check};

/// Settings, as on the Wetness node.
pub struct Settings {
    /// How far from water the ground stays damp.
    pub reach_m: f64,
    /// Drained area at which a stream counts as water.
    pub stream_area_km2: f64,
    /// Drainage grid cell size.
    pub detail_m: f64,
}

/// Wetness and distance to water, as masks.
pub struct Output {
    pub wetness: Grid,
    /// Black at the water, white `reach_m` away.
    pub water_distance: Grid,
}

/// Topographic wetness index ln(a / tan β) (Beven & Kirkby 1979), with `a`
/// the drained area per unit contour width, mapped to 0..1 over this range.
const TWI_DRY: f64 = 4.0;
const TWI_WET: f64 = 14.0;

/// Wetness of `t`; `water` (e.g. a river, lake or sea mask) also counts as water.
pub fn solve(t: &Grid, water: Option<&Grid>, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    let d = Drainage::new(t, s.detail_m);
    let (w, ht) = d.size();
    let [dx, dy] = d.spec.cell_size_m();
    let r = d.route();
    check(monitor)?;
    let (area, _) = accumulate(&r, &r.filled, w, ht, dx, dy, true);
    let (gx, gy) = gradient(&Grid {
        spec: d.spec,
        data: d.heights.iter().map(|&v| v as f32).collect(),
    });
    let width = 0.5 * (dx + dy);
    let twi: Vec<f32> = (0..area.len())
        .map(|i| {
            let tan = ((gx.data[i] * gx.data[i] + gy.data[i] * gy.data[i]) as f64)
                .sqrt()
                .max(1.0e-3);
            let index = libm::log(area[i] / width / tan);
            ((index - TWI_DRY) / (TWI_WET - TWI_DRY)).clamp(0.0, 1.0) as f32
        })
        .collect();
    let twi = gaussian_blur(
        &Grid {
            spec: d.spec,
            data: twi,
        },
        0.5 * dx,
    );
    let twi = d.to_output(t.spec, twi.data, true);
    check(monitor)?;
    monitor.report(0.6);

    // Distance to streams on the drainage grid (the same at every
    // resolution), and to connected water at full resolution.
    let reach = s.reach_m as f32;
    let stream = s.stream_area_km2 * 1.0e6;
    let streams: Vec<bool> = area.iter().map(|&a| a >= stream).collect();
    let to_stream = distance_to(d.spec, &streams).map(|v| (v / reach).min(1.0));
    let mut distance = d.to_output(t.spec, to_stream.data, true);
    if let Some(water) = water {
        let wet: Vec<bool> = water.data.iter().map(|&v| v > 0.5).collect();
        let to_water = distance_to(t.spec, &wet);
        for (v, w) in distance.data.iter_mut().zip(&to_water.data) {
            *v = v.min(w / reach).min(1.0);
        }
    }
    let wetness = twi.map_indexed(|i, v| 1.0 - (1.0 - v) * (1.0 - smoothstep(1.0, 0.0, distance.data[i])));
    monitor.report(1.0);
    Ok(Output {
        wetness,
        water_distance: distance,
    })
}
