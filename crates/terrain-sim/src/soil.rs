//! Estimated soil storage and substrate from terrain and optional environmental fields.
//!
//! This is a deterministic landscape proxy, not a soil survey or water-balance
//! simulation. The fallback flow pass uses the existing fixed-scale routing.

use terrain_field::Grid;
use terrain_field::ops::gradient;

use crate::hydrology::flow;
use crate::{Monitor, Result, SimError, check, check_terrain};

pub struct Settings {
    /// Retain the platform math used by pre-release v1 saved graphs.
    pub legacy_math: bool,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    pub slope_scale: f32,
    pub curvature_scale_m: f32,
    pub flow_strength: f32,
    pub hardness_strength: f32,
    pub deposition_strength: f32,
    pub base_precip_mm: f32,
    pub holding_capacity_mm_per_m: f32,
    pub drainage_mm: f32,
    pub evaporation_mm: f32,
    pub heat_strength: f32,
    pub scree_slope_deg: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            legacy_math: false,
            min_depth_m: 0.05,
            max_depth_m: 2.0,
            slope_scale: 0.7,
            curvature_scale_m: 0.05,
            flow_strength: 0.25,
            hardness_strength: 0.5,
            deposition_strength: 0.5,
            base_precip_mm: 1000.0,
            holding_capacity_mm_per_m: 300.0,
            drainage_mm: 300.0,
            evaporation_mm: 500.0,
            heat_strength: 0.0,
            scree_slope_deg: 35.0,
        }
    }
}

#[derive(Default)]
pub struct Inputs<'a> {
    pub precipitation: Option<&'a Grid>,
    pub flow: Option<&'a Grid>,
    pub wetness: Option<&'a Grid>,
    pub hardness: Option<&'a Grid>,
    pub deposition: Option<&'a Grid>,
    pub heat_load: Option<&'a Grid>,
}

pub struct Output {
    pub depth_m: Grid,
    pub moisture: Grid,
    pub fertility: Grid,
    pub bare_rock: Grid,
    pub scree: Grid,
}

fn validate(terrain: &Grid, inputs: &Inputs<'_>, s: &Settings) -> Result<()> {
    check_terrain(terrain.spec, terrain)?;
    for (name, grid, mask) in [
        ("precipitation", inputs.precipitation, false),
        ("flow", inputs.flow, true),
        ("wetness", inputs.wetness, true),
        ("hardness", inputs.hardness, true),
        ("deposition", inputs.deposition, true),
        ("heat_load", inputs.heat_load, false),
    ] {
        if let Some(g) = grid
            && (g.spec != terrain.spec
                || g.data
                    .iter()
                    .any(|v| !v.is_finite() || (mask && !(0.0..=1.0).contains(v)) || (!mask && *v < 0.0)))
        {
            return Err(SimError::Invalid(format!(
                "{name} must be finite, in range, and match terrain"
            )));
        }
    }
    let all = [
        s.min_depth_m,
        s.max_depth_m,
        s.slope_scale,
        s.curvature_scale_m,
        s.flow_strength,
        s.hardness_strength,
        s.deposition_strength,
        s.base_precip_mm,
        s.holding_capacity_mm_per_m,
        s.drainage_mm,
        s.evaporation_mm,
        s.heat_strength,
        s.scree_slope_deg,
    ];
    if all.iter().any(|v| !v.is_finite())
        || s.min_depth_m < 0.0
        || s.max_depth_m <= s.min_depth_m
        || s.slope_scale <= 0.0
        || s.curvature_scale_m <= 0.0
        || s.base_precip_mm < 0.0
        || s.holding_capacity_mm_per_m <= 0.0
        || s.drainage_mm < 0.0
        || s.evaporation_mm < 0.0
        || s.scree_slope_deg < 0.0
        || s.scree_slope_deg > 90.0
        || [
            s.flow_strength,
            s.hardness_strength,
            s.deposition_strength,
            s.heat_strength,
        ]
        .iter()
        .any(|v| !(0.0..=1.0).contains(v))
    {
        return Err(SimError::Invalid(
            "soil settings are outside their physical ranges".into(),
        ));
    }
    Ok(())
}

struct FlowProgress<'a>(&'a dyn Monitor);
impl Monitor for FlowProgress<'_> {
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
    fn report(&self, fraction: f32) {
        self.0.report(0.15 + 0.35 * fraction);
    }
}

/// Evaluate on a fixed-scale world grid. A connected flow mask avoids rerouting.
pub fn solve(terrain: &Grid, inputs: &Inputs<'_>, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    validate(terrain, inputs, s)?;
    check(monitor)?;
    let spec = terrain.spec;
    let (gx, gy) = gradient(terrain);
    monitor.report(0.15);
    let (lo, hi) = terrain
        .data
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &z| {
            (lo.min(z), hi.max(z))
        });
    let fallback_flow = if inputs.flow.is_none() && hi - lo > 0.001 && s.flow_strength > 0.0 {
        Some(
            flow::solve(
                terrain,
                &flow::Settings {
                    d_inf: true,
                    detail_m: spec.cell_size_m()[0].max(spec.cell_size_m()[1]),
                },
                &FlowProgress(monitor),
            )?
            .accumulation,
        )
    } else {
        None
    };
    monitor.report(0.5);
    let flow = inputs.flow.or(fallback_flow.as_ref());
    let mut depth_m = Vec::with_capacity(spec.len());
    let mut moisture = Vec::with_capacity(spec.len());
    let mut fertility = Vec::with_capacity(spec.len());
    let mut bare_rock = Vec::with_capacity(spec.len());
    let mut scree = Vec::with_capacity(spec.len());
    let (w, h) = (spec.width as i64, spec.height as i64);
    let cell = spec.cell_size_m();
    for y in 0..h {
        check(monitor)?;
        for x in 0..w {
            let i = (y * w + x) as usize;
            // The system hypotf/atanf implementation differs across libc
            // versions. Keep the CPU reference portable, like climate/sun.
            let slope = if s.legacy_math {
                gx.data[i].hypot(gy.data[i]).atan()
            } else {
                libm::atanf(libm::hypotf(gx.data[i], gy.data[i]))
            };
            let curvature = ((terrain.get_clamped(x - 1, y) + terrain.get_clamped(x + 1, y)
                - 2.0 * terrain.data[i])
                / cell[0] as f32
                + (terrain.get_clamped(x, y - 1) + terrain.get_clamped(x, y + 1) - 2.0 * terrain.data[i])
                    / cell[1] as f32)
                / s.curvature_scale_m;
            let concavity = curvature.clamp(-1.0, 1.0);
            let f = flow.map_or(0.5, |g| g.data[i]);
            let hard = inputs.hardness.map_or(0.0, |g| g.data[i]);
            let deposit = inputs.deposition.map_or(0.0, |g| g.data[i]);
            let slope_loss = (slope / s.slope_scale).clamp(0.0, 1.0);
            let potential = (0.55 - 0.35 * slope_loss + 0.20 * concavity + s.flow_strength * (f - 0.5)
                - s.hardness_strength * hard * 0.4
                + s.deposition_strength * deposit * 0.4)
                .clamp(0.0, 1.0);
            let depth = s.min_depth_m + (s.max_depth_m - s.min_depth_m) * potential;
            let precip = inputs.precipitation.map_or(s.base_precip_mm, |g| g.data[i]);
            let wet = inputs.wetness.map_or(0.5, |g| g.data[i]);
            let heat = inputs.heat_load.map_or(1.0, |g| g.data[i]);
            let supply = precip * (0.75 + 0.5 * wet);
            let demand =
                s.drainage_mm + s.evaporation_mm * (1.0 + s.heat_strength * (heat - 1.0).clamp(-1.0, 1.0));
            let capacity = depth * s.holding_capacity_mm_per_m;
            let available = (supply - demand).max(0.0);
            let m = ((available / (available + demand.max(0.001))) * (capacity / (capacity + 100.0)))
                .clamp(0.0, 1.0);
            let rock = ((0.35 - potential) / 0.35).clamp(0.0, 1.0);
            let scree_factor = ((slope.to_degrees() - s.scree_slope_deg) / 15.0).clamp(0.0, 1.0);
            depth_m.push(depth);
            moisture.push(m);
            fertility.push((potential * (0.4 + 0.6 * m)).clamp(0.0, 1.0));
            bare_rock.push(rock);
            scree.push((scree_factor * (1.0 - rock * 0.5)).clamp(0.0, 1.0));
        }
        monitor.report(0.5 + 0.5 * (y + 1) as f32 / h as f32);
    }
    let grid = |data| Grid { spec, data };
    Ok(Output {
        depth_m: grid(depth_m),
        moisture: grid(moisture),
        fertility: grid(fertility),
        bare_rock: grid(bare_rock),
        scree: grid(scree),
    })
}
