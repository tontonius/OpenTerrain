//! Fluvial erosion over geological time: rivers cut valleys in proportion to
//! how much water drains through them (the stream-power law), and carry the
//! sediment downstream until they slow down and drop it.
//!
//! Each time step (clean-room, from the published methods):
//! 1. Route flow: Priority-Flood+ε (Barnes, Lehman & Mulla 2014) fills pits
//!    for routing only, and its pop order is a downstream-first ordering. Every
//!    cell drains to its steepest downhill neighbour (8 directions); cells on
//!    the world's edge are outlets.
//! 2. Discharge Q (m³/yr): rain × cell area, accumulated from the ridges down,
//!    losing a share to evaporation per kilometre travelled.
//! 3. Erosion E = K·Q^0.5·S, solved implicitly in downstream order
//!    (Braun & Willett 2013), so any time step is stable. Erosion doesn't
//!    depend on the sediment already carried (detachment-limited, Howard
//!    1994); compare the sediment-flux models of Whipple & Tucker (2002) and
//!    Davy & Lague (2009), where a full river stops cutting its bed.
//! 4. Sediment is carried downstream; where it exceeds the flow's capacity
//!    (proportional to its stream power) the excess settles, filling lakes and
//!    flats first.
//! 5. Hillslope creep: linear diffusion (Culling 1960), applied exactly as a
//!    Gaussian blur with σ = √(2·D·dt) metres (the heat kernel), so it is the
//!    same at any resolution.
//!
//! Every stage is sequential in a fixed order, or parallel over independent
//! cells, so results are identical for any number of threads.

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use super::Inputs;
use crate::hydrology::drainage::{resample, simulation_spec, snap01};
use crate::hydrology::routing::{FLOW_HI_M2, FLOW_LO_M2, flat_jitter, log_mask, route};
use crate::{Monitor, Result, check};

/// Settings, as on the Hydraulic Erosion node.
pub struct Settings {
    /// Time simulated, thousands of years.
    pub duration_kyr: f64,
    pub rainfall_m_yr: f64,
    /// Scales erodibility, 0..1.
    pub rock_softness: f64,
    /// Carrying capacity relative to the erosion rate at softness 1.
    pub sediment_capacity: f64,
    /// Share of the excess load that settles per 100 m of flow.
    pub deposition_rate: f64,
    /// Share of the water lost per kilometre.
    pub evaporation: f64,
    /// Multiplier on river erosion.
    pub downcutting: f64,
    /// Simulation cell size, metres.
    pub detail_m: f64,
    /// Hillslope creep diffusivity, m²/yr.
    pub creep_m2_yr: f64,
}

/// The eroded terrain and its masks, on the input grid.
pub struct Output {
    pub height: Grid,
    /// Drained area, log scale.
    pub flow: Grid,
    /// Net lowering of the ground.
    pub wear: Grid,
    /// Net raising of the ground.
    pub deposition: Grid,
    /// Sediment load in the last step, log scale.
    pub sediment: Grid,
}

/// Erodibility at rock softness 1 (Q in m³/yr, time in years).
const K_MAX: f64 = 1.0e-5;
/// Discharge exponent m (slope exponent n = 1).
const M: f64 = 0.5;
/// Longest time step, in years. Implicit steps are stable at any length; this
/// bounds how far routing lags behind the changing surface.
const MAX_DT_YR: f64 = 25_000.0;
/// Sediment mask: sediment load (m³/yr) on a log scale.
const SED_LO: f64 = 1.0;
const SED_HI: f64 = 1.0e5;
/// Wear and deposition masks: net depth (m) at half brightness.
const WEAR_HALF_M: f64 = 30.0;
const DEPOSITION_HALF_M: f64 = 10.0;

/// Everything the simulation produces, on the simulation grid.
struct Simulated {
    height: Vec<f64>,
    /// Discharge through each cell in the last step, m³/yr.
    discharge: Vec<f64>,
    /// Sediment load through each cell in the last step, m³/yr.
    load: Vec<f64>,
}

/// Run the time steps on `spec` from heights `h`. `strength` and `softness`
/// (1 - hardness) are per cell of `spec`.
fn simulate(
    s: &Settings,
    monitor: &dyn Monitor,
    spec: GridSpec,
    mut h: Vec<f64>,
    strength: &[f32],
    softness: &[f32],
) -> Result<Simulated> {
    let (w, ht) = (spec.width as usize, spec.height as usize);
    let [dx, dy] = spec.cell_size_m();
    let cell_area = dx * dy;
    let n = h.len();
    let duration_yr = s.duration_kyr * 1000.0;
    let steps = (duration_yr / MAX_DT_YR).ceil().max(1.0) as usize;
    let dt = duration_yr / steps as f64;
    let rain = s.rainfall_m_yr;
    let k = K_MAX * s.rock_softness * s.downcutting;
    let capacity_factor = s.sediment_capacity;
    let unsettled_per_100m = 1.0 - s.deposition_rate;
    let kept_per_m = 1.0 - s.evaporation / 1000.0;
    let creep_sigma_m = (2.0 * s.creep_m2_yr * dt).sqrt();
    let weight: Vec<f64> = (0..n).map(|i| (strength[i] * softness[i]) as f64).collect();
    let jitter = flat_jitter(n);

    let mut q = vec![0.0f64; n];
    let mut load = vec![0.0f64; n];
    if duration_yr <= 0.0 {
        return Ok(Simulated {
            height: h,
            discharge: q,
            load,
        });
    }
    for step in 0..steps {
        check(monitor)?;
        let r = route(&h, &jitter, w, ht, dx, dy);
        // Per-link factors: links have only four lengths.
        let kept = r.per_link(|d| libm::pow(kept_per_m, d));
        let unsettled = r.per_link(|d| libm::pow(unsettled_per_100m, d / 100.0));

        // Discharge, from the ridges down.
        q.par_iter_mut().for_each(|v| *v = rain * cell_area);
        for &i in r.stack.iter().rev() {
            let j = r.receiver[i];
            if j != i {
                q[j] += q[i] * kept[r.link[i] as usize];
            }
        }
        check(monitor)?;

        // Stream power's discharge term, computed once for both passes below.
        let q_m: Vec<f64> = q.par_iter().map(|&v| libm::pow(v, M)).collect();

        // Implicit stream-power erosion, downstream first: each cell is solved
        // against its receiver's already-updated height.
        let before = h.clone();
        for &i in &r.stack {
            let j = r.receiver[i];
            if j == i || weight[i] == 0.0 || before[i] <= h[j] {
                continue; // Outlet, protected, or in a pit (a lake).
            }
            let f = k * weight[i] * dt * q_m[i] / r.distance(i);
            h[i] = (before[i] + f * h[j]) / (1.0 + f);
        }
        check(monitor)?;

        // Sediment: carried from the ridges down, settling where the load
        // exceeds what the flow can carry.
        load.par_iter_mut().for_each(|v| *v = 0.0);
        for &i in r.stack.iter().rev() {
            let j = r.receiver[i];
            let eroded = (before[i] - h[i]).max(0.0);
            let carried = load[i] + eroded * cell_area;
            let mut settled = 0.0;
            if j != i && carried > 0.0 {
                let slope = ((h[i] - h[j]) / r.distance(i)).max(0.0);
                let capacity = capacity_factor * K_MAX * dt * q_m[i] * slope * cell_area;
                if carried > capacity {
                    let share = 1.0 - unsettled[r.link[i] as usize];
                    // Fill lakes up to their spill level; elsewhere at most
                    // halve the drop to the next cell.
                    let lake = (r.filled[i] - h[i]).max(0.0);
                    let room = lake.max(0.5 * (h[i] - h[j]).max(0.0)) * cell_area;
                    settled = ((carried - capacity) * share * strength[i] as f64).min(room);
                    h[i] += settled / cell_area;
                }
            }
            let passed = carried - settled;
            if j != i {
                load[j] += passed;
            }
            // Keep this step's load through the cell, per year, for the mask.
            load[i] = passed / dt;
        }
        check(monitor)?;

        // Hillslope creep, weighted so protected or hard ground keeps its shape.
        if creep_sigma_m > 0.0 {
            let grid = Grid {
                spec,
                data: h.iter().map(|&v| v as f32).collect(),
            };
            let smooth = terrain_field::ops::gaussian_blur(&grid, creep_sigma_m);
            h.par_iter_mut().enumerate().for_each(|(i, v)| {
                if weight[i] > 0.0 {
                    *v += (smooth.data[i] - grid.data[i]) as f64 * weight[i];
                }
            });
        }
        monitor.report((step + 1) as f32 / steps as f32 * 0.95);
    }
    Ok(Simulated {
        height: h,
        discharge: q,
        load,
    })
}

/// Erode `inputs.terrain`. The simulation runs on the fixed grid of
/// `detail_m` cells ([`simulation_spec`]) and only its change is added to the
/// full-resolution input, so detail smaller than the simulation cells survives.
pub fn solve(inputs: &Inputs, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    check(monitor)?;
    let spec = inputs.terrain.spec;
    monitor.report(0.0);
    let sim_spec = simulation_spec(spec, s.detail_m);
    let same = sim_spec == spec;
    // Inputs on the simulation grid.
    let (terrain, strength, softness): (Grid, Vec<f32>, Vec<f32>) = if same {
        (
            inputs.terrain.clone(),
            (0..inputs.len).map(|i| inputs.strength(i)).collect(),
            (0..inputs.len).map(|i| inputs.softness(i)).collect(),
        )
    } else {
        let mask_on_sim = |g: Option<&Grid>, default: f32| -> Vec<f32> {
            match g {
                Some(g) => resample(g, sim_spec).data.iter().map(|v| snap01(*v)).collect(),
                None => vec![default; sim_spec.len()],
            }
        };
        let hardness = mask_on_sim(inputs.hardness, 0.0);
        (
            resample(inputs.terrain, sim_spec),
            mask_on_sim(inputs.strength, 1.0),
            hardness.iter().map(|h| 1.0 - h).collect(),
        )
    };
    let start: Vec<f64> = terrain.data.iter().map(|&v| v as f64).collect();
    let sim = simulate(s, monitor, sim_spec, start.clone(), &strength, &softness)?;
    check(monitor)?;

    // Masks on the simulation grid.
    let rain = s.rainfall_m_yr;
    let depth = |v: f64, half: f64| (v.max(0.0) / (half + v.max(0.0))) as f32;
    let flow: Vec<f32> = sim
        .discharge
        .iter()
        .map(|&v| {
            if rain > 0.0 {
                log_mask(v / rain, FLOW_LO_M2, FLOW_HI_M2)
            } else {
                0.0
            }
        })
        .collect();
    // Net change: where the ground ended lower (worn) or higher (sediment),
    // which is what texturing needs. Material that settled and was carried
    // off again doesn't count.
    let wear: Vec<f32> = start
        .iter()
        .zip(&sim.height)
        .map(|(a, b)| depth(a - b, WEAR_HALF_M))
        .collect();
    let deposition: Vec<f32> = sim
        .height
        .iter()
        .zip(&start)
        .map(|(a, b)| depth(a - b, DEPOSITION_HALF_M))
        .collect();
    let sediment: Vec<f32> = sim.load.iter().map(|&v| log_mask(v, SED_LO, SED_HI)).collect();

    let height = if same {
        Grid {
            spec,
            data: sim.height.iter().map(|&v| v as f32).collect(),
        }
    } else {
        // Add the change (not the coarse surface) to the full-resolution
        // input, so detail smaller than the simulation cells survives.
        let delta = Grid {
            spec: sim_spec,
            data: sim
                .height
                .iter()
                .zip(&start)
                .map(|(a, b)| (a - b) as f32)
                .collect(),
        };
        Grid::from_fn_indexed(spec, |i, x, y| {
            let input = inputs.terrain.data[i];
            if inputs.strength(i) > 0.0 {
                input + delta.sample_bilinear_m(x, y)
            } else {
                input
            }
        })
    };
    let to_output = |data: Vec<f32>, line: bool| {
        let mut grid = Grid { spec: sim_spec, data };
        // Rivers are one simulation cell wide: give the line masks a width
        // of about two cells so they resample cleanly and read as rivers when
        // used for texturing.
        if line {
            grid = terrain_field::ops::gaussian_blur(&grid, sim_spec.cell_size_m()[0]);
        }
        if same {
            grid
        } else {
            Grid::from_fn(spec, |x, y| grid.sample_bilinear_m(x, y).clamp(0.0, 1.0))
        }
    };
    let output = Output {
        height,
        flow: to_output(flow, true),
        wear: to_output(wear, false),
        deposition: to_output(deposition, false),
        sediment: to_output(sediment, true),
    };
    monitor.report(1.0);
    Ok(output)
}
