//! Fluvial erosion over rock strata, built for the GPU (OpenTerrain).
//!
//! A stream-power landscape-evolution model in the style of Schott et al.
//! 2023 ("Large-scale terrain authoring through interactive erosion
//! simulation"): every pass is a parallel update of each cell from its eight
//! neighbours, so it maps directly onto a compute shader
//! (`shaders/fluvial.comp`). This CPU version runs the same passes in the same
//! f32 arithmetic and is the reference the GPU is checked against.
//!
//! Each time step:
//! 0. **Lakes.** A water surface fills every closed basin to its spill
//!    point, with a tiny gradient towards the outlet: the iterative depression
//!    filling of Planchon & Darboux (2002), one parallel pass at a time. After
//!    each erosion step a lake keeps its surface bit for bit while its floor
//!    fills or erodes, and dry ground stays dry ([`carry_surface`]), so the
//!    network stays intact between steps. Water is routed over that surface,
//!    so rivers cross lakes instead of ending in them.
//! 1. **Flow weights.** Water leaves a cell towards every lower neighbour in
//!    proportion to `slope^p` (multiple flow directions, Freeman 1991), so
//!    rivers follow the terrain instead of the 8 grid directions. A cell with
//!    no lower neighbour on the water surface keeps its water.
//! 2. **Drainage area**, by Jacobi iteration: each cell's area is its own plus
//!    what its upstream neighbours send it. Areas carry over between steps,
//!    so the network keeps converging while the terrain changes slowly.
//! 3. **Erosion and hillslopes:**
//!    - stream-power incision where water gathers into channels (drained
//!      area above a threshold): `K·soft·(√A − √A_c)·S·dt`, solved implicitly
//!      against the steepest-descent neighbour's water surface `w_r`, so a
//!      river never cuts below a lake it flows into: `Δh = (h − w_r)·F / (1 + F)`
//!      with `F = K·soft·(√A − √A_c)·dt / d`. It never cuts below that
//!      neighbour and stays stable at any time step (a per-cell form of
//!      Braun & Willett 2013);
//!    - lakes slowly fill with sediment instead of being cut;
//!    - talus slumping with an angle that depends on the rock (hard layers
//!      stand as cliffs, soft ones slump), plus soil creep and uplift.
//!
//! **Rock strata:** horizontal (optionally tilted and warped) layers of hard
//! and soft rock, evaluated at each cell's current height. Rivers cut through
//! soft layers quickly and stall on hard ones, which leaves the stepped
//! canyon walls and mesas of layered terrain.
//!
//! The edges of the simulation grid are fixed outlets (base level).

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use crate::hydrology::drainage::{resample, simulation_spec};
use crate::{Monitor, Result, check, invalid};

/// Neighbours in a fixed order: W, E, N, S, NW, NE, SW, SE.
pub const OFFSETS: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
/// Drainage-area passes per time step.
pub const FLOW_PASSES: u32 = 2;
/// Share of the excess above the talus slope moved per step, per face.
pub const THERMAL_RATE: f32 = 0.08;
/// Depression-filling passes per time step.
pub const FILL_PASSES: u32 = 16;
/// Slope of lake surfaces towards their outlet (m per m), so water drains.
pub const LAKE_SLOPE: f32 = 1.0e-4;
/// Water depth (m) above which a cell counts as lake: no incision there.
pub const LAKE_MIN_DEPTH: f32 = 0.01;
/// Share of a lake's depth filled with sediment per time step.
pub const LAKE_INFILL: f32 = 0.02;
/// Lake depth (m) at which the Flow mask shows open water.
pub const LAKE_WATER_M: f32 = 1.0;
/// Flow mask range: drained area in m², log scale.
pub const FLOW_LO_M2: f32 = 5.0e3;
pub const FLOW_HI_M2: f32 = 5.0e7;
/// Depth (m) at which the Wear and Deposition masks reach one half.
pub const WEAR_HALF_M: f32 = 30.0;
pub const DEPOSITION_HALF_M: f32 = 10.0;
/// Erodibility at "Erosion strength" 1, per year, for `√A` in metres.
const K_BASE: f64 = 1.0e-5;

/// Settings, as on the Fluvial Erosion node.
#[derive(Clone, Debug)]
pub struct Settings {
    pub duration_kyr: f64,
    pub time_steps: u32,
    /// Multiplier on erodibility.
    pub erosion: f64,
    /// Exponent `p` of the flow split: higher concentrates water in fewer channels.
    pub flow_concentration: f64,
    /// Drained area (m²) above which water cuts channels.
    pub channel_area_m2: f64,
    pub uplift_mm_yr: f64,
    pub creep_m2_yr: f64,
    pub talus_soft_deg: f64,
    pub talus_hard_deg: f64,
    /// 0..1: how much the layers vary in hardness.
    pub strata: f64,
    pub layer_thickness_m: f64,
    /// Share of each layer that is hard rock.
    pub hard_fraction: f64,
    /// Dip of the layers, degrees, and the direction they dip towards.
    pub tilt_deg: f64,
    pub tilt_azimuth_deg: f64,
    pub seed: u64,
    /// Simulation cell size in metres.
    pub detail_m: f64,
}

/// Everything the passes need, as the f32 values both CPU and GPU use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    /// Drainage and lake passes before the first erosion step.
    pub warmup: u32,
    pub dx: f32,
    pub dy: f32,
    pub diag: f32,
    pub k_dt: f32,
    pub flow_exp: f32,
    /// √ of the channel threshold area.
    pub sqrt_channel: f32,
    pub tan_soft: f32,
    pub tan_hard: f32,
    pub creep: f32,
    pub uplift_dt: f32,
    pub strata: f32,
    pub thickness: f32,
    pub hard_fraction: f32,
    pub tilt: [f32; 2],
    pub seed: u32,
}

impl Constants {
    pub fn new(s: &Settings, spec: GridSpec) -> Result<Self> {
        let [dx, dy] = spec.cell_size_m();
        if spec.width < 3 || spec.height < 3 || !(0.01..=1.0e6).contains(&dx) || !(0.01..=1.0e6).contains(&dy) {
            return Err(invalid("fluvial erosion needs at least 3 × 3 cells between 1 cm and 1000 km"));
        }
        if !(1..=100_000).contains(&s.time_steps) {
            return Err(invalid("fluvial erosion needs 1 to 100,000 time steps"));
        }
        let dt_yr = s.duration_kyr.max(0.0) * 1000.0 / s.time_steps as f64;
        let tan = |deg: f64| deg.clamp(0.0, 89.0).to_radians().tan() as f32;
        let tilt = s.tilt_deg.clamp(0.0, 60.0).to_radians().tan();
        let az = s.tilt_azimuth_deg.to_radians();
        Ok(Self {
            width: spec.width,
            height: spec.height,
            steps: if s.duration_kyr > 0.0 { s.time_steps } else { 0 },
            warmup: 2 * spec.width.max(spec.height),
            dx: dx as f32,
            dy: dy as f32,
            diag: (dx * dx + dy * dy).sqrt() as f32,
            k_dt: (K_BASE * s.erosion.max(0.0) * dt_yr) as f32,
            flow_exp: s.flow_concentration.clamp(0.5, 8.0) as f32,
            sqrt_channel: s.channel_area_m2.max(0.0).sqrt() as f32,
            tan_soft: tan(s.talus_soft_deg),
            tan_hard: tan(s.talus_hard_deg.max(s.talus_soft_deg)),
            // Explicit diffusion is stable below 0.25; keep a margin.
            creep: (s.creep_m2_yr.max(0.0) * dt_yr / (dx.min(dy) * dx.min(dy))).min(0.2) as f32,
            uplift_dt: (s.uplift_mm_yr * 1.0e-3 * dt_yr) as f32,
            strata: s.strata.clamp(0.0, 1.0) as f32,
            thickness: s.layer_thickness_m.max(0.1) as f32,
            hard_fraction: s.hard_fraction.clamp(0.0, 1.0) as f32,
            tilt: [(tilt * az.cos()) as f32, (tilt * az.sin()) as f32],
            seed: (s.seed ^ (s.seed >> 32)) as u32,
        })
    }

    fn distance(&self, k: usize) -> f32 {
        match k {
            0 | 1 => self.dx,
            2 | 3 => self.dy,
            _ => self.diag,
        }
    }

    /// Face weight for talus transfer: the isotropic 9-point stencil.
    fn face_weight(k: usize) -> f32 {
        if k < 4 { 2.0 / 3.0 } else { 1.0 / 3.0 }
    }
}

/// PCG hash (same bits in `fluvial.comp`).
pub fn hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn hash01(v: u32) -> f32 {
    (hash(v) >> 8) as f32 * (1.0 / 16_777_216.0)
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rock at height `z` (metres) and position `x`, `y` (metres from the grid
/// origin), with the layers shifted by `warp` metres: (hardness 0..1, band
/// 0..1). The band is a per-layer value for colouring.
pub fn strata_at(c: &Constants, z: f32, warp: f32, x: f32, y: f32) -> (f32, f32) {
    let phase = (z + warp + c.tilt[0] * x + c.tilt[1] * y) / c.thickness;
    let layer = phase.floor();
    let f = phase - layer;
    let id = (layer as i32) as u32;
    let r = hash01(id ^ c.seed);
    let hf = (c.hard_fraction * (0.5 + r)).min(0.95);
    let hard = 1.0 - smoothstep(hf - 0.04, hf + 0.04, f);
    let band = hash01(id.wrapping_mul(2).wrapping_add(1) ^ c.seed);
    (hard * c.strata, band)
}

/// Optional per-cell inputs on the simulation grid.
#[derive(Clone, Copy, Default)]
pub struct Fields<'a> {
    pub strength: Option<&'a [f32]>,
    pub hardness: Option<&'a [f32]>,
    /// Shifts the strata vertically, metres.
    pub warp: Option<&'a [f32]>,
    /// Multiplies uplift.
    pub uplift: Option<&'a [f32]>,
}

fn at(f: Option<&[f32]>, i: usize, default: f32) -> f32 {
    f.map_or(default, |v| v[i])
}

/// Hardness of the rock at cell `i` when its surface is at `z`.
fn hardness(c: &Constants, f: &Fields, i: usize, z: f32) -> f32 {
    let w = c.width as usize;
    let (x, y) = ((i % w) as f32 * c.dx, (i / w) as f32 * c.dy);
    let (strata, _) = strata_at(c, z, at(f.warp, i, 0.0), x, y);
    strata.max(at(f.hardness, i, 0.0).clamp(0.0, 1.0))
}

fn neighbour(c: &Constants, i: usize, k: usize) -> Option<usize> {
    let w = c.width as i32;
    let (x, y) = ((i as i32) % w, (i as i32) / w);
    let (ox, oy) = OFFSETS[k];
    let (nx, ny) = (x + ox, y + oy);
    (nx >= 0 && ny >= 0 && nx < w && ny < c.height as i32).then(|| (ny * w + nx) as usize)
}

fn is_edge(c: &Constants, i: usize) -> bool {
    let w = c.width as usize;
    let (x, y) = (i % w, i / w);
    x == 0 || y == 0 || x + 1 == w || y + 1 == c.height as usize
}

/// Pass 0: one parallel step of depression filling: the new water surface
/// at each cell from the terrain `h` and the previous surface `w` (start from
/// high values; edges are outlets).
pub fn fill(c: &Constants, h: &[f32], w: &[f32]) -> Vec<f32> {
    (0..h.len())
        .into_par_iter()
        .map(|i| {
            if is_edge(c, i) {
                return h[i];
            }
            let mut lowest = f32::INFINITY;
            for k in 0..8 {
                let j = neighbour(c, i, k).expect("interior cells have 8 neighbours");
                lowest = lowest.min(w[j] + LAKE_SLOPE * c.distance(k));
            }
            h[i].max(lowest)
        })
        .collect()
}

/// Initial water surface: the terrain at the edges, far above it elsewhere
/// (filling then lowers it to the spill points).
pub fn initial_surface(c: &Constants, h: &[f32]) -> Vec<f32> {
    (0..h.len()).map(|i| if is_edge(c, i) { h[i] } else { h[i] + 1.0e5 }).collect()
}

/// After an erosion step from `h_old` to `h_new`: a lake keeps its surface
/// (rising with the land's uplift, so its gradient to the outlet survives)
/// unless its floor rises through it; dry ground stays dry.
pub fn carry_surface(c: &Constants, f: &Fields, h_old: &[f32], h_new: &[f32], w: &[f32]) -> Vec<f32> {
    (0..w.len())
        .into_par_iter()
        .map(|i| {
            if w[i] > h_old[i] {
                let lifted = if is_edge(c, i) { w[i] } else { w[i] + c.uplift_dt * at(f.uplift, i, 1.0) };
                lifted.max(h_new[i])
            } else {
                h_new[i]
            }
        })
        .collect()
}

/// Pass 1: the sum of `slope^p` over neighbours lower on the water surface
/// `w` (0 if none: the cell keeps its water).
pub fn weights(c: &Constants, w: &[f32]) -> Vec<f32> {
    (0..w.len())
        .into_par_iter()
        .map(|i| {
            let mut sum = 0.0f32;
            for k in 0..8 {
                let Some(j) = neighbour(c, i, k) else { continue };
                let s = (w[i] - w[j]) / c.distance(k);
                if s > 0.0 {
                    sum += s.powf(c.flow_exp);
                }
            }
            sum
        })
        .collect()
}

/// Pass 2: one Jacobi step of drainage area (m²) over the water surface.
pub fn accumulate(c: &Constants, w: &[f32], wsum: &[f32], area: &[f32]) -> Vec<f32> {
    let cell = c.dx * c.dy;
    (0..w.len())
        .into_par_iter()
        .map(|i| {
            let mut a = cell;
            for k in 0..8 {
                let Some(j) = neighbour(c, i, k) else { continue };
                if is_edge(c, j) || wsum[j] <= 0.0 {
                    continue; // Edge cells are outlets; pits keep their water.
                }
                let s = (w[j] - w[i]) / c.distance(k);
                if s > 0.0 {
                    a += area[j] * s.powf(c.flow_exp) / wsum[j];
                }
            }
            a
        })
        .collect()
}

/// Pass 3: one time step of erosion, hillslopes and uplift, given the water
/// surface `w`.
pub fn erode(c: &Constants, f: &Fields, h: &[f32], area: &[f32], w: &[f32]) -> Vec<f32> {
    (0..h.len())
        .into_par_iter()
        .map(|i| {
            let hi = h[i];
            if is_edge(c, i) {
                return hi;
            }
            let hard_i = hardness(c, f, i, hi);
            let tan_i = c.tan_soft + (c.tan_hard - c.tan_soft) * hard_i;
            let mut steepest = 0.0f32;
            let mut receiver_h = hi;
            let mut receiver_d = 1.0f32;
            let mut d = 0.0f32;
            for k in 0..8 {
                let j = neighbour(c, i, k).expect("interior cells have 8 neighbours");
                let hj = h[j];
                let dist = c.distance(k);
                // Rivers cut towards the water surface downstream (never below
                // a lake they flow into), so beds and lakes stay consistent.
                let s = (hi - w[j]) / dist;
                if s > steepest {
                    steepest = s;
                    receiver_h = w[j];
                    receiver_d = dist;
                }
                // Talus: material above the rock's angle of repose slides.
                let hard_j = hardness(c, f, j, hj);
                let tan_j = c.tan_soft + (c.tan_hard - c.tan_soft) * hard_j;
                let w = Constants::face_weight(k) * THERMAL_RATE;
                let out = (hi - hj - tan_i * dist).max(0.0);
                let inflow = (hj - hi - tan_j * dist).max(0.0);
                d += w * (inflow - out);
                // Soil creep (4-neighbour Laplacian).
                if k < 4 {
                    d += c.creep * (hj - hi);
                }
            }
            let lake = w[i] - hi;
            if lake > LAKE_MIN_DEPTH {
                d += LAKE_INFILL * lake;
            } else if steepest > 0.0 {
                let soft = 1.0 - 0.9 * hard_i;
                let f = c.k_dt * soft * (area[i].sqrt() - c.sqrt_channel).max(0.0) / receiver_d;
                d -= (hi - receiver_h) * f / (1.0 + f);
            }
            d += c.uplift_dt * at(f.uplift, i, 1.0);
            let next = hi + at(f.strength, i, 1.0).clamp(0.0, 1.0) * d;
            // A lake floor fills up to its surface but not through it, so the
            // lake's path to its outlet stays intact.
            if lake > 0.0 { next.min(w[i]) } else { next }
        })
        .collect()
}

/// Which mask [`mask`] computes (the same numbers as `fluvial.comp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MaskKind {
    Flow = 0,
    Wear = 1,
    Deposition = 2,
    Strata = 3,
    Rock = 4,
}

/// Pass 4: an output mask from the final state.
pub fn mask(c: &Constants, f: &Fields, kind: MaskKind, h: &[f32], h0: &[f32], area: &[f32], w: &[f32]) -> Vec<f32> {
    let width = c.width as usize;
    let uplift_total = c.uplift_dt * c.steps as f32;
    (0..h.len())
        .into_par_iter()
        .map(|i| match kind {
            MaskKind::Flow => {
                if w[i] - h[i] > LAKE_WATER_M {
                    return 1.0; // Open water.
                }
                let t = (area[i].ln() - FLOW_LO_M2.ln()) / (FLOW_HI_M2.ln() - FLOW_LO_M2.ln());
                t.clamp(0.0, 1.0)
            }
            MaskKind::Wear => {
                let v = (h0[i] - h[i]).max(0.0);
                v / (WEAR_HALF_M + v)
            }
            MaskKind::Deposition => {
                let v = (h[i] - h0[i] - uplift_total * at(f.uplift, i, 1.0)).max(0.0);
                v / (DEPOSITION_HALF_M + v)
            }
            MaskKind::Strata if c.strata <= 0.0 => 0.5, // No layers: one rock.
            MaskKind::Strata => {
                let (x, y) = ((i % width) as f32 * c.dx, (i / width) as f32 * c.dy);
                strata_at(c, h[i], at(f.warp, i, 0.0), x, y).1
            }
            MaskKind::Rock => hardness(c, f, i, h[i]),
        })
        .collect()
}

/// Heights, drainage area and water surface after the simulation.
pub struct Simulated {
    pub height: Vec<f32>,
    pub area: Vec<f32>,
    pub water: Vec<f32>,
}

/// Run every pass on the simulation grid from heights `h0`.
pub fn simulate(c: &Constants, f: &Fields, h0: &[f32], monitor: &dyn Monitor) -> Result<Simulated> {
    let mut h = h0.to_vec();
    let mut area = vec![c.dx * c.dy; h.len()];
    let mut water = initial_surface(c, &h);
    for pass in 0..c.warmup {
        water = fill(c, &h, &water);
        if pass % 64 == 0 {
            check(monitor)?;
        }
    }
    let wsum = weights(c, &water);
    for pass in 0..c.warmup {
        area = accumulate(c, &water, &wsum, &area);
        if pass % 64 == 0 {
            check(monitor)?;
        }
    }
    monitor.report(0.05);
    for step in 0..c.steps {
        for _ in 0..FILL_PASSES {
            water = fill(c, &h, &water);
        }
        let wsum = weights(c, &water);
        for _ in 0..FLOW_PASSES {
            area = accumulate(c, &water, &wsum, &area);
        }
        let next = erode(c, f, &h, &area, &water);
        water = carry_surface(c, f, &h, &next, &water);
        h = next;
        if step % 16 == 0 {
            check(monitor)?;
            monitor.report(0.05 + 0.9 * (step + 1) as f32 / c.steps as f32);
        }
    }
    for _ in 0..FILL_PASSES {
        water = fill(c, &h, &water);
    }
    Ok(Simulated { height: h, area, water })
}

/// Inputs of a fluvial run, on the evaluation grid.
pub struct Inputs<'a> {
    pub terrain: &'a Grid,
    pub strength: Option<&'a Grid>,
    pub hardness: Option<&'a Grid>,
    pub warp: Option<&'a Grid>,
    pub uplift: Option<&'a Grid>,
}

/// Results on the evaluation grid.
pub struct Output {
    pub height: Grid,
    pub flow: Grid,
    pub wear: Grid,
    pub deposition: Grid,
    pub strata: Grid,
    pub rock: Grid,
}

/// The simulation grid for `detail_m`: never finer than the evaluation grid.
pub fn sim_spec(spec: GridSpec, detail_m: f64) -> GridSpec {
    simulation_spec(spec, detail_m.max(0.01))
}

/// Erode `inputs.terrain` on the CPU. Simulates on [`sim_spec`] and adds the
/// change to the full-resolution terrain, so detail smaller than the
/// simulation cells survives.
pub fn solve(inputs: &Inputs, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    check(monitor)?;
    let spec = inputs.terrain.spec;
    let sim = sim_spec(spec, s.detail_m);
    let same = sim == spec;
    let on_sim = |g: &Grid| if same { g.clone() } else { resample(g, sim) };
    let terrain = on_sim(inputs.terrain);
    let (strength, hardness, warp, uplift) = (
        inputs.strength.map(on_sim),
        inputs.hardness.map(on_sim),
        inputs.warp.map(on_sim),
        inputs.uplift.map(on_sim),
    );
    let f = Fields {
        strength: strength.as_ref().map(|g| g.data.as_slice()),
        hardness: hardness.as_ref().map(|g| g.data.as_slice()),
        warp: warp.as_ref().map(|g| g.data.as_slice()),
        uplift: uplift.as_ref().map(|g| g.data.as_slice()),
    };
    let c = Constants::new(s, sim)?;
    let out = simulate(&c, &f, &terrain.data, monitor)?;
    check(monitor)?;

    let masks = [MaskKind::Flow, MaskKind::Wear, MaskKind::Deposition, MaskKind::Strata, MaskKind::Rock]
        .map(|k| Grid { spec: sim, data: mask(&c, &f, k, &out.height, &terrain.data, &out.area, &out.water) });
    let up = |g: Grid| {
        if same {
            g
        } else {
            Grid::from_fn(spec, |x, y| g.sample_bilinear_m(x, y))
        }
    };
    let height = if same {
        Grid { spec, data: out.height }
    } else {
        let delta = Grid {
            spec: sim,
            data: out.height.iter().zip(&terrain.data).map(|(a, b)| a - b).collect(),
        };
        Grid::from_fn_indexed(spec, |i, x, y| inputs.terrain.data[i] + delta.sample_bilinear_m(x, y))
    };
    let [flow, wear, deposition, strata, rock] = masks.map(up);
    monitor.report(1.0);
    Ok(Output { height, flow, wear, deposition, strata, rock })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Quiet;
    impl Monitor for Quiet {}

    fn settings() -> Settings {
        Settings {
            duration_kyr: 200.0,
            time_steps: 200,
            erosion: 1.0,
            flow_concentration: 2.0,
            channel_area_m2: 2.0e4,
            uplift_mm_yr: 0.0,
            creep_m2_yr: 0.01,
            talus_soft_deg: 35.0,
            talus_hard_deg: 70.0,
            strata: 0.0,
            layer_thickness_m: 40.0,
            hard_fraction: 0.4,
            tilt_deg: 0.0,
            tilt_azimuth_deg: 0.0,
            seed: 7,
            detail_m: 1.0,
        }
    }

    /// A tilted plane with a bump: water runs off one edge.
    fn slope(n: u32) -> Grid {
        let spec = GridSpec::new(n, n, [0.0, 0.0], [n as f64 * 20.0, n as f64 * 20.0]);
        Grid::from_fn(spec, |x, y| {
            let bump = (-(((x - 600.0).powi(2) + (y - 600.0).powi(2)) / 1.0e5)).exp() * 80.0;
            (y * 0.15 + bump + (x * 0.031).sin() * 2.0) as f32
        })
    }

    #[test]
    fn drainage_area_is_conserved_on_a_plane() {
        // On a plane draining south every cell's water reaches the south edge
        // row, so the outlet row collects (almost) the whole area.
        let n = 64u32;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [630.0, 630.0]);
        let g = Grid::from_fn(spec, |_, y| (1000.0 - y) as f32);
        let c = Constants::new(&settings(), spec).unwrap();
        // No basins on a plane: the water surface is the terrain.
        let w = weights(&c, &g.data);
        let mut a = vec![c.dx * c.dy; g.data.len()];
        for _ in 0..c.warmup {
            a = accumulate(&c, &g.data, &w, &a);
        }
        let n = n as usize;
        // Row n-1 is the low edge; the cells just above it carry n-2 rows each.
        let above = a[(n - 2) * n + n / 2] / (c.dx * c.dy);
        assert!((above - (n - 2) as f32).abs() < 1.5, "column drained {above} cells");
    }

    #[test]
    fn basins_fill_to_their_spill_point() {
        // A bowl in a plane draining south: the lake surface must be level
        // with the bowl's lowest rim and then slope (by LAKE_SLOPE) to it.
        let n = 48u32;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [470.0, 470.0]);
        let g = Grid::from_fn(spec, |x, y| {
            let bowl = 30.0 * (-(((x - 235.0).powi(2) + (y - 235.0).powi(2)) / 5000.0)).exp();
            (200.0 - y * 0.1 - bowl) as f32
        });
        let c = Constants::new(&settings(), spec).unwrap();
        let mut w = initial_surface(&c, &g.data);
        for _ in 0..c.warmup {
            w = fill(&c, &g.data, &w);
        }
        let centre = (n as usize / 2) * n as usize + n as usize / 2;
        assert!(w[centre] > g.data[centre] + 10.0, "the bowl holds a lake");
        // Every interior cell has a neighbour lower on the water surface: water drains.
        for i in 0..w.len() {
            if is_edge(&c, i) {
                continue;
            }
            let drains = (0..8).any(|k| neighbour(&c, i, k).is_some_and(|j| w[j] < w[i]));
            assert!(drains, "cell {i} is a pit on the water surface");
        }
    }

    #[test]
    fn erosion_cuts_valleys_and_keeps_edges() {
        let g = slope(96);
        let out = solve(
            &Inputs { terrain: &g, strength: None, hardness: None, warp: None, uplift: None },
            &settings(),
            &Quiet,
        )
        .unwrap();
        let worn: f32 = g.data.iter().zip(&out.height.data).map(|(a, b)| (a - b).max(0.0)).sum();
        assert!(worn > 1000.0, "only {worn} m³/cell² removed");
        let w = 96usize;
        for x in 0..w {
            assert_eq!(out.height.data[x], g.data[x], "edges are fixed outlets");
        }
        assert!(out.height.data.iter().all(|v| v.is_finite()));
        assert!(out.flow.data.iter().any(|&v| v > 0.5), "some cells drain a large area");
    }

    #[test]
    fn deterministic() {
        let g = slope(48);
        let run = || {
            solve(
                &Inputs { terrain: &g, strength: None, hardness: None, warp: None, uplift: None },
                &Settings { strata: 0.8, ..settings() },
                &Quiet,
            )
            .unwrap()
            .height
            .data
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn hard_layers_survive_longer() {
        let g = slope(64);
        let input = Inputs { terrain: &g, strength: None, hardness: None, warp: None, uplift: None };
        let soft = solve(&input, &settings(), &Quiet).unwrap();
        let layered = solve(&input, &Settings { strata: 1.0, hard_fraction: 0.8, ..settings() }, &Quiet).unwrap();
        let removed = |o: &Output| g.data.iter().zip(&o.height.data).map(|(a, b)| (a - b).max(0.0)).sum::<f32>();
        assert!(removed(&layered) < removed(&soft), "hard rock should erode less");
    }
}
