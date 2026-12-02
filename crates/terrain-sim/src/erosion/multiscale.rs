//! Multi-scale erosion (OpenTerrain), after Schott, Paris, Galin, Guérin et
//! al., "Terrain Amplification using Multi-scale Erosion" (ACM TOG 2024),
//! whose MIT-licensed shaders (github.com/H-Schott/MultiScaleErosion) this
//! follows pass for pass.
//!
//! The terrain is eroded on a pyramid of grids, coarsest first: big valleys
//! form on the coarse grids, and each finer level adds smaller gullies that
//! branch off them. Every pass is a fixed rule applied to the whole grid
//! (no random particles), so results are smooth and deterministic.
//!
//! Each level runs three kinds of passes, each many times (Jacobi style,
//! reading one buffer and writing the other):
//! 1. **Erosion**: water flow gathers from uphill neighbours, one cell per
//!    pass (shared in proportion to `slope^1.3`); stream power
//!    `k·flow^0.8·min(slope², 1)` lowers the cell, but never below its
//!    steepest downhill neighbour, so no pits form.
//! 2. **Thermal**: a cell gives a little material to every neighbour below
//!    the angle of repose and receives a little from every one above it, at
//!    most a share of the height above the repose slope (Schott moves a fixed
//!    amount, which overshoots near the angle and leaves grid-aligned
//!    streaks).
//!    The angle varies with a 3D noise of position and height (taken once
//!    per level, at its start), so slopes don't all settle at one angle and
//!    steep faces band with altitude.
//! 3. **Deposition**: sediment rides the flow; where it's more than the flow
//!    can carry it settles, filling hollows and valley floors. The grid's
//!    edges are outlets, so sediment can leave instead of filling the land
//!    around the edges like a basin.
//!
//! Between levels the change so far is upsampled (bicubic) and added to the
//! input resampled to the finer level, so the input's own fine detail
//! survives. The CPU version runs the same passes and arithmetic as
//! `shaders/multiscale.comp`; it's the reference, and slow at large sizes.

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use crate::hydrology::drainage::{resample, simulation_spec};
use crate::{Monitor, Result, check, invalid};

/// Schott's passes per level, coarsest level first: erosion, thermal and
/// deposition (their "Results" preset, 256² to 2048²).
pub const SCHEDULE: [[u32; 3]; 4] = [[3000, 600, 2000], [1500, 1000, 700], [700, 2000, 200], [400, 6000, 150]];
/// Thermal passes are batched: this many of Schott's passes run as one that
/// moves as much material (his per-pass amount is tiny, so the result looks
/// the same at a fraction of the cost).
pub const THERMAL_BATCH: u32 = 8;
/// Most of the height above the repose slope a thermal pass moves between
/// two cells: a cell has up to eight partners, so this keeps every pass from
/// overshooting the angle.
pub const THERMAL_SHARE: f32 = 1.0 / 16.0;
/// Coarsest cell size as a share of the Erosion scale.
pub const COARSE_SHARE: f64 = 1.0 / 8.0;
/// Cell size (m) at which every pass is as strong as Schott's; other cell
/// sizes are scaled from it (see [`Constants::new`]).
pub const REF_CELL_M: f64 = 32.0;
/// Erosion per pass at Downcutting 1 (Schott's `k`).
const K: f32 = 0.0005;
/// Thermal material per pass per m² of a REF_CELL_M cell at Shape 1
/// (Schott's `eps`).
const EPS: f32 = 0.00005;
/// Flow-sharing exponent and stream-power exponents.
const FLOW_P: f32 = 1.3;
const P_SA: f32 = 0.8;
const MAX_SPE: f32 = 10000.0;
/// Rain per pass in the deposition passes, per m² of a REF_CELL_M cell
/// (Schott's `rain·cellArea` with its 1e-5 area scale).
const RAIN: f32 = 2.6e-5;
/// Repose-angle noise frequency (1/m).
const NOISE_FREQ: f32 = 0.0023;
/// Depth (m) at which Wear and Deposition reach one half.
pub const WEAR_HALF_M: f32 = 20.0;
pub const DEPOSITION_HALF_M: f32 = 5.0;

/// Settings, as on the Multiscale Erosion node.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Multiplies every level's pass counts.
    pub duration: f64,
    /// Multiplies the erosion rate.
    pub downcutting: f64,
    /// Erosion rate on the finest level relative to the coarsest (1 = all
    /// alike); levels between are interpolated by position in the pyramid.
    /// Below 1, fine gullies cut less deep while big valleys keep their
    /// depth.
    pub gully_depth: f64,
    /// Size of the largest valleys (m): the coarsest level's cells are an
    /// eighth of it.
    pub erosion_scale_m: f64,
    /// Finest level's cell size (m).
    pub detail_m: f64,
    /// Multiplies thermal erosion.
    pub shape: f64,
    pub repose_deg: f64,
    /// Relative spread of the angle of repose (0 = uniform).
    pub repose_variation: f64,
    /// Deposition strength (0 = none).
    pub deposition: f64,
    pub seed: u64,
}

/// Passes on one level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub spec: GridSpec,
    pub erosion: u32,
    pub thermal: u32,
    pub deposition: u32,
    /// Multiplies Downcutting on this level (Gully depth, by position in
    /// the pyramid: 1 on the coarsest level).
    pub downcutting: f32,
}

/// The f32 values a level's passes use, shared with the GPU kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub width: u32,
    pub height: u32,
    pub dx: f32,
    pub dy: f32,
    pub diag: f32,
    pub k: f32,
    /// Thermal material per pass (m).
    pub matter: f32,
    pub tan_repose: f32,
    pub variation: f32,
    pub deposition: f32,
    /// Rain per pass and cell.
    pub rain: f32,
    /// World position of sample (0, 0) (for the angle noise).
    pub origin: [f32; 2],
    pub seed: u32,
}

impl Constants {
    pub fn new(s: &Settings, spec: GridSpec) -> Self {
        let [dx, dy] = spec.cell_size_m();
        // Every pass is scaled so that a level does the same in its own
        // cells whatever their size (`r` = cell size over REF_CELL_M): a
        // terrain twice the size, eroded at twice the scale, comes out the
        // same shape twice as large. Schott's constants hold at REF_CELL_M.
        // - Erosion: stream power `k·flow^0.8·S²` with flow in metres
        //   (cells × diagonal) is ∝ r^0.8, so k takes the other r^0.2.
        // - Thermal: material per pass ∝ r (Schott's is ∝ cell area).
        // - Deposition: its height change is ∝ `(rain·cells)^0.3`, so rain
        //   ∝ r^(10/3) makes it ∝ r.
        let r = ((dx * dy).sqrt() / REF_CELL_M) as f32;
        let ref_area = (REF_CELL_M * REF_CELL_M) as f32;
        Self {
            width: spec.width,
            height: spec.height,
            dx: dx as f32,
            dy: dy as f32,
            diag: (dx * dx + dy * dy).sqrt() as f32,
            k: K * s.downcutting.max(0.0) as f32 * r.powf(0.2),
            matter: EPS * THERMAL_BATCH as f32 * s.shape.max(0.0) as f32 * ref_area * r,
            tan_repose: s.repose_deg.clamp(1.0, 89.0).to_radians().tan() as f32,
            variation: s.repose_variation.clamp(0.0, 0.9) as f32,
            deposition: s.deposition.max(0.0) as f32,
            rain: RAIN * ref_area * r.powf(10.0 / 3.0),
            origin: [spec.origin_m[0] as f32, spec.origin_m[1] as f32],
            seed: (s.seed ^ (s.seed >> 32)) as u32,
        }
    }

    /// The constants for one level: as [`Constants::new`], with the level's
    /// own downcutting.
    pub fn for_level(s: &Settings, level: &Level) -> Self {
        let mut c = Self::new(s, level.spec);
        c.k *= level.downcutting;
        c
    }

    fn n(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// Grids from `finest` up, halving until the next would be coarser than
/// `coarse` metres or smaller than 9 samples; coarsest first.
fn pyramid(finest: GridSpec, coarse: f64) -> Vec<GridSpec> {
    let mut specs = vec![finest];
    loop {
        let last = *specs.last().unwrap();
        let cell = last.cell_size_m();
        let (w, h) = ((last.width - 1).div_ceil(2) + 1, (last.height - 1).div_ceil(2) + 1);
        if cell[0].max(cell[1]) * 2.0 > coarse * 1.001 || w < 9 || h < 9 {
            break;
        }
        specs.push(GridSpec::new(w, h, last.origin_m, last.extent_m));
    }
    specs.reverse();
    specs
}

/// The level pyramid for the simulation grid `sim`, coarsest first.
///
/// Pass counts and Gully depth follow each level's cell size, taken from
/// the full pyramid down to Detail size. A coarser `sim` (a preview) runs
/// the full pyramid's coarse levels as they are and leaves out the finest,
/// so it shows the same valleys the full resolution would.
pub fn levels(s: &Settings, sim: GridSpec) -> Result<Vec<Level>> {
    if sim.width < 3 || sim.height < 3 {
        return Err(invalid("multiscale erosion needs at least 3 × 3 cells"));
    }
    let coarse = coarse_m(s);
    let specs = pyramid(sim, coarse);
    let full: Vec<f64> = pyramid(detail_spec(sim, s.detail_m), coarse).iter().map(|g| cell_m(*g)).collect();
    let count = full.len();
    // Position of a cell size in the full pyramid: 0 coarsest, 1 finest.
    let position = |cell: f64| -> f64 {
        if count == 1 {
            return 1.0;
        }
        let (finest, coarsest) = (full[count - 1], full[0]);
        ((coarsest / cell).ln() / (coarsest / finest).ln()).clamp(0.0, 1.0)
    };
    let duration = s.duration.max(0.0);
    Ok(specs
        .into_iter()
        .map(|spec| {
            let t = position(cell_m(spec));
            let row = (t * 3.0).round() as usize;
            let [erosion, thermal, deposition] = SCHEDULE[row].map(|n| (n as f64 * duration).round() as u32);
            let downcutting = (1.0 + (s.gully_depth.max(0.0) - 1.0) * t) as f32;
            Level { spec, erosion, thermal: thermal.div_ceil(THERMAL_BATCH), deposition, downcutting }
        })
        .collect())
}

/// The grid over `spec`'s area with cells of `detail_m` (what
/// [`sim_spec`] gives at full resolution).
fn detail_spec(spec: GridSpec, detail_m: f64) -> GridSpec {
    let samples = |extent: f64| {
        ((extent / detail_m.max(0.01)).round() as u32 + 1).clamp(2, terrain_field::grid::MAX_RESOLUTION)
    };
    GridSpec::new(samples(spec.extent_m[0]), samples(spec.extent_m[1]), spec.origin_m, spec.extent_m)
}

/// A grid's cell size (m), the larger of its two sides.
fn cell_m(spec: GridSpec) -> f64 {
    let [dx, dy] = spec.cell_size_m();
    dx.max(dy)
}

/// Neighbour offsets, Schott's order: N, NE, E, SE, S, SW, W, NW.
pub const NEXT8: [(i32, i32); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];

/// PCG hash (same bits in the kernel).
pub fn hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn lattice(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash(x as u32 ^ hash(y as u32 ^ hash(z as u32 ^ seed)));
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// 3D value noise in 0..1 (smoothstep-blended lattice values).
pub fn value_noise(p: [f32; 3], seed: u32) -> f32 {
    let i = p.map(|v| v.floor());
    let f: [f32; 3] = std::array::from_fn(|k| p[k] - i[k]);
    let u = f.map(|t| t * t * (3.0 - 2.0 * t));
    let [x, y, z] = i.map(|v| v as i32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c = |dx: i32, dy: i32, dz: i32| lattice(x + dx, y + dy, z + dz, seed);
    let x00 = mix(c(0, 0, 0), c(1, 0, 0), u[0]);
    let x10 = mix(c(0, 1, 0), c(1, 1, 0), u[0]);
    let x01 = mix(c(0, 0, 1), c(1, 0, 1), u[0]);
    let x11 = mix(c(0, 1, 1), c(1, 1, 1), u[0]);
    mix(mix(x00, x10, u[1]), mix(x01, x11, u[1]), u[2])
}

#[inline]
fn inside(c: &Constants, x: i32, y: i32) -> bool {
    x >= 0 && y >= 0 && x < c.width as i32 && y < c.height as i32
}

#[inline]
fn dist(c: &Constants, k: usize) -> f32 {
    let (ox, oy) = NEXT8[k];
    let (a, b) = (ox as f32 * c.dx, oy as f32 * c.dy);
    (a * a + b * b).sqrt()
}

/// Slope from cell (x, y) down to its neighbour `k` (0 outside the grid).
#[inline]
fn slope_to(c: &Constants, z: &[f32], x: i32, y: i32, k: usize) -> f32 {
    let (nx, ny) = (x + NEXT8[k].0, y + NEXT8[k].1);
    if !inside(c, x, y) || !inside(c, nx, ny) {
        return 0.0;
    }
    let w = c.width as i32;
    (z[(y * w + x) as usize] - z[(ny * w + nx) as usize]) / dist(c, k)
}

/// Share of cell (x, y)'s flow sent to each neighbour (`slope^1.3`, downhill
/// only).
fn flow_weights(c: &Constants, z: &[f32], x: i32, y: i32) -> [f32; 8] {
    let mut sn = [-1.0f32; 8];
    let mut sum = 0.0f32;
    for (k, s) in sn.iter_mut().enumerate() {
        let slope = slope_to(c, z, x, y, k);
        if slope > 0.0 {
            *s = slope.abs().powf(FLOW_P);
            sum += *s;
        }
    }
    let sum = if sum < 0.00001 { 1.0 } else { sum };
    sn.map(|s| s / sum)
}

/// Flow (or sediment) arriving at (x, y) from its neighbours.
fn incoming(c: &Constants, z: &[f32], from: &[f32], x: i32, y: i32) -> f32 {
    let w = c.width as i32;
    let mut total = 0.0f32;
    for (k, (ox, oy)) in NEXT8.iter().enumerate() {
        let (qx, qy) = (x + ox, y + oy);
        if !inside(c, qx, qy) {
            continue;
        }
        let share = flow_weights(c, z, qx, qy)[(k + 4) % 8];
        if share > 0.0 {
            total += share * from[(qy * w + qx) as usize];
        }
    }
    total
}

/// Steepest downhill neighbour of (x, y): (direction, slope), or `None`.
fn steepest(c: &Constants, z: &[f32], x: i32, y: i32) -> Option<(usize, f32)> {
    let mut best = None;
    let mut max = 0.0f32;
    for k in 0..8 {
        let s = slope_to(c, z, x, y, k);
        if s > max {
            max = s;
            best = Some((k, s));
        }
    }
    best
}

fn strength_at(strength: Option<&[f32]>, i: usize) -> f32 {
    strength.map_or(1.0, |m| m[i].clamp(0.0, 1.0))
}

/// One erosion pass: `z, stream` into `z_out, stream_out`.
pub fn erosion_pass(
    c: &Constants,
    strength: Option<&[f32]>,
    z: &[f32],
    stream: &[f32],
    z_out: &mut [f32],
    stream_out: &mut [f32],
) {
    let w = c.width as i32;
    z_out
        .par_iter_mut()
        .zip(stream_out.par_iter_mut())
        .enumerate()
        .for_each(|(i, (zo, so))| {
            let (x, y) = (i as i32 % w, i as i32 / w);
            let flow = c.diag + incoming(c, z, stream, x, y);
            let (receiver, slope) = match steepest(c, z, x, y) {
                Some((k, s)) => (z[((y + NEXT8[k].1) * w + x + NEXT8[k].0) as usize], s),
                None => (z[i], 0.0),
            };
            let spe = (flow.powf(P_SA) * slope.powf(2.0).clamp(0.0, 1.0)).clamp(0.0, MAX_SPE) * c.k;
            let eroded = (z[i] - spe).max(receiver);
            *zo = z[i] + strength_at(strength, i) * (eroded - z[i]);
            *so = flow;
        });
}

/// Each cell's angle of repose (as a tangent) for heights `z`.
pub fn repose_field(c: &Constants, z: &[f32]) -> Vec<f32> {
    let w = c.width as usize;
    (0..c.n())
        .into_par_iter()
        .map(|i| {
            let p = [
                (c.origin[0] + (i % w) as f32 * c.dx) * NOISE_FREQ,
                (c.origin[1] + (i / w) as f32 * c.dy) * NOISE_FREQ,
                z[i] * NOISE_FREQ,
            ];
            c.tan_repose * (1.0 + c.variation * (2.0 * value_noise(p, c.seed) - 1.0))
        })
        .collect()
}

/// One thermal pass: `z` into `z_out`, with angles `repose` (tangents).
pub fn thermal_pass(c: &Constants, strength: Option<&[f32]>, repose: &[f32], z: &[f32], z_out: &mut [f32]) {
    let w = c.width as i32;
    z_out.par_iter_mut().enumerate().for_each(|(i, zo)| {
        let (x, y) = (i as i32 % w, i as i32 / w);
        let zi = z[i];
        let tan = repose[i];
        let mut change = 0.0f32;
        for (k, (ox, oy)) in NEXT8.iter().enumerate() {
            let (nx, ny) = (x + ox, y + oy);
            if !inside(c, nx, ny) {
                continue;
            }
            let n = (ny * w + nx) as usize;
            let zn = z[n];
            let d = dist(c, k);
            // Both cells of a pair move the same amount (so material is
            // conserved), at most a share of the height above the repose
            // slope: a fixed amount overshoots near the angle and leaves
            // grid-aligned streaks.
            let excess = (zn - zi).abs() - tan.min(repose[n]) * d;
            if excess > 0.0 {
                change += c.matter.min(excess * THERMAL_SHARE).copysign(zn - zi);
            }
        }
        *zo = zi + strength_at(strength, i) * change;
    });
}

/// One deposition pass: `z, stream, sed` into the `_out` buffers.
#[allow(clippy::too_many_arguments)]
pub fn deposition_pass(
    c: &Constants,
    strength: Option<&[f32]>,
    z: &[f32],
    stream: &[f32],
    sed: &[f32],
    z_out: &mut [f32],
    stream_out: &mut [f32],
    sed_out: &mut [f32],
) {
    let w = c.width as i32;
    let results: Vec<(f32, f32, f32)> = (0..c.n())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i as i32 % w, i as i32 / w);
            let flow = c.rain + incoming(c, z, stream, x, y);
            // Edge cells are outlets: the sediment reaching them leaves the
            // grid, so it can't pile up against the edges and fill the land
            // around them like a basin.
            if x == 0 || y == 0 || x == w - 1 || y == c.height as i32 - 1 {
                return (z[i], flow, 0.0);
            }
            let slope = steepest(c, z, x, y).map_or(0.0, |(_, s)| s);
            // Sediment stays only in pits; elsewhere it has moved on.
            let mut s = if slope > 0.0 { 0.0 } else { sed[i] };
            s += incoming(c, z, sed, x, y);
            let power = flow.powf(0.3) * slope.powf(2.0).clamp(0.0, 1.0);
            let mut h = z[i];
            if c.deposition * s > power {
                let deposit = s.min((c.deposition * s - power) * 0.1);
                h += strength_at(strength, i) * deposit;
                s = (s - deposit).max(0.0);
            }
            s += 0.1 * power;
            (h, flow, s)
        })
        .collect();
    for (i, (h, f, s)) in results.into_iter().enumerate() {
        z_out[i] = h;
        stream_out[i] = f;
        sed_out[i] = s;
    }
}

/// Catmull–Rom weights for fraction `t`.
#[inline]
pub fn cubic_weights(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// Bicubic sample of `src` (`sw × sh`) at fractional sample position (x, y).
pub fn bicubic(src: &[f32], sw: u32, sh: u32, x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (wx, wy) = (cubic_weights(x - ix), cubic_weights(y - iy));
    let (ix, iy) = (ix as i32, iy as i32);
    let mut total = 0.0f32;
    for (j, wyj) in wy.iter().enumerate() {
        let yy = (iy + j as i32 - 1).clamp(0, sh as i32 - 1) as usize;
        let mut row = 0.0f32;
        for (k, wxk) in wx.iter().enumerate() {
            let xx = (ix + k as i32 - 1).clamp(0, sw as i32 - 1) as usize;
            row += wxk * src[yy * sw as usize + xx];
        }
        total += wyj * row;
    }
    total
}

/// The next level's starting heights: its input plus the change so far on
/// the coarser level (`z − input`), upsampled bicubically.
pub fn upsample(coarse: &Constants, z: &[f32], input: &[f32], fine: &Constants, fine_input: &[f32]) -> Vec<f32> {
    let delta: Vec<f32> = z.iter().zip(input).map(|(a, b)| a - b).collect();
    let sx = (coarse.width - 1) as f32 / (fine.width - 1) as f32;
    let sy = (coarse.height - 1) as f32 / (fine.height - 1) as f32;
    let fw = fine.width as usize;
    (0..fine.n())
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % fw) as f32 * sx, (i / fw) as f32 * sy);
            fine_input[i] + bicubic(&delta, coarse.width, coarse.height, x, y)
        })
        .collect()
}

/// The simulation grid for output grid `spec`: the Detail size grid, or for
/// an output much coarser than Detail size (a preview), the level of the
/// full pyramid nearest its cell size, so a preview runs exactly the full
/// resolution's coarse levels.
pub fn sim_spec(spec: GridSpec, s: &Settings) -> GridSpec {
    let detail = s.detail_m.max(0.01);
    let sim = simulation_spec(spec, detail);
    if sim != spec {
        return sim;
    }
    let target = cell_m(spec).ln();
    pyramid(detail_spec(spec, detail), coarse_m(s))
        .into_iter()
        .min_by(|a, b| (cell_m(*a).ln() - target).abs().total_cmp(&(cell_m(*b).ln() - target).abs()))
        .unwrap_or(spec)
}

/// The coarsest level's target cell size (m).
fn coarse_m(s: &Settings) -> f64 {
    s.erosion_scale_m.max(1.0) * COARSE_SHARE
}

/// The input resampled to every level.
pub fn level_inputs(terrain: &Grid, levels: &[Level]) -> Vec<Vec<f32>> {
    levels
        .iter()
        .map(|l| if l.spec == terrain.spec { terrain.data.clone() } else { resample(terrain, l.spec).data })
        .collect()
}

/// Final state on the simulation grid.
pub struct State {
    pub spec: GridSpec,
    pub height: Vec<f32>,
    /// The finest level's input (the reference for Wear and Deposition).
    pub input: Vec<f32>,
    /// The last erosion pass's flow.
    pub flow: Vec<f32>,
}

/// Run every level from `terrain` (already on any grid; resampled per level).
pub fn simulate(
    s: &Settings,
    levels: &[Level],
    terrain: &Grid,
    strength: Option<&Grid>,
    monitor: &dyn Monitor,
) -> Result<State> {
    let inputs = level_inputs(terrain, levels);
    let total: u64 = levels.iter().map(|l| (l.erosion + l.thermal + l.deposition) as u64).sum::<u64>().max(1);
    let mut done = 0u64;
    let mut z = inputs[0].clone();
    let mut flow = vec![0.0; z.len()];
    for (l, level) in levels.iter().enumerate() {
        let c = Constants::for_level(s, level);
        let n = c.n();
        if l > 0 {
            let prev = Constants::new(s, levels[l - 1].spec);
            z = upsample(&prev, &z, &inputs[l - 1], &c, &inputs[l]);
        }
        let mask = strength.map(|m| if m.spec == level.spec { m.data.clone() } else { resample(m, level.spec).data });
        let mask = mask.as_deref();
        let mut z2 = vec![0.0; n];
        let (mut st, mut st2) = (vec![0.0; n], vec![0.0; n]);
        let mut tick = |count: u32| -> Result<()> {
            done += count as u64;
            check(monitor)?;
            monitor.report(done as f32 / total as f32);
            Ok(())
        };
        for p in 0..level.erosion {
            erosion_pass(&c, mask, &z, &st, &mut z2, &mut st2);
            std::mem::swap(&mut z, &mut z2);
            std::mem::swap(&mut st, &mut st2);
            if p % 64 == 63 {
                tick(64)?;
            }
        }
        flow = st;
        let repose = if level.thermal > 0 { repose_field(&c, &z) } else { Vec::new() };
        for p in 0..level.thermal {
            thermal_pass(&c, mask, &repose, &z, &mut z2);
            std::mem::swap(&mut z, &mut z2);
            if p % 64 == 63 {
                tick(64)?;
            }
        }
        let (mut st, mut st2) = (vec![0.0; n], vec![0.0; n]);
        let (mut sed, mut sed2) = (vec![0.0; n], vec![0.0; n]);
        for p in 0..level.deposition {
            deposition_pass(&c, mask, &z, &st, &sed, &mut z2, &mut st2, &mut sed2);
            std::mem::swap(&mut z, &mut z2);
            std::mem::swap(&mut st, &mut st2);
            std::mem::swap(&mut sed, &mut sed2);
            if p % 64 == 63 {
                tick(64)?;
            }
        }
    }
    let last = levels.last().unwrap();
    Ok(State { spec: last.spec, height: z, input: inputs.last().unwrap().clone(), flow })
}

/// Which output a mask pass computes (the same numbers as the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Output {
    Height = 0,
    Flow = 1,
    Wear = 2,
    Deposition = 3,
}

/// Flow as a 0..1 mask: log of the upstream length over the cell diagonal,
/// relative to the whole grid's.
pub fn flow_mask(c: &Constants, flow: f32) -> f32 {
    let top = (c.n() as f32).ln();
    ((flow / c.diag).max(1.0).ln() / top).clamp(0.0, 1.0)
}

/// One output on the simulation grid.
pub fn output(c: &Constants, st: &State, which: Output) -> Vec<f32> {
    (0..c.n())
        .into_par_iter()
        .map(|i| {
            let change = st.height[i] - st.input[i];
            match which {
                Output::Height => st.height[i],
                Output::Flow => flow_mask(c, st.flow[i]),
                Output::Wear => {
                    let v = (-change).max(0.0);
                    v / (WEAR_HALF_M + v)
                }
                Output::Deposition => {
                    let v = change.max(0.0);
                    v / (DEPOSITION_HALF_M + v)
                }
            }
        })
        .collect()
}

pub struct Outputs {
    pub height: Grid,
    pub flow: Grid,
    pub wear: Grid,
    pub deposition: Grid,
}

/// Erode on the CPU (the reference for the GPU kernel).
pub fn solve(terrain: &Grid, strength: Option<&Grid>, s: &Settings, monitor: &dyn Monitor) -> Result<Outputs> {
    check(monitor)?;
    let spec = terrain.spec;
    let sim = sim_spec(spec, s);
    let levels = levels(s, sim)?;
    let st = simulate(s, &levels, terrain, strength, monitor)?;
    let c = Constants::new(s, sim);
    let same = sim == spec;
    let grid = |which| Grid { spec: sim, data: output(&c, &st, which) };
    let up = |g: Grid| if same { g } else { Grid::from_fn(spec, |x, y| g.sample_bilinear_m(x, y)) };
    let height = if same {
        grid(Output::Height)
    } else {
        let delta = Grid { spec: sim, data: st.height.iter().zip(&st.input).map(|(a, b)| a - b).collect() };
        Grid::from_fn_indexed(spec, |i, x, y| terrain.data[i] + delta.sample_bilinear_m(x, y))
    };
    Ok(Outputs {
        height,
        flow: up(grid(Output::Flow)),
        wear: up(grid(Output::Wear)),
        deposition: up(grid(Output::Deposition)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Quiet;
    impl Monitor for Quiet {}

    fn settings() -> Settings {
        Settings {
            duration: 0.1,
            downcutting: 1.0,
            gully_depth: 1.0,
            erosion_scale_m: 320.0,
            detail_m: 10.0,
            shape: 1.0,
            repose_deg: 33.0,
            repose_variation: 0.22,
            deposition: 1.0,
            seed: 1,
        }
    }

    fn cone(n: u32, cell: f64) -> Grid {
        let size = (n - 1) as f64 * cell;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [size, size]);
        Grid::from_fn(spec, |x, y| {
            let r = ((x - size / 2.0).powi(2) + (y - size / 2.0).powi(2)).sqrt();
            ((size * 0.45 - r).max(0.0) * 0.6 + (x * 0.05).sin() * 2.0 + (y * 0.037).cos() * 2.0) as f32
        })
    }

    #[test]
    fn pyramid_runs_coarse_to_fine() {
        let sim = GridSpec::new(129, 129, [0.0, 0.0], [1280.0, 1280.0]);
        let l = levels(&settings(), sim).unwrap();
        let sizes: Vec<u32> = l.iter().map(|l| l.spec.width).collect();
        assert_eq!(sizes, vec![33, 65, 129], "10 m → 40 m coarsest");
        assert_eq!(l[0].erosion, 300);
        assert_eq!(l[2].thermal, 600 / THERMAL_BATCH);
    }

    #[test]
    fn carves_valleys_without_pits_and_is_deterministic() {
        let g = cone(65, 10.0);
        let run = || solve(&g, None, &settings(), &Quiet).unwrap();
        let out = run();
        assert!(out.height.data.iter().all(|v| v.is_finite()));
        let worn = out.wear.data.iter().filter(|v| **v > 0.01).count();
        assert!(worn > 200, "only {worn} cells worn");
        assert_eq!(out.height.data, run().height.data);
    }

    #[test]
    fn erosion_never_digs_below_the_receiver() {
        let g = cone(33, 10.0);
        let c = Constants::new(&Settings { downcutting: 1000.0, ..settings() }, g.spec);
        let n = c.n();
        let (mut z2, mut st2) = (vec![0.0; n], vec![0.0; n]);
        let st = vec![1.0e6; n];
        erosion_pass(&c, None, &g.data, &st, &mut z2, &mut st2);
        let w = 33i32;
        for i in 0..n {
            let (x, y) = (i as i32 % w, i as i32 / w);
            let lowest = NEXT8
                .iter()
                .filter(|(ox, oy)| inside(&c, x + ox, y + oy))
                .map(|(ox, oy)| g.data[((y + oy) * w + x + ox) as usize])
                .fold(g.data[i], f32::min);
            // `z + 1·(eroded − z)` may round a few ulps below `eroded`.
            assert!(z2[i] >= lowest - 1.0e-4 * lowest.abs().max(1.0), "cell {i}: {} below {lowest}", z2[i]);
        }
    }

    #[test]
    fn gully_depth_scales_finer_levels_only() {
        let sim = GridSpec::new(257, 257, [0.0, 0.0], [2560.0, 2560.0]);
        let s = Settings { gully_depth: 0.25, ..settings() };
        let levels = levels(&s, sim).unwrap();
        assert!(levels.len() >= 3, "{}", levels.len());
        assert_eq!(levels[0].downcutting, 1.0, "the coarsest level keeps full downcutting");
        assert_eq!(levels.last().unwrap().downcutting, 0.25, "the finest level takes Gully depth");
        assert!(levels.windows(2).all(|w| w[1].downcutting < w[0].downcutting));
        let full = levels_default(sim);
        assert!(full.iter().all(|l| l.downcutting == 1.0), "Gully depth 1 changes nothing");

        // Lower Gully depth erodes less in total.
        let g = cone(129, 10.0);
        let eroded = |gully| {
            let out = solve(&g, None, &Settings { gully_depth: gully, ..settings() }, &Quiet).unwrap();
            g.data.iter().zip(&out.height.data).map(|(a, b)| (a - b).max(0.0) as f64).sum::<f64>()
        };
        assert!(eroded(0.2) < eroded(1.0));
    }

    fn levels_default(sim: GridSpec) -> Vec<Level> {
        levels(&settings(), sim).unwrap()
    }

    #[test]
    fn previews_run_the_full_pyramids_coarse_levels() {
        // Detail size 6 m gives a pyramid that 32 m previews don't divide.
        let s = Settings { detail_m: 6.0, erosion_scale_m: 1000.0, ..settings() };
        let world = GridSpec::new(256, 256, [0.0, 0.0], [8192.0, 8192.0]);
        let full = levels(&s, sim_spec(GridSpec::new(2048, 2048, [0.0, 0.0], [8192.0, 8192.0]), &s)).unwrap();
        let preview = levels(&s, sim_spec(world, &s)).unwrap();
        assert!(preview.len() < full.len());
        assert_eq!(preview[..], full[..preview.len()], "same grids, passes and downcutting");
    }

    #[test]
    fn twice_the_world_at_twice_the_scale_erodes_twice_as_deep() {
        // The same steep cone (50°) at 1× and 2× (the angle noise is in metres,
        // so off).
        let run = |f: f64| {
            let small = cone(65, 10.0);
            let size = 640.0 * f;
            let g = Grid {
                spec: GridSpec::new(65, 65, [0.0, 0.0], [size, size]),
                data: small.data.iter().map(|v| 2.0 * v * f as f32).collect(),
            };
            let s = Settings { erosion_scale_m: 320.0 * f, detail_m: 10.0 * f, repose_variation: 0.0, ..settings() };
            let out = solve(&g, None, &s, &Quiet).unwrap();
            out.height.data.iter().zip(&g.data).map(|(a, b)| (a - b) as f64 / f).collect::<Vec<_>>()
        };
        let (a, b) = (run(1.0), run(2.0));
        let mean = a.iter().map(|v| v.abs()).sum::<f64>() / a.len() as f64;
        let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f64>() / a.len() as f64;
        assert!(mean > 0.5, "erodes ({mean} m)");
        assert!(diff < 0.02 * mean, "change differs by {diff} m against {mean} m");
    }

    #[test]
    fn zero_duration_changes_nothing() {
        let g = cone(33, 10.0);
        let out = solve(&g, None, &Settings { duration: 0.0, ..settings() }, &Quiet).unwrap();
        for (a, b) in out.height.data.iter().zip(&g.data) {
            assert!((a - b).abs() < 1.0e-3);
        }
    }
}
