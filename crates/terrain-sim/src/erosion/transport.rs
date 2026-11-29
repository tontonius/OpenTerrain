//! Erosion by stochastic geomorphological transport (OpenTerrain).
//!
//! After McDonald & Cordonnier, "Stochastic geomorphological transport for
//! terrain erosion simulation" (ACM TOG 45(4), SIGGRAPH 2026). Water, flow
//! velocity (momentum) and suspended sediment are quasi-static transported
//! quantities: each satisfies `∇·(φ v) = S − R φ`. Their value in a cell is
//! the sum of attenuated contributions from every upstream point (the
//! paper's superposition integral), estimated by Monte Carlo: particles
//! start at uniformly random points with their local source and walk one
//! cell at a time along the current velocity field, adding `S·M` to each cell
//! they cross while `M` decays as `exp(−Δx R / |v|)`.
//!
//! Each geological time step:
//! 0. **Slope** field `∇z` per cell.
//! 1. **Particles**, `samples_per_cell` per cell, each carrying three sources
//!    from its start point and three attenuations:
//!    - water: source 1 (scaled by rainfall later), decay evapotranspiration `kₑ`;
//!    - momentum: source `−g∇z`, decay by bed friction `f_D·|v| / (8 h_f)`;
//!    - sediment: source the local erosion of the last step, decay deposition
//!      `k_d / h_f`;
//!    - each cell crossed gets the source times the attenuation averaged over
//!      the cell, `M·(1 − e^{−a})/a` with `a = Δx·R/|v|` (exact for a constant
//!      decay across the cell; without it, strong friction in thin water films
//!      would be ignored within a cell);
//!    - sums go into integer fixed point, so the result doesn't depend on the
//!      order particles finish in (on the GPU they add with atomics).
//! 2. **Resolve**: each cell's sums become velocity, water depth `h_f` and
//!    sediment `h_s`, then blend into the previous values (temporal filter β).
//!    The flux through the cell's outflow edges is `Δx(|vₓ|+|v_y|)·φ`. For
//!    velocity itself that gives `v(|vₓ|+|v_y|) = P`, solved exactly for
//!    `|v| = √(|P| / (|dₓ|+|d_y|))` along `d = P/|P|`; water and sediment
//!    then divide by the new outflow flux.
//! 3. **Erosion**: wall shear `τ = f_D/8·ρ·|v|²`, erosion `k_f·τ²`
//!    (Eqs. 2–3), deposition `k_d·h_s/h_f` (Eq. 4), uplift, and the debris
//!    terms below.
//! 4. **Slumping**: material above the angle of repose slides. Only with
//!    debris flows off: with them on, landslides (Eq. 5) do this instead, as
//!    in the paper, and the slope material ends up in debris fans.
//!
//! **Debris flows** (Eqs. 5–8) run when any debris rate is above zero. A
//! second set of particles walks along the debris velocity `v_d`, carrying
//! debris momentum (source `−g∇z`, decay `τ_d/(h_d|v_d|)`) and debris mass
//! (source: last step's landslide and debris erosion, decay `D_d/h_d`).
//! Stresses are divided by the debris density (as in McDonald's soillib), so
//! with `θ` the angle of repose:
//! - shear `τ_d = τ_y + g·h_d·tanθ + μ·|v_d|/h_d` (Eq. 8);
//! - excess `X = g·h_d·|∇z| − τ_d`;
//! - landslide `E_l = k_l·(|∇z| − tanθ)₊` in m/yr (Eq. 5);
//! - debris erosion `E_d = k_d·X₊/|v_d|`, deposition `D_d = k_dd·(−X)₊/|v_d|`
//!   (Eqs. 6–7), both acting for [`DEBRIS_SECONDS_PER_YEAR`] each year.
//!
//! Debris flows are short events, not a steady stream, so the debris
//! thickness is the debris eroded in a step spread over that active time.
//! That time is this implementation's calibration constant: the paper's
//! Table 3 values aren't consistent in SI units.
//!
//! Edges are fixed (Dirichlet), and particles leaving the grid take their
//! water and sediment with them. This CPU version runs the same passes and
//! arithmetic as `shaders/transport.wgsl`.

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use crate::hydrology::drainage::{resample, simulation_spec};
use crate::{Monitor, Result, check, invalid};

pub const SECONDS_PER_YEAR: f64 = 3.156e7;
/// Fixed-point scales for the particle sums (water, momentum, sediment).
pub const WATER_SCALE: f32 = 256.0;
pub const MOMENTUM_SCALE: f32 = 4096.0;
pub const SEDIMENT_SCALE: f32 = 2_097_152.0;
/// Slowest speed (m/s) a particle moves at; below it, it follows the slope.
pub const VMIN: f32 = 0.01;
/// Thinnest water film (m) used in decays and ratios.
pub const HMIN: f32 = 1.0e-3;
/// A particle stops once all its attenuations fall below this.
pub const EPS: f32 = 1.0e-3;
/// Largest erosion per step (m) a cell can contribute as sediment source.
pub const MAX_SOURCE_M: f32 = 0.5;
/// Share of the excess above the angle of repose moved per step, per face.
pub const SLUMP_RATE: f32 = 0.08;
const G: f32 = 9.81;
const RHO_WATER: f32 = 1000.0;
/// Debris mixture density (kg/m³), Table 3.
pub const RHO_DEBRIS: f64 = 2500.0;
/// Debris mixture viscosity (Pa·s), Table 3.
pub const MU_DEBRIS: f64 = 0.004;
/// Seconds each year that debris flows are active (see the module notes).
pub const DEBRIS_SECONDS_PER_YEAR: f64 = 1.0;
/// Paper's fluvial suspension coefficient (m/yr per Pa²) at strength 1.
const K_F: f64 = 4.5e-8;

/// State fields, each `n` floats, in one buffer (the GPU layout).
pub const Z: usize = 0;
pub const Z_TMP: usize = 1;
pub const VX: usize = 2;
pub const VY: usize = 3;
pub const HF: usize = 4;
pub const HS: usize = 5;
pub const E: usize = 6;
pub const GX: usize = 7;
pub const GY: usize = 8;
pub const Z0: usize = 9;
pub const VDX: usize = 10;
pub const VDY: usize = 11;
pub const HD: usize = 12;
/// Debris source: last step's landslide plus debris erosion (m).
pub const ED: usize = 13;
/// Debris settled by debris particles this step (m).
pub const DD: usize = 14;
pub const FIELDS: usize = 15;

/// Settings, as on the Transport Erosion node.
#[derive(Clone, Debug)]
pub struct Settings {
    pub duration_kyr: f64,
    pub time_steps: u32,
    pub rainfall_m_yr: f64,
    /// Multiplier on the fluvial suspension coefficient.
    pub erosion: f64,
    /// Deposition coefficient k_d (m/s).
    pub deposition: f64,
    /// Darcy–Weisbach friction factor.
    pub friction: f64,
    /// Evapotranspiration rate (1/s).
    pub evaporation: f64,
    pub uplift_mm_yr: f64,
    pub repose_deg: f64,
    pub samples_per_cell: f64,
    /// Landslide rate k_l (m/yr per unit of slope above the angle of repose).
    pub landslide: f64,
    /// Debris erosion coefficient k_d.
    pub debris_erosion: f64,
    /// Debris deposition coefficient k_dd.
    pub debris_deposition: f64,
    /// Debris yield stress τ_y (kPa).
    pub yield_kpa: f64,
    /// Temporal filter β.
    pub filter: f64,
    pub seed: u64,
    pub detail_m: f64,
}

/// The f32 values every pass uses, shared with the GPU kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constants {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub particles: u32,
    pub max_walk: u32,
    pub dx: f32,
    pub dy: f32,
    pub friction: f32,
    pub evaporation: f32,
    pub deposition: f32,
    /// Erosion per step per Pa² (m).
    pub k_step: f32,
    pub dt_s: f32,
    pub rain_ms: f32,
    pub filter: f32,
    pub uplift_step: f32,
    pub tan_repose: f32,
    /// Domain area over particle count (m²): each particle's share.
    pub particle_area: f32,
    pub seed: u32,
    /// Debris flows run (any debris rate above zero).
    pub debris: bool,
    /// Landslide erosion per step per unit of excess slope (m).
    pub landslide_step: f32,
    /// k_d and k_dd times the debris-active seconds per step (s).
    pub debris_erosion_t: f32,
    pub debris_deposition_t: f32,
    /// Yield stress and viscosity over density (m²/s², m²/s).
    pub yield_stress: f32,
    pub viscosity: f32,
    /// One over the debris-active seconds per step.
    pub inv_debris_t: f32,
}

impl Constants {
    pub fn new(s: &Settings, spec: GridSpec) -> Result<Self> {
        let [dx, dy] = spec.cell_size_m();
        if spec.width < 3 || spec.height < 3 || !(0.01..=1.0e6).contains(&dx) || !(0.01..=1.0e6).contains(&dy) {
            return Err(invalid("transport erosion needs at least 3 × 3 cells between 1 cm and 1000 km"));
        }
        if !(1..=100_000).contains(&s.time_steps) {
            return Err(invalid("transport erosion needs 1 to 100,000 time steps"));
        }
        let cells = spec.width as f64 * spec.height as f64;
        let particles = (cells * s.samples_per_cell.clamp(0.001, 4.0)).round().max(1.0);
        if particles > 2.0e7 {
            return Err(invalid("too many particles; lower the samples per cell"));
        }
        let dt_yr = s.duration_kyr.max(0.0) * 1000.0 / s.time_steps as f64;
        let debris_t = (DEBRIS_SECONDS_PER_YEAR * dt_yr).max(1.0e-3);
        let (kl, kd, kdd) = (s.landslide.max(0.0), s.debris_erosion.max(0.0), s.debris_deposition.max(0.0));
        Ok(Self {
            width: spec.width,
            height: spec.height,
            steps: if s.duration_kyr > 0.0 { s.time_steps } else { 0 },
            particles: particles as u32,
            max_walk: 2 * (spec.width + spec.height),
            dx: dx as f32,
            dy: dy as f32,
            friction: s.friction.clamp(1.0e-4, 10.0) as f32,
            evaporation: s.evaporation.max(0.0) as f32,
            deposition: s.deposition.max(0.0) as f32,
            k_step: (K_F * s.erosion.max(0.0) * dt_yr) as f32,
            dt_s: (dt_yr * SECONDS_PER_YEAR).max(1.0) as f32,
            rain_ms: (s.rainfall_m_yr.max(0.0) / SECONDS_PER_YEAR) as f32,
            filter: s.filter.clamp(0.001, 1.0) as f32,
            uplift_step: (s.uplift_mm_yr * 1.0e-3 * dt_yr) as f32,
            tan_repose: s.repose_deg.clamp(1.0, 89.0).to_radians().tan() as f32,
            // Particles start uniformly between the outer cell centres.
            particle_area: (((spec.width - 1) as f64 * (spec.height - 1) as f64 * dx * dy) / particles) as f32,
            seed: (s.seed ^ (s.seed >> 32)) as u32,
            debris: kl > 0.0 || kd > 0.0,
            landslide_step: (kl * dt_yr) as f32,
            debris_erosion_t: (kd * debris_t) as f32,
            debris_deposition_t: (kdd * debris_t) as f32,
            yield_stress: (s.yield_kpa.max(0.0) * 1000.0 / RHO_DEBRIS) as f32,
            viscosity: (MU_DEBRIS / RHO_DEBRIS) as f32,
            inv_debris_t: (1.0 / debris_t) as f32,
        })
    }

    fn n(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// PCG hash (same bits in the kernel).
pub fn hash(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn unit(v: u32) -> f32 {
    (hash(v) >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Optional inputs on the simulation grid.
#[derive(Clone, Copy, Default)]
pub struct Fields<'a> {
    pub strength: Option<&'a [f32]>,
    pub hardness: Option<&'a [f32]>,
    pub uplift: Option<&'a [f32]>,
}

/// Bilinear sample of state field `f` at cell coordinates `(x, y)`, clamped.
fn sample(c: &Constants, s: &[f32], f: usize, x: f32, y: f32) -> f32 {
    let (w, h) = (c.width as usize, c.height as usize);
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let at = |i: usize, j: usize| s[f * w * h + j * w + i];
    let a = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
    let b = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
    a + (b - a) * ty
}

fn is_edge(c: &Constants, i: usize) -> bool {
    let w = c.width as usize;
    let (x, y) = (i % w, i / w);
    x == 0 || y == 0 || x + 1 == w || y + 1 == c.height as usize
}

/// A new state buffer: heights `z0` and empty transported fields.
pub fn initial_state(c: &Constants, z0: &[f32]) -> Vec<f32> {
    let n = c.n();
    let mut s = vec![0.0; n * FIELDS];
    s[Z * n..(Z + 1) * n].copy_from_slice(z0);
    s[Z0 * n..(Z0 + 1) * n].copy_from_slice(z0);
    s
}

/// Pass 0: slope `∇z` per cell (central differences, one-sided at edges).
pub fn slope(c: &Constants, s: &mut [f32]) {
    let (n, w, h) = (c.n(), c.width as usize, c.height as usize);
    let z = s[Z * n..(Z + 1) * n].to_vec();
    let grads: Vec<(f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let (yd, yu) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let gx = (z[y * w + xr] - z[y * w + xl]) / ((xr - xl) as f32 * c.dx);
            let gy = (z[yu * w + x] - z[yd * w + x]) / ((yu - yd) as f32 * c.dy);
            (gx, gy)
        })
        .collect();
    for (i, (gx, gy)) in grads.into_iter().enumerate() {
        s[GX * n + i] = gx;
        s[GY * n + i] = gy;
    }
}

/// Particle sums per cell: water, momentum x, momentum y, sediment, then
/// debris mass, debris momentum x and y, debris settled.
pub type Sums = [Vec<i64>; SUMS];
pub const SUMS: usize = 8;
pub const DEBRIS_SCALE: f32 = 2_097_152.0;
pub const DEBRIS_MOMENTUM_SCALE: f32 = 65_536.0;

/// Debris shear `τ_d` (Eq. 8) and excess stress `g·h_d·|∇z| − τ_d`, both
/// over density, for thickness `hd`, speed and slope `|∇z|`.
pub fn debris_stress(c: &Constants, hd: f32, speed: f32, slope: f32) -> (f32, f32) {
    let tau = c.yield_stress + G * hd * c.tan_repose + c.viscosity * speed / hd;
    (tau, G * hd * slope - tau)
}

/// Attenuation averaged over one cell of decay exponent `a`: `(1 − e^{−a})/a`.
pub fn cell_average(a: f32) -> f32 {
    if a < 1.0e-4 { 1.0 - 0.5 * a } else { (1.0 - (-a).exp()) / a }
}

fn quantize(v: f32, scale: f32) -> i64 {
    (v * scale).round_ties_even() as i32 as i64
}

/// Pass 1: walk every particle of step `step` and add its contributions.
pub fn particles(c: &Constants, s: &[f32], step: u32) -> Sums {
    let n = c.n();
    let w = c.width as usize;
    let mut sums: Sums = std::array::from_fn(|_| vec![0; n]);
    for p in 0..c.particles {
        let key = c.seed ^ hash(step.wrapping_mul(0x9e37_79b9) ^ p);
        let mut x = unit(key) * (c.width - 1) as f32;
        let mut y = unit(key ^ 0x6a09_e667) * (c.height - 1) as f32;
        let sx = -G * sample(c, s, GX, x, y);
        let sy = -G * sample(c, s, GY, x, y);
        let ss = sample(c, s, E, x, y).min(MAX_SOURCE_M);
        let (mut mw, mut mv, mut ms) = (1.0f32, 1.0f32, 1.0f32);
        for _ in 0..c.max_walk {
            let (cx, cy) = ((x + 0.5).floor(), (y + 0.5).floor());
            if cx < 0.0 || cy < 0.0 || cx >= c.width as f32 || cy >= c.height as f32 {
                break;
            }
            let k = cy as usize * w + cx as usize;
            let (vx, vy) = (sample(c, s, VX, x, y), sample(c, s, VY, x, y));
            let speed = (vx * vx + vy * vy).sqrt();
            let (dx, dy) = if speed > VMIN {
                (vx / speed, vy / speed)
            } else {
                let (gx, gy) = (sample(c, s, GX, x, y), sample(c, s, GY, x, y));
                let gl = (gx * gx + gy * gy).sqrt();
                if gl < 1.0e-6 {
                    break;
                }
                (-gx / gl, -gy / gl)
            };
            let speed = speed.max(VMIN);
            let hf = sample(c, s, HF, x, y).max(HMIN);
            let aw = c.dx * c.evaporation / speed;
            let av = c.dx * c.friction / (8.0 * hf);
            let as_ = c.dx * c.deposition / (hf * speed);
            let (cw, cv, cs) = (mw * cell_average(aw), mv * cell_average(av), ms * cell_average(as_));
            sums[0][k] += quantize(cw, WATER_SCALE);
            sums[1][k] += quantize(sx * cv, MOMENTUM_SCALE);
            sums[2][k] += quantize(sy * cv, MOMENTUM_SCALE);
            sums[3][k] += quantize(ss * cs, SEDIMENT_SCALE);
            mw *= (-aw).exp();
            mv *= (-av).exp();
            ms *= (-as_).exp();
            if mw < EPS && mv < EPS && ms < EPS {
                break;
            }
            x += dx;
            y += dy;
        }
    }
    if c.debris {
        debris_particles(c, s, step, &mut sums);
    }
    sums
}

/// Pass 1b: debris particles. Each one is a slab of the debris released
/// where it starts (last step's landslide and debris erosion, `E_D`), so
/// particles start only on debris sources. Unlike water it carries its own
/// velocity `u` (debris at rest has infinite yield friction in the quasi-static
/// form, so it could never start moving): per cell crossed,
/// - kinetic energy changes by the drop minus basal friction,
///   `|u|² += 2Δx (g·(−∇z·û) − τ_d/h)`, and the slab stops at zero, except
///   on slopes steeper than the angle of repose, where loose debris can't
///   rest: there it keeps sliding downhill and doesn't settle;
/// - `u` turns towards the downhill force, `Δu = −g∇z·Δx/max(|u|, 1)`;
/// - its mass decays by deposition, `Δx·D_d/(h|u|)`, with `D_d` from Eq. 7,
///   and what it loses settles in that cell; where it stops, all of the rest
///   settles (so debris mass is conserved exactly, bar the grid edges);
/// - `h` is the larger of the debris thickness there and the slab's own.
///
/// It adds its mass and its mass times `u` to the cells it crosses (for the
/// debris thickness and velocity), and what it settles.
pub fn debris_particles(c: &Constants, s: &[f32], step: u32, sums: &mut Sums) {
    let w = c.width as usize;
    let kdd = c.debris_deposition_t * c.inv_debris_t;
    for p in 0..c.particles {
        let key = c.seed ^ hash(step.wrapping_mul(0x9e37_79b9) ^ p) ^ 0xbb67_ae85;
        let mut x = unit(key) * (c.width - 1) as f32;
        let mut y = unit(key ^ 0x6a09_e667) * (c.height - 1) as f32;
        let sd = sample(c, s, ED, x, y).min(MAX_SOURCE_M);
        if sd <= 0.0 {
            continue;
        }
        let (mut ux, mut uy) = (sample(c, s, VDX, x, y), sample(c, s, VDY, x, y));
        let mut md = 1.0f32;
        // The cell a slab still carrying debris is in: if it stops without
        // settling (flat ground, longest walk), the rest settles there.
        let mut stranded: Option<usize> = None;
        for _ in 0..c.max_walk {
            let (cx, cy) = ((x + 0.5).floor(), (y + 0.5).floor());
            if cx < 0.0 || cy < 0.0 || cx >= c.width as f32 || cy >= c.height as f32 {
                stranded = None;
                break;
            }
            let k = cy as usize * w + cx as usize;
            stranded = Some(k);
            let (gx, gy) = (sample(c, s, GX, x, y), sample(c, s, GY, x, y));
            let gl = (gx * gx + gy * gy).sqrt();
            let speed = (ux * ux + uy * uy).sqrt();
            let (dx, dy) = if speed > VMIN {
                (ux / speed, uy / speed)
            } else {
                if gl < 1.0e-6 {
                    break;
                }
                (-gx / gl, -gy / gl)
            };
            let h = sample(c, s, HD, x, y).max(sd * md).max(HMIN);
            let (tau, excess) = debris_stress(c, h, speed, gl);
            let u = speed.max(VMIN);
            // Loose debris can't rest on slopes steeper than its angle of
            // repose: there it neither settles nor stops.
            let steep = gl > c.tan_repose;
            let ad = if steep { 0.0 } else { c.dx * kdd * (-excess).max(0.0) / (h * u * u) };
            // Full mass before this cell's deposition, so a slab that stops
            // leaves its debris where it stops.
            let m = sd * md;
            sums[4][k] += quantize(m, DEBRIS_SCALE);
            sums[5][k] += quantize(m * ux, DEBRIS_MOMENTUM_SCALE);
            sums[6][k] += quantize(m * uy, DEBRIS_MOMENTUM_SCALE);
            let mut energy = speed * speed + 2.0 * c.dx * (-G * (gx * dx + gy * dy) - tau / h);
            if steep {
                energy = energy.max(0.0);
            }
            let kept = md * (-ad).exp();
            if kept < EPS || (energy <= 0.0 && !steep) {
                sums[7][k] += quantize(m, DEBRIS_SCALE);
                stranded = None;
                break;
            }
            sums[7][k] += quantize(m - sd * kept, DEBRIS_SCALE);
            md = kept;
            let turn = c.dx / speed.max(1.0);
            let (nx, ny) = (dx * speed - G * gx * turn, dy * speed - G * gy * turn);
            let nl = (nx * nx + ny * ny).sqrt().max(1.0e-6);
            let new_speed = energy.sqrt();
            ux = nx / nl * new_speed;
            uy = ny / nl * new_speed;
            x += dx;
            y += dy;
        }
        if let Some(k) = stranded {
            sums[7][k] += quantize(sd * md, DEBRIS_SCALE);
        }
    }
}

/// Velocity from a momentum sum `P`: `v (|vₓ| + |v_y|) = P`, solved for
/// `|v|` along `d = P/|P|`.
fn velocity(px: f32, py: f32) -> (f32, f32) {
    let p = (px * px + py * py).sqrt();
    if p > 0.0 {
        let (dx, dy) = (px / p, py / p);
        let speed = (p / (dx.abs() + dy.abs())).sqrt();
        (dx * speed, dy * speed)
    } else {
        (0.0, 0.0)
    }
}

/// Pass 2: sums to water depth, velocity and sediment, filtered in time.
pub fn resolve(c: &Constants, s: &mut [f32], sums: &Sums) {
    let n = c.n();
    for i in 0..n {
        let base = c.particle_area / c.dx;
        let px = sums[1][i] as f32 / MOMENTUM_SCALE * base;
        let py = sums[2][i] as f32 / MOMENTUM_SCALE * base;
        let (nvx, nvy) = velocity(px, py);
        let outflow = (nvx.abs() + nvy.abs()).max(VMIN);
        let hf = sums[0][i] as f32 / WATER_SCALE * base / outflow * c.rain_ms;
        let hs = sums[3][i] as f32 / SEDIMENT_SCALE * base / outflow / c.dt_s;
        let b = c.filter;
        s[HF * n + i] += b * (hf - s[HF * n + i]);
        s[VX * n + i] += b * (nvx - s[VX * n + i]);
        s[VY * n + i] += b * (nvy - s[VY * n + i]);
        s[HS * n + i] += b * (hs - s[HS * n + i]);
        if c.debris {
            // Mass-weighted mean velocity of the debris crossing the cell.
            let m = sums[4][i] as f32 / DEBRIS_SCALE;
            let (dvx, dvy) = if m > 0.0 {
                (
                    sums[5][i] as f32 / DEBRIS_MOMENTUM_SCALE / m,
                    sums[6][i] as f32 / DEBRIS_MOMENTUM_SCALE / m,
                )
            } else {
                (0.0, 0.0)
            };
            let outflow = (dvx.abs() + dvy.abs()).max(VMIN);
            let hd = m * base / outflow * c.inv_debris_t;
            s[VDX * n + i] += b * (dvx - s[VDX * n + i]);
            s[VDY * n + i] += b * (dvy - s[VDY * n + i]);
            s[HD * n + i] += b * (hd - s[HD * n + i]);
            s[DD * n + i] = sums[7][i] as f32 / DEBRIS_SCALE * c.particle_area / (c.dx * c.dy);
        }
    }
}

/// Lowest of the 8 neighbours of interior cell `i` in `Z`.
fn lowest_neighbour(c: &Constants, s: &[f32], i: usize) -> f32 {
    let (n, w) = (c.n(), c.width as i32);
    let (x, y) = (i as i32 % w, i as i32 / w);
    OFFSETS.iter().fold(f32::MAX, |lo, (ox, oy)| lo.min(s[Z * n + ((y + oy) * w + x + ox) as usize]))
}

/// Pass 3: erosion, deposition and uplift into `Z_TMP`; erosion into `E`.
///
/// No step may dig a cell below its lowest neighbour (no new pits): explicit
/// per-cell erosion otherwise amplifies them into pockmarks. Clamped erosion
/// is scaled back in `E` and `E_D` too, so the sources carried downstream
/// match what left the cell. (Debris mounds are limited instead by debris
/// not resting above the angle of repose.)
pub fn erode(c: &Constants, f: &Fields, s: &mut [f32]) {
    let n = c.n();
    let results: Vec<(f32, f32, f32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let z = s[Z * n + i];
            if is_edge(c, i) {
                return (z, 0.0, 0.0);
            }
            let (vx, vy) = (s[VX * n + i], s[VY * n + i]);
            let tau = c.friction / 8.0 * RHO_WATER * (vx * vx + vy * vy);
            let soft = 1.0 - 0.9 * f.hardness.map_or(0.0, |h| h[i].clamp(0.0, 1.0));
            let eroded = (c.k_step * tau * tau * soft).min(MAX_SOURCE_M);
            let hf = s[HF * n + i].max(HMIN);
            let deposited = (c.deposition * s[HS * n + i] / hf * c.dt_s).min(MAX_SOURCE_M);
            let uplift = c.uplift_step * f.uplift.map_or(1.0, |u| u[i]);
            let strength = f.strength.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
            let (mut debris_out, mut debris_in) = (0.0, 0.0);
            if c.debris {
                let (gx, gy) = (s[GX * n + i], s[GY * n + i]);
                let slope = (gx * gx + gy * gy).sqrt();
                let landslide = c.landslide_step * (slope - c.tan_repose).max(0.0) * soft;
                let hd = s[HD * n + i].max(HMIN);
                let (vx, vy) = (s[VDX * n + i], s[VDY * n + i]);
                let speed = (vx * vx + vy * vy).sqrt().max(VMIN);
                let (_, excess) = debris_stress(c, hd, speed, slope);
                let scour = c.debris_erosion_t * excess.max(0.0) / speed * soft;
                debris_out = (landslide + scour).min(MAX_SOURCE_M);
                debris_in = s[DD * n + i];
            }
            let (mut eroded, mut debris_out) = (eroded, debris_out);
            let floor = lowest_neighbour(c, s, i).min(z);
            let mut next = z + strength * (uplift - eroded + deposited - debris_out + debris_in);
            let outs = eroded + debris_out;
            if next < floor && outs > 0.0 && strength > 0.0 {
                let keep = ((outs - (floor - next) / strength) / outs).clamp(0.0, 1.0);
                eroded *= keep;
                debris_out *= keep;
                next = z + strength * (uplift - eroded + deposited - debris_out + debris_in);
            }
            (next, eroded * strength, debris_out * strength)
        })
        .collect();
    for (i, (z, e, ed)) in results.into_iter().enumerate() {
        s[Z_TMP * n + i] = z;
        s[E * n + i] = e;
        s[ED * n + i] = ed;
    }
}

const OFFSETS: [(i32, i32); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];

/// Pass 4: material above the angle of repose slides, from `Z_TMP` into `Z`.
pub fn slump(c: &Constants, s: &mut [f32]) {
    let (n, w, h) = (c.n(), c.width as i32, c.height as i32);
    let zt = s[Z_TMP * n..(Z_TMP + 1) * n].to_vec();
    let diag = (c.dx * c.dx + c.dy * c.dy).sqrt();
    let next: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let zi = zt[i];
            if is_edge(c, i) {
                return zi;
            }
            let (x, y) = (i as i32 % w, i as i32 / w);
            let mut d = 0.0f32;
            for (k, (ox, oy)) in OFFSETS.iter().enumerate() {
                let (nx, ny) = (x + ox, y + oy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let zj = zt[(ny * w + nx) as usize];
                let dist = if k < 2 { c.dx } else if k < 4 { c.dy } else { diag };
                let weight = if k < 4 { 2.0 / 3.0 } else { 1.0 / 3.0 } * SLUMP_RATE;
                let out = (zi - zj - c.tan_repose * dist).max(0.0);
                let inflow = (zj - zi - c.tan_repose * dist).max(0.0);
                d += weight * (inflow - out);
            }
            zi + d
        })
        .collect();
    s[Z * n..(Z + 1) * n].copy_from_slice(&next);
}

/// Pass 4 or its stand-in: slumping without debris flows, otherwise just
/// `Z_TMP` into `Z` (landslides already moved steep material).
pub fn settle(c: &Constants, s: &mut [f32]) {
    if c.debris {
        let n = c.n();
        s.copy_within(Z_TMP * n..(Z_TMP + 1) * n, Z * n);
    } else {
        slump(c, s);
    }
}

/// Run every step on the simulation grid from heights `z0`; returns the
/// final state buffer.
pub fn simulate(c: &Constants, f: &Fields, z0: &[f32], monitor: &dyn Monitor) -> Result<Vec<f32>> {
    let mut s = initial_state(c, z0);
    for step in 0..c.steps {
        slope(c, &mut s);
        let sums = particles(c, &s, step);
        resolve(c, &mut s, &sums);
        erode(c, f, &mut s);
        settle(c, &mut s);
        if step % 4 == 0 {
            check(monitor)?;
            monitor.report((step + 1) as f32 / c.steps.max(1) as f32);
        }
    }
    Ok(s)
}

/// Which output a mask pass computes (the same numbers as the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Output {
    Height = 0,
    Flow = 1,
    Wear = 2,
    Deposition = 3,
    Sediment = 4,
}

/// Depth (m) at which Wear and Deposition reach one half.
pub const WEAR_HALF_M: f32 = 30.0;
pub const DEPOSITION_HALF_M: f32 = 10.0;

/// A thickness (m) on a log scale from 1 mm (0) to 1 m (1).
fn log_mm_to_m(v: f32) -> f32 {
    ((v.max(1.0e-3) / 1.0e-3).log10() / 3.0).clamp(0.0, 1.0)
}

/// One output on the simulation grid from the final state.
pub fn output(c: &Constants, s: &[f32], which: Output) -> Vec<f32> {
    let n = c.n();
    (0..n)
        .into_par_iter()
        .map(|i| {
            let change = s[Z * n + i] - s[Z0 * n + i];
            match which {
                Output::Height => s[Z * n + i],
                Output::Flow => log_mm_to_m(s[HF * n + i]),
                Output::Wear => {
                    let v = (-change).max(0.0);
                    v / (WEAR_HALF_M + v)
                }
                Output::Deposition => {
                    let v = change.max(0.0);
                    v / (DEPOSITION_HALF_M + v)
                }
                Output::Sediment => log_mm_to_m(s[HS * n + i] * 1.0e3),
            }
        })
        .collect()
}

/// Inputs on the evaluation grid.
pub struct Inputs<'a> {
    pub terrain: &'a Grid,
    pub strength: Option<&'a Grid>,
    pub hardness: Option<&'a Grid>,
    pub uplift: Option<&'a Grid>,
}

pub struct Outputs {
    pub height: Grid,
    pub flow: Grid,
    pub wear: Grid,
    pub deposition: Grid,
    pub sediment: Grid,
}

/// The simulation grid for `detail_m`.
pub fn sim_spec(spec: GridSpec, detail_m: f64) -> GridSpec {
    simulation_spec(spec, detail_m.max(0.01))
}

/// Erode on the CPU (slow: the reference for the GPU kernel).
pub fn solve(inputs: &Inputs, s: &Settings, monitor: &dyn Monitor) -> Result<Outputs> {
    check(monitor)?;
    let spec = inputs.terrain.spec;
    let sim = sim_spec(spec, s.detail_m);
    let same = sim == spec;
    let on_sim = |g: &Grid| if same { g.clone() } else { resample(g, sim) };
    let terrain = on_sim(inputs.terrain);
    let (strength, hardness, uplift) = (
        inputs.strength.map(on_sim),
        inputs.hardness.map(on_sim),
        inputs.uplift.map(on_sim),
    );
    let f = Fields {
        strength: strength.as_ref().map(|g| g.data.as_slice()),
        hardness: hardness.as_ref().map(|g| g.data.as_slice()),
        uplift: uplift.as_ref().map(|g| g.data.as_slice()),
    };
    let c = Constants::new(s, sim)?;
    let state = simulate(&c, &f, &terrain.data, monitor)?;
    let grid = |which| Grid { spec: sim, data: output(&c, &state, which) };
    let up = |g: Grid| if same { g } else { Grid::from_fn(spec, |x, y| g.sample_bilinear_m(x, y)) };
    let height = if same {
        grid(Output::Height)
    } else {
        let n = c.n();
        let delta = Grid {
            spec: sim,
            data: (0..n).map(|i| state[Z * n + i] - state[Z0 * n + i]).collect(),
        };
        Grid::from_fn_indexed(spec, |i, x, y| inputs.terrain.data[i] + delta.sample_bilinear_m(x, y))
    };
    Ok(Outputs {
        height,
        flow: up(grid(Output::Flow)),
        wear: up(grid(Output::Wear)),
        deposition: up(grid(Output::Deposition)),
        sediment: up(grid(Output::Sediment)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Quiet;
    impl Monitor for Quiet {}

    fn settings() -> Settings {
        Settings {
            duration_kyr: 20.0,
            time_steps: 40,
            rainfall_m_yr: 1.0,
            erosion: 1.0,
            deposition: 1.0e-3,
            friction: 0.06,
            evaporation: 5.0e-4,
            uplift_mm_yr: 0.0,
            repose_deg: 37.0,
            samples_per_cell: 0.5,
            landslide: 0.0,
            debris_erosion: 0.0,
            debris_deposition: 0.0,
            yield_kpa: 2000.0,
            filter: 0.1,
            seed: 3,
            detail_m: 1.0,
        }
    }

    fn cone(n: u32) -> Grid {
        let size = n as f64 * 20.0;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [size, size]);
        Grid::from_fn(spec, |x, y| {
            let r = ((x - size / 2.0).powi(2) + (y - size / 2.0).powi(2)).sqrt();
            ((size * 0.45 - r).max(0.0) * 0.4 + (x * 0.05).sin() * 0.5) as f32
        })
    }

    #[test]
    fn water_flows_downhill_and_gathers() {
        // A plane falling to the east: flow runs east and water deepens
        // downslope as more upstream rain joins it.
        let n = 48u32;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [n as f64 * 20.0, n as f64 * 20.0]);
        let g = Grid::from_fn(spec, |x, _| (500.0 - x * 0.2) as f32);
        let c = Constants::new(&settings(), g.spec).unwrap();
        let mut s = initial_state(&c, &g.data);
        for step in 0..30 {
            slope(&c, &mut s);
            let sums = particles(&c, &s, step);
            resolve(&c, &mut s, &sums);
        }
        let (n, w) = (c.n(), 48usize);
        let row = 24 * w;
        let (vx, vy) = (s[VX * n + row + 30], s[VY * n + row + 30]);
        assert!(vx > 0.0 && vx > 5.0 * vy.abs(), "flow should run east: ({vx}, {vy})");
        let up = s[HF * n + row + 8];
        let down = s[HF * n + row + 40];
        assert!(down > 2.0 * up, "water deepens downslope: {up} then {down}");
    }

    #[test]
    fn erodes_and_keeps_edges() {
        let g = cone(48);
        let out = solve(
            &Inputs { terrain: &g, strength: None, hardness: None, uplift: None },
            &Settings { erosion: 50.0, ..settings() },
            &Quiet,
        )
        .unwrap();
        assert!(out.height.data.iter().all(|v| v.is_finite()));
        for x in 0..48 {
            assert_eq!(out.height.data[x], g.data[x], "edges are fixed");
        }
        let changed = g.data.iter().zip(&out.height.data).filter(|(a, b)| a != b).count();
        assert!(changed > 100, "only {changed} cells changed");
    }

    #[test]
    fn deterministic() {
        let g = cone(32);
        let run = || {
            solve(
                &Inputs { terrain: &g, strength: None, hardness: None, uplift: None },
                &settings(),
                &Quiet,
            )
            .unwrap()
            .height
            .data
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn landslides_cut_steep_slopes_and_debris_settles_below() {
        // A 60° cliff on a plain: landslides cut back the cliff, the debris
        // they release comes to rest at its foot, and no debris is lost
        // (the plain is wide enough that none runs off the grid).
        let n = 96u32;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [n as f64 * 10.0, n as f64 * 10.0]);
        let g = Grid::from_fn(spec, |x, _| ((240.0 - x).clamp(-60.0, 60.0) * 1.7 + 200.0) as f32);
        let debris = Settings {
            landslide: 0.01,
            debris_erosion: 0.01,
            debris_deposition: 0.05,
            yield_kpa: 5.0,
            erosion: 0.0,
            ..settings()
        };
        let c = Constants::new(&debris, g.spec).unwrap();
        let st = simulate(&c, &Fields::default(), &g.data, &Quiet).unwrap();
        let (nn, w) = (c.n(), n as usize);
        let z = &st[Z * nn..(Z + 1) * nn];
        assert!(z.iter().all(|v| v.is_finite()));
        let row = 48 * w;
        assert!(z[row + 19] < g.data[row + 19] - 5.0, "cliff cut back");
        assert!(z[row + 30] > g.data[row + 30] + 5.0, "debris settles at the foot");
        // Rows away from the fixed edges (the cliff is the same along y, so
        // these rows trade as much debris sideways as they receive). Debris
        // released in the last step hasn't moved yet and counts as settled.
        let (mut lost, mut gained) = (0.0f64, 0.0f64);
        for i in 4 * w..(n as usize - 4) * w {
            let d = (z[i] - g.data[i]) as f64;
            if d < 0.0 { lost -= d } else { gained += d }
            gained += st[ED * nn + i] as f64;
        }
        assert!((gained - lost).abs() < 0.03 * lost, "debris conserved: {lost} eroded, {gained} settled");
    }

    #[test]
    fn zero_debris_rates_leave_debris_off() {
        let c = Constants::new(&settings(), cone(16).spec).unwrap();
        assert!(!c.debris);
    }
}
