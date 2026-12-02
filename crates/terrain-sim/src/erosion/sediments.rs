//! Sediments: pour a layer of loose material over the terrain and let it
//! settle at its resting angle, in several rounds. Unlike erosion this adds
//! material, and only the loose layer moves: the bed under it never erodes.
//! Loose material runs off slopes steeper than its resting angle and banks up
//! in aprons at their feet and in hollows.
//!
//! Each settling iteration moves `RATE` of the excess above the resting slope
//! across each of the eight faces (weighted 2/3 on edges, 1/3 on diagonals, as
//! in Thermal Erosion), never more than a cell's loose material. Fine grain
//! also creeps slowly down slopes a little below the angle, rounding the
//! aprons; Bulky grain's
//! resting angle varies in clumps, so it heaps; Grainy varies it per sample.
//!
//! This is the CPU reference; `shaders/sediments.comp` must match it.

use rayon::prelude::*;
use terrain_field::seed::{derive, mix64};
use terrain_field::{Grid, GridSpec};

use super::thermal::{DIAGONAL_WEIGHT, EDGE_WEIGHT};
use super::{Inputs, neighbours};
use crate::{Monitor, Result, check, invalid};

/// Share of the excess above the resting slope moved across a face per
/// iteration. A peak above eight equal neighbours sheds 4 · RATE of it.
pub const RATE: f32 = 0.12;
/// Fine grain also creeps, more slowly (FINE_CREEP of the excess per
/// iteration), down slopes steeper than FINE_CREEP_SLOPE of its resting
/// slope. Bounded, so it settles to the same shape at any resolution.
pub const FINE_CREEP: f32 = 0.05;
pub const FINE_CREEP_SLOPE: f32 = 0.6;
/// Bulky grain: steeper on average, varying by ±BULKY_VARIATION in clumps
/// about BULKY_CLUMP_M across.
const BULKY_STEEPER: f32 = 1.15;
const BULKY_VARIATION: f32 = 0.35;
const BULKY_CLUMP_M: f64 = 60.0;
/// Grainy deposits: the resting slope varies by ±GRAINY_VARIATION per sample.
const GRAINY_VARIATION: f32 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grain {
    Fine,
    Bulky,
    Classic,
}

pub struct Settings {
    /// Total thickness poured, metres.
    pub amount_m: f32,
    /// Pour-and-settle rounds.
    pub passes: u32,
    pub angle_deg: f32,
    pub grain: Grain,
    pub grainy: bool,
    pub seed: u64,
}

/// What the CPU version and the GPU kernel share.
pub struct Plan {
    /// Tangent of the resting angle at each sample.
    pub repose: Vec<f32>,
    pub creep: f32,
    /// Thickness poured per pass, metres.
    pub per_pass_m: f32,
    pub passes: u32,
    pub iterations_per_pass: u32,
}

impl Plan {
    pub fn new(spec: GridSpec, s: &Settings) -> Result<Self> {
        if !(0.0..=10_000.0).contains(&s.amount_m) || !(0.0..90.0).contains(&s.angle_deg) {
            return Err(invalid("sediments need an amount of 0 to 10,000 m and an angle below 90°"));
        }
        let passes = s.passes.clamp(1, 64);
        // Loose material moves about a cell per iteration where it runs, so
        // let it cross the grid about twice in all.
        let total = 2 * spec.width.max(spec.height).max(32);
        let iterations_per_pass = total.div_ceil(passes);
        let tan = libm::tanf(s.angle_deg.to_radians());
        let clump = derive(s.seed, 1);
        let grain = derive(s.seed, 2);
        let repose = Grid::from_fn(spec, |x, y| {
            let mut t = tan;
            if s.grain == Grain::Bulky {
                let n = value_noise(clump, x / BULKY_CLUMP_M, y / BULKY_CLUMP_M);
                t *= BULKY_STEEPER * (1.0 + BULKY_VARIATION * (2.0 * n - 1.0));
            }
            if s.grainy {
                let n = unit(mix64(grain ^ cell_key(x, y)));
                t *= 1.0 + GRAINY_VARIATION * (2.0 * n - 1.0);
            }
            t
        })
        .data;
        Ok(Self {
            repose,
            creep: if s.grain == Grain::Fine { FINE_CREEP } else { 0.0 },
            per_pass_m: s.amount_m / passes as f32,
            passes,
            iterations_per_pass,
        })
    }
}

/// A sample's position to the centimetre, hashed: the same place gets the
/// same grain at any resolution or tile.
pub(crate) fn cell_key(x: f64, y: f64) -> u64 {
    let (x, y) = ((x * 100.0).round() as i64 as u64, (y * 100.0).round() as i64 as u64);
    mix64(x ^ mix64(y))
}

pub(crate) fn unit(h: u64) -> f32 {
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// Smooth value noise in 0..1 with lattice spacing 1.
pub(crate) fn value_noise(seed: u64, x: f64, y: f64) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = ((x - fx) as f32, (y - fy) as f32);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let at = |i: f64, j: f64| unit(mix64(seed ^ mix64((i as i64 as u64) ^ mix64(j as i64 as u64))));
    let (a, b) = (at(fx, fy), at(fx + 1.0, fy));
    let (c, d) = (at(fx, fy + 1.0), at(fx + 1.0, fy + 1.0));
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

/// Grids finer than this settle on a coarser grid first (see [`Pyramid`]).
pub const COARSE_MAX: u32 = 1025;

/// Coarse-to-fine settling for fine grids. Settling takes iterations in
/// proportion to the grid's width, so its cost grows with the cube of the
/// resolution. Above [`COARSE_MAX`] samples the material is poured and
/// settled on a coarser grid over the same world, then the loose layer is
/// scaled up (Catmull-Rom) and settled briefly at full resolution, where it only
/// moves locally, off the detail the coarse grid could not see.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pyramid {
    pub coarse: GridSpec,
    /// Fine samples per coarse one (about).
    pub factor: u32,
    /// Half-width, in fine samples, of the box averaged into a coarse sample.
    pub half: u32,
    /// Settling iterations at full resolution.
    pub refine_iterations: u32,
}

impl Pyramid {
    pub fn new(spec: GridSpec) -> Option<Self> {
        Self::with_max(spec, COARSE_MAX)
    }

    /// Settle on a grid of at most `max` samples a side.
    pub fn with_max(spec: GridSpec, max: u32) -> Option<Self> {
        let size = spec.width.max(spec.height);
        if size <= max {
            return None;
        }
        let factor = (size - 1).div_ceil(max - 1).next_power_of_two();
        let shrink = |n: u32| (n - 1).div_ceil(factor) + 1;
        let coarse = GridSpec {
            width: shrink(spec.width),
            height: shrink(spec.height),
            ..spec
        };
        Some(Self {
            coarse,
            factor,
            half: factor / 2,
            refine_iterations: (32 * factor).max(64),
        })
    }
}

/// The fine sample nearest coarse sample `c`: round(c · (fine − 1) / (coarse − 1)),
/// in integers so the shader gets the same.
fn nearest_fine(c: u32, fine: u32, coarse: u32) -> u32 {
    let span = (coarse - 1).max(1);
    (2 * c * (fine - 1) + span) / (2 * span)
}

/// Where fine sample `f` falls between coarse samples: (index below, weight
/// of the one above), in integers so the shader gets the same.
fn between(f: u32, fine: u32, coarse: u32) -> (u32, f32) {
    let (num, den) = (f * (coarse - 1), (fine - 1).max(1));
    (num / den, (num % den) as f32 / den as f32)
}

/// Average `fine` over a box of `half` samples each way around every coarse
/// sample (the shader's pass 5 does the same).
pub fn downsample(fine: &[f32], fs: GridSpec, cs: GridSpec, half: u32) -> Vec<f32> {
    let (fw, fh) = (fs.width as i64, fs.height as i64);
    let h = half as i64;
    let mut out = vec![0.0f32; cs.len()];
    out.par_chunks_mut(cs.width as usize).enumerate().for_each(|(cy, row)| {
        let y0 = nearest_fine(cy as u32, fs.height, cs.height) as i64;
        for (cx, v) in row.iter_mut().enumerate() {
            let x0 = nearest_fine(cx as u32, fs.width, cs.width) as i64;
            let (mut sum, mut n) = (0.0f32, 0.0f32);
            for y in (y0 - h).max(0)..=(y0 + h).min(fh - 1) {
                for x in (x0 - h).max(0)..=(x0 + h).min(fw - 1) {
                    sum += fine[(y * fw + x) as usize];
                    n += 1.0;
                }
            }
            *v = sum / n;
        }
    });
    out
}

/// Catmull-Rom weights for the four samples around a point `t` (0..1)
/// past the second.
fn catmull_rom(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        0.5 * (-t3 + 2.0 * t2 - t),
        0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
        0.5 * (-3.0 * t3 + 4.0 * t2 + t),
        0.5 * (t3 - t2),
    ]
}

/// Catmull-Rom (bicubic) interpolation of `coarse` at every fine sample,
/// never below zero (the shader's pass 6 does the same). Bilinear would
/// leave a crease every few samples, which shading shows as ripples.
pub fn upsample(coarse: &[f32], cs: GridSpec, fs: GridSpec) -> Vec<f32> {
    let (cw, ch) = (cs.width as i64, cs.height as i64);
    let mut out = vec![0.0f32; fs.len()];
    out.par_chunks_mut(fs.width as usize).enumerate().for_each(|(fy, row)| {
        let (y0, ty) = between(fy as u32, fs.height, cs.height);
        let wy = catmull_rom(ty);
        for (fx, out) in row.iter_mut().enumerate() {
            let (x0, tx) = between(fx as u32, fs.width, cs.width);
            let wx = catmull_rom(tx);
            let mut v = 0.0f32;
            for (j, wy) in wy.iter().enumerate() {
                let y = (y0 as i64 + j as i64 - 1).clamp(0, ch - 1);
                let mut r = 0.0f32;
                for (i, wx) in wx.iter().enumerate() {
                    let x = (x0 as i64 + i as i64 - 1).clamp(0, cw - 1);
                    r += wx * coarse[(y * cw + x) as usize];
                }
                v += wy * r;
            }
            *out = v.max(0.0);
        }
    });
    out
}

/// Reports a sub-range of the progress.
pub(crate) struct Part<'a> {
    pub(crate) inner: &'a dyn Monitor,
    pub(crate) from: f32,
    pub(crate) to: f32,
}

impl Monitor for Part<'_> {
    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
    fn report(&self, fraction: f32) {
        self.inner.report(self.from + (self.to - self.from) * fraction);
    }
}

/// The terrain with its sediment, and where the sediment lies.
pub struct Output {
    pub height: Grid,
    /// Loose material's thickness, metres.
    pub thickness: Grid,
}

/// Pour `s.amount_m` of loose material over `inputs.terrain` (weighted by
/// `inputs.strength`, the "where it falls" mask) and let it settle.
pub fn solve(inputs: &Inputs, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    check(monitor)?;
    let spec = inputs.terrain.spec;
    let plan = Plan::new(spec, s)?;
    monitor.report(0.0);
    let loose = match Pyramid::new(spec) {
        None => {
            let mut loose = vec![0.0f32; inputs.len];
            pour_and_settle(inputs, &plan, &mut loose, monitor)?;
            loose
        }
        Some(p) => {
            let bed = Grid { spec: p.coarse, data: downsample(&inputs.terrain.data, spec, p.coarse, p.half) };
            let pour = inputs
                .strength
                .map(|g| Grid { spec: p.coarse, data: downsample(&g.data, spec, p.coarse, p.half) });
            let coarse = Inputs::new(p.coarse, &bed, pour.as_ref(), None)?;
            let mut loose = vec![0.0f32; coarse.len];
            let part = Part { inner: monitor, from: 0.0, to: 0.8 };
            pour_and_settle(&coarse, &Plan::new(p.coarse, s)?, &mut loose, &part)?;
            let mut loose = upsample(&loose, p.coarse, spec);
            let part = Part { inner: monitor, from: 0.8, to: 0.99 };
            settle(inputs, &plan, &mut loose, p.refine_iterations, &part)?;
            loose
        }
    };
    check(monitor)?;
    let height = inputs.terrain.data.par_iter().zip(&loose).map(|(b, l)| b + l).collect();
    monitor.report(1.0);
    Ok(Output {
        height: Grid { spec, data: height },
        thickness: Grid { spec, data: loose },
    })
}

/// Every pass of the plan: pour, then settle.
fn pour_and_settle(d: &Inputs, plan: &Plan, loose: &mut Vec<f32>, monitor: &dyn Monitor) -> Result<()> {
    for pass in 0..plan.passes {
        loose.par_iter_mut().enumerate().for_each(|(i, v)| *v += plan.per_pass_m * d.strength(i));
        let n = plan.passes as f32;
        let part = Part { inner: monitor, from: pass as f32 / n, to: (pass + 1) as f32 / n };
        settle(d, plan, loose, plan.iterations_per_pass, &part)?;
    }
    Ok(())
}

/// Let `loose` settle for `iterations`.
fn settle(d: &Inputs, plan: &Plan, loose: &mut Vec<f32>, iterations: u32, monitor: &dyn Monitor) -> Result<()> {
    let bed = &d.terrain.data;
    let mut next = vec![0.0f32; d.len];
    let mut scale = vec![0.0f32; d.len];
    let flux = |loose: &[f32], i: usize, j: usize, k: usize| -> f32 {
        let dh = bed[i] + loose[i] - bed[j] - loose[j];
        let w = if k < 4 { EDGE_WEIGHT } else { DIAGONAL_WEIGHT };
        let rest = plan.repose[i] * d.distance[k];
        (RATE * (dh - rest).max(0.0) + plan.creep * (dh - FINE_CREEP_SLOPE * rest).max(0.0)) * w
    };
    let outflow = |loose: &[f32], i: usize| -> f32 {
        neighbours(i, d.width, d.len)
            .into_iter()
            .enumerate()
            .filter(|&(_, j)| j != i)
            .map(|(k, j)| flux(loose, i, j, k))
            .sum()
    };
    for done in 1..=iterations {
        check(monitor)?;
        // Never move more than a cell holds: scale its outflows down.
        scale.par_iter_mut().enumerate().for_each(|(i, out)| {
            let o = outflow(loose, i);
            *out = if o > loose[i] { loose[i] / o } else { 1.0 };
        });
        next.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut v = loose[i] - outflow(loose, i) * scale[i];
            for (k, j) in neighbours(i, d.width, d.len).into_iter().enumerate() {
                if j != i {
                    v += flux(loose, j, i, super::OPPOSITE[k]) * scale[j];
                }
            }
            *out = v.max(0.0);
        });
        std::mem::swap(loose, &mut next);
        if done.is_multiple_of((iterations / 100).max(1)) {
            monitor.report(done as f32 / iterations as f32);
        }
    }
    Ok(())
}
