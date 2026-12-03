//! Stream erosion (OpenTerrain): implicit stream-power erosion on a drainage
//! tree, run coarse to fine.
//!
//! Each level of a grid pyramid (coarsest first) runs a few steps of:
//! 1. **Routing.** A Priority-Flood (Barnes et al. 2014, with a bucket queue)
//!    from the grid's edges fills every closed hollow to its spill height and
//!    visits cells in an order where every cell comes after the cell it drains
//!    to. Each cell then picks one downhill neighbour visited before it, at
//!    random with odds `slope^p` (the "random eight-direction" idea of
//!    Fairfield & Leymarie 1991), so channels branch irregularly instead of
//!    following the grid.
//! 2. **Drainage area** in one sweep over that order, donors before their
//!    receiver; likewise the area of over-steep ground upstream of each cell.
//! 3. **Erosion,** receivers first, solved implicitly as in Braun & Willett
//!    (2013): `z ← (z + F·z_r)/(1 + F)` with `F = K·dt·min(A, A_max)^m / d`,
//!    which is stable at any step size, so a level needs only a few steps.
//!    Above the talus slope the cell also relaxes towards it, faster with
//!    more steep ground upstream (debris), and it never stands steeper than
//!    the cliff slope above its receiver.
//! 4. **Deposition:** the eroded material is carried downstream and settles
//!    where the ground is flatter than an equilibrium slope that falls as
//!    drainage area grows, and in filled hollows (lakes).
//! 5. **Sediment settling:** loose sediment steeper than its repose angle
//!    slumps to its neighbours.
//!
//! Between levels the coarser result is upsampled through a smoothing cubic
//! B-spline, slightly warped to hide the grid. The finer input's own detail
//! is added back, damped where the coarser level cut deeper than the detail
//! is tall, so valleys come out clean and ridges keep their texture. Each
//! level takes a geometrically smaller share of the strength.
//!
//! Lengths and areas are measured against a reference length of eight
//! Erosion scales, so a terrain twice the size eroded at twice the scale
//! comes out the same shape twice as large; heights stay in metres and
//! slopes are real angles.

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use super::multiscale::{hash, value_noise};
use crate::hydrology::drainage::{resample, simulation_spec};
use crate::{Monitor, Result, check, invalid};

/// Coarsest cell size as a share of the Erosion scale; the reference length
/// is `REF_CELLS` coarsest cells.
pub const COARSE_SHARE: f64 = 1.0 / 8.0;
pub const REF_CELLS: f64 = 64.0;
/// Bucket count of the flood's priority queue.
const BUCKETS: usize = 1 << 18;
/// Largest slope correction (gradient over the slope to the receiver).
const MAX_CORRECTION: f32 = 2.0;
/// Depth (m) at which Wear, Deposition and Sediment reach one half.
pub const WEAR_HALF_M: f32 = 20.0;
pub const DEPOSITION_HALF_M: f32 = 5.0;

/// Settings, as on the Stream Erosion node.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Erosion strength (rate × duration), dimensionless.
    pub strength: f64,
    /// Largest drainage area that still cuts deeper, as a share of the
    /// reference area: lower keeps big rivers from cutting deeper than small
    /// ones.
    pub downcutting: f64,
    /// Stream-power area exponent `m`.
    pub area_exp: f64,
    /// Steps per level.
    pub steps: u32,
    /// Share of the strength each level passes on to the finer ones (the
    /// coarsest level takes `1 − ratio`, the next `(1 − ratio)·ratio`, …).
    pub share_ratio: f64,
    pub talus_deg: f64,
    /// Hillslope relaxation above the talus slope.
    pub thermal: f64,
    /// Extra relaxation per unit of steep upstream area.
    pub debris: f64,
    /// Hard slope limit along flow lines (0 = none).
    pub cliff_deg: f64,
    /// Share of the room below the equilibrium slope filled per step (0 = no
    /// deposition).
    pub deposition: f64,
    pub deposition_deg: f64,
    /// How fast the equilibrium slope falls with drainage area.
    pub deposition_exp: f64,
    /// Share of a filled hollow's volume that sediment may fill.
    pub lake_fill: f64,
    /// Erodibility of loose sediment relative to rock.
    pub sediment_erodibility: f64,
    pub sediment_deg: f64,
    /// Randomness of routing: the slope exponent `p` (high = steepest).
    pub routing: f64,
    /// Warp of the upsampled change, in coarse cells.
    pub warp: f64,
    /// Smoothing of the finest level's change (0..1).
    pub smoothing: f64,
    pub erosion_scale_m: f64,
    pub detail_m: f64,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            strength: 0.25,
            downcutting: 0.3,
            area_exp: 0.45,
            steps: 3,
            share_ratio: 0.6,
            talus_deg: 17.4,
            thermal: 0.05,
            debris: 200.0,
            cliff_deg: 47.0,
            deposition: 1.0,
            deposition_deg: 16.0,
            deposition_exp: 0.1,
            lake_fill: 1.0,
            sediment_erodibility: 2.0,
            sediment_deg: 12.0,
            routing: 2.0,
            warp: 0.2,
            smoothing: 0.1,
            erosion_scale_m: 1280.0,
            detail_m: 4.0,
            seed: 0,
        }
    }
}

/// One level of the pyramid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub spec: GridSpec,
    /// Its share of the strength.
    pub share: f64,
}

fn cell_m(spec: GridSpec) -> f64 {
    let [dx, dy] = spec.cell_size_m();
    dx.max(dy)
}

fn coarse_m(s: &Settings) -> f64 {
    s.erosion_scale_m.max(1.0) * COARSE_SHARE
}

fn reference_m(s: &Settings) -> f64 {
    coarse_m(s) * REF_CELLS
}

/// Grids from `finest` up, halving until the next would be coarser than
/// `coarse` metres or smaller than 9 samples; coarsest first.
fn pyramid(finest: GridSpec, coarse: f64) -> Vec<GridSpec> {
    let mut specs = vec![finest];
    loop {
        let last = *specs.last().unwrap();
        let (w, h) = ((last.width - 1).div_ceil(2) + 1, (last.height - 1).div_ceil(2) + 1);
        if cell_m(last) * 2.0 > coarse * 1.001 || w < 9 || h < 9 {
            break;
        }
        specs.push(GridSpec::new(w, h, last.origin_m, last.extent_m));
    }
    specs.reverse();
    specs
}

fn detail_spec(spec: GridSpec, detail_m: f64) -> GridSpec {
    let samples =
        |extent: f64| ((extent / detail_m.max(0.01)).round() as u32 + 1).clamp(2, terrain_field::grid::MAX_RESOLUTION);
    GridSpec::new(samples(spec.extent_m[0]), samples(spec.extent_m[1]), spec.origin_m, spec.extent_m)
}

/// The simulation grid for output grid `spec`: the Detail size grid, or for
/// a much coarser output (a preview) the level of the full pyramid nearest
/// its cell size, so a preview runs the full resolution's coarse levels.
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

/// The levels for simulation grid `sim`, coarsest first, with their shares
/// of the strength: `(1 − ratio)·ratio^l`, so finer levels add ever less and
/// a finer Detail size changes the overall result little. A preview's
/// coarser grid sums to the same total as the Detail size grid.
pub fn levels(s: &Settings, sim: GridSpec) -> Result<Vec<Level>> {
    if sim.width < 3 || sim.height < 3 {
        return Err(invalid("stream erosion needs at least 3 × 3 cells"));
    }
    let specs = pyramid(sim, coarse_m(s));
    let ratio = s.share_ratio.clamp(0.0, 0.99);
    // Levels down to the Detail size; a preview stops short of them, and
    // its last level takes the finer levels' shares too.
    let full = pyramid(detail_spec(sim, s.detail_m.max(0.01)), coarse_m(s)).len().max(specs.len()) as i32;
    let n = specs.len();
    Ok(specs
        .into_iter()
        .enumerate()
        .map(|(l, spec)| {
            let share = if l + 1 == n {
                ratio.powi(l as i32) - ratio.powi(full)
            } else {
                (1.0 - ratio) * ratio.powi(l as i32)
            };
            Level { spec, share }
        })
        .collect())
}

/// A level's grid and the constants its steps use.
struct Lattice {
    w: usize,
    h: usize,
    /// Distance (m) to each neighbour, and the same over the reference length.
    dist: [f32; 8],
    dist_ref: [f32; 8],
    offset: [(i32, i32); 8],
    dx: f32,
    dy: f32,
    /// A cell's area over the reference area.
    cell_area: f32,
}

impl Lattice {
    fn new(spec: GridSpec, reference: f64) -> Self {
        let [dx, dy] = spec.cell_size_m().map(|v| v as f32);
        let offset = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
        let dist = offset.map(|(ox, oy)| ((ox as f32 * dx).powi(2) + (oy as f32 * dy).powi(2)).sqrt());
        Self {
            w: spec.width as usize,
            h: spec.height as usize,
            dist,
            dist_ref: dist.map(|d| d / reference as f32),
            offset,
            dx,
            dy,
            cell_area: (dx as f64 * dy as f64 / (reference * reference)) as f32,
        }
    }

    fn n(&self) -> usize {
        self.w * self.h
    }

    #[inline]
    fn neighbour(&self, i: usize, k: usize) -> Option<usize> {
        let (x, y) = ((i % self.w) as i32 + self.offset[k].0, (i / self.w) as i32 + self.offset[k].1);
        (x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h).then(|| y as usize * self.w + x as usize)
    }

    fn edge(&self, i: usize) -> bool {
        let (x, y) = (i % self.w, i / self.w);
        x == 0 || y == 0 || x + 1 == self.w || y + 1 == self.h
    }
}

/// The drainage tree of one step.
struct Tree {
    /// Routing surface: heights with closed hollows filled.
    filled: Vec<f32>,
    /// Cells in flood order: every cell after the cell it drains to.
    order: Vec<u32>,
    rank: Vec<u32>,
    /// The cell each cell drains to (itself on the edges), and its index
    /// among the neighbours (8 = none).
    receiver: Vec<u32>,
    dir: Vec<u8>,
    /// Drainage area and steep upstream area, over the reference area.
    area: Vec<f32>,
    steep: Vec<f32>,
    /// Cells under a filled hollow's surface (lakes), as flooded.
    lake: Vec<bool>,
    // Scratch for deposition.
    flux: Vec<f32>,
    donor_low: Vec<f32>,
    // Scratch for the flood.
    closed: Vec<bool>,
    parent: Vec<u32>,
    head: Vec<u32>,
    next: Vec<u32>,
}

const NONE: u32 = u32::MAX;

impl Tree {
    fn new(n: usize) -> Self {
        Self {
            filled: vec![0.0; n],
            order: Vec::with_capacity(n),
            rank: vec![0; n],
            receiver: vec![0; n],
            dir: vec![8; n],
            area: vec![0.0; n],
            steep: vec![0.0; n],
            lake: vec![false; n],
            flux: vec![0.0; n],
            donor_low: vec![0.0; n],
            closed: vec![false; n],
            parent: vec![NONE; n],
            head: vec![NONE; BUCKETS],
            next: vec![NONE; n],
        }
    }

    /// Priority-Flood from the edges with a bucket queue (cells in one bucket
    /// come out last in, first out, which keeps hollows' cells together).
    fn flood(&mut self, g: &Lattice, z: &[f32]) {
        let n = g.n();
        let (lo, hi) = z.par_iter().fold(|| (f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v))).reduce(
            || (f32::MAX, f32::MIN),
            |(a, b), (c, d)| (a.min(c), b.max(d)),
        );
        let scale = if hi > lo { (BUCKETS - 1) as f32 / (hi - lo) } else { 0.0 };
        let bucket = |v: f32| (((v - lo) * scale) as usize).min(BUCKETS - 1);
        self.head.fill(NONE);
        self.parent.fill(NONE);
        self.order.clear();
        let mut closed = std::mem::take(&mut self.closed);
        closed.fill(false);
        let mut current = BUCKETS;
        for i in 0..n {
            if g.edge(i) {
                closed[i] = true;
                self.filled[i] = z[i];
                self.lake[i] = false;
                let b = bucket(z[i]);
                self.next[i] = self.head[b];
                self.head[b] = i as u32;
                current = current.min(b);
            }
        }
        while current < BUCKETS {
            let c = self.head[current];
            if c == NONE {
                current += 1;
                continue;
            }
            let c = c as usize;
            self.head[current] = self.next[c];
            self.rank[c] = self.order.len() as u32;
            self.order.push(c as u32);
            let zc = self.filled[c];
            for k in 0..8 {
                let Some(j) = g.neighbour(c, k) else { continue };
                if closed[j] {
                    continue;
                }
                closed[j] = true;
                let zf = z[j].max(zc);
                self.filled[j] = zf;
                self.lake[j] = zf > z[j];
                self.parent[j] = c as u32;
                let b = bucket(zf).max(current);
                self.next[j] = self.head[b];
                self.head[b] = j as u32;
            }
        }
        self.closed = closed;
    }

    /// Each cell drains to a neighbour flooded before it and no higher on the
    /// routing surface, picked at random with odds `drop^p`. Weighing the
    /// drop rather than the slope favours diagonals a little, which breaks
    /// up the grid's straight lines.
    fn route(&mut self, g: &Lattice, p: f32, seed: u32) {
        let (filled, rank, parent) = (&self.filled, &self.rank, &self.parent);
        self.receiver
            .par_iter_mut()
            .zip(self.dir.par_iter_mut())
            .enumerate()
            .for_each(|(i, (rcv, dir))| {
                *rcv = i as u32;
                *dir = 8;
                if parent[i] == NONE {
                    return;
                }
                let mut w = [0.0f32; 8];
                let mut total = 0.0;
                for k in 0..8 {
                    let Some(j) = g.neighbour(i, k) else { continue };
                    if rank[j] < rank[i] && filled[j] <= filled[i] {
                        let drop = (filled[i] - filled[j]).max(1.0e-6);
                        w[k] = drop.powf(p);
                        total += w[k];
                    }
                }
                let pick = (hash(i as u32 ^ hash(seed)) >> 8) as f32 * (1.0 / 16_777_216.0) * total;
                let mut acc = 0.0;
                for k in 0..8 {
                    if w[k] > 0.0 {
                        acc += w[k];
                        *dir = k as u8;
                        if acc >= pick {
                            break;
                        }
                    }
                }
                *rcv = g.neighbour(i, *dir as usize).map_or(parent[i], |j| j as u32);
            });
    }

    /// Drainage area and steep upstream area, donors before receivers.
    fn accumulate(&mut self, g: &Lattice, z: &[f32], rain: Option<&[f32]>, tan_talus: f32) {
        let (area, steep) = (&mut self.area, &mut self.steep);
        for i in 0..g.n() {
            area[i] = g.cell_area * rain.map_or(1.0, |r| r[i].max(0.0));
            let d = self.dir[i] as usize;
            steep[i] = if d < 8 {
                let s = (z[i] - z[self.receiver[i] as usize]) / g.dist[d];
                (s / tan_talus - 1.0).max(0.0) * g.cell_area
            } else {
                0.0
            };
        }
        for &i in self.order.iter().rev() {
            let (i, r) = (i as usize, self.receiver[i as usize] as usize);
            if r != i {
                area[r] += area[i];
                steep[r] += steep[i];
            }
        }
    }

    /// Under a lake when flooded (erosion since doesn't make a cell a lake).
    fn submerged(&self, i: usize) -> bool {
        self.lake[i]
    }
}

/// Constants of one level's steps.
struct Rates {
    k: f32,
    thermal: f32,
    debris: f32,
    m: f32,
    a_max: f32,
    tan_talus: f32,
    tan_cliff: f32,
    tan_deposition: f32,
    deposition_exp: f32,
    deposition: f32,
    lake_fill: f32,
    soft: f32,
    tan_sediment: f32,
}

impl Rates {
    fn new(s: &Settings, dt: f64) -> Self {
        let tan = |deg: f64| deg.clamp(0.1, 89.0).to_radians().tan() as f32;
        Self {
            k: (s.strength.max(0.0) * dt) as f32,
            thermal: (s.thermal.max(0.0) * dt) as f32,
            debris: (s.debris.max(0.0) * dt) as f32,
            m: s.area_exp.clamp(0.05, 1.0) as f32,
            a_max: s.downcutting.max(1.0e-6) as f32,
            tan_talus: tan(s.talus_deg),
            tan_cliff: if s.cliff_deg > 0.0 { tan(s.cliff_deg) } else { f32::INFINITY },
            tan_deposition: tan(s.deposition_deg),
            deposition_exp: s.deposition_exp.max(0.0) as f32,
            deposition: s.deposition.clamp(0.0, 2.0) as f32,
            lake_fill: s.lake_fill.clamp(0.0, 1.0) as f32,
            soft: s.sediment_erodibility.max(0.0) as f32,
            tan_sediment: tan(s.sediment_deg),
        }
    }
}

/// Drainage area (over the reference area) where the equilibrium slope of
/// deposition starts to fall.
const DEPOSITION_AREA: f32 = 1.0e-4;

/// One step on a level: route, erode, deposit, settle.
#[allow(clippy::too_many_arguments)]
fn step(
    g: &Lattice,
    r: &Rates,
    tree: &mut Tree,
    z: &mut [f32],
    sed: &mut [f32],
    strength: Option<&[f32]>,
    routing: f32,
    seed: u32,
    ero: &mut [f32],
) {
    tree.flood(g, z);
    tree.route(g, routing, seed);
    tree.accumulate(g, z, None, r.tan_talus);

    // Erosion, receivers first: each cell is solved against its receiver's
    // new height.
    for &i in &tree.order {
        let i = i as usize;
        ero[i] = 0.0;
        let rc = tree.receiver[i] as usize;
        if rc == i {
            continue;
        }
        let (zi, zr) = (z[i], z[rc]);
        if zi <= zr {
            continue;
        }
        let k = tree.dir[i] as usize;
        let d = g.dist[k];
        if tree.submerged(i) {
            // Under a lake: no cutting, but nothing stands steeper than a
            // cliff above its receiver.
            let zn = zi.min(zr + r.tan_cliff * d);
            ero[i] = zi - zn;
            z[i] = zn;
            continue;
        }
        let d_ref = g.dist_ref[k];
        let ke = strength.map_or(1.0, |m| m[i].clamp(0.0, 1.0)) * if sed[i] > 0.0 { r.soft } else { 1.0 };
        // The slope to one of eight neighbours underestimates the gradient
        // across the grid's directions; correct towards it.
        let (x, y) = (i % g.w, i / g.w);
        let at = |xx: usize, yy: usize| z[yy * g.w + xx];
        let gx = if x > 0 && x + 1 < g.w { (zi - at(x - 1, y)).max(zi - at(x + 1, y)).max(0.0) / g.dx } else { 0.0 };
        let gy = if y > 0 && y + 1 < g.h { (zi - at(x, y - 1)).max(zi - at(x, y + 1)).max(0.0) / g.dy } else { 0.0 };
        let correction = ((gx * gx + gy * gy).sqrt() * d / (zi - zr)).clamp(1.0, MAX_CORRECTION);

        let f = r.k * ke * tree.area[i].min(r.a_max).powf(r.m) * correction / d_ref;
        let mut zn = (zi + f * zr) / (1.0 + f);
        let zc = zr + r.tan_talus * d;
        if zn > zc && (r.thermal > 0.0 || r.debris > 0.0) {
            let fh = (r.thermal + r.debris * tree.steep[i]) * ke / d_ref;
            zn = (zi + f * zr + fh * zc) / (1.0 + f + fh);
        }
        zn = zn.min(zr + r.tan_cliff * d);
        ero[i] = zi - zn;
        z[i] = zn;
        sed[i] = (sed[i] - ero[i]).max(0.0);
    }

    // A channel can cut deep beside a cell that drains elsewhere: limit every
    // cell to the cliff slope above all its neighbours, low cells first so
    // the limit carries uphill. What falls joins the eroded material.
    if r.tan_cliff.is_finite() {
        for &i in &tree.order {
            let i = i as usize;
            let mut top = z[i];
            for k in 0..8 {
                if let Some(j) = g.neighbour(i, k) {
                    top = top.min(z[j] + r.tan_cliff * g.dist[k]);
                }
            }
            if top < z[i] {
                let fall = z[i] - top;
                ero[i] += fall;
                z[i] = top;
                sed[i] = (sed[i] - fall).max(0.0);
            }
        }
    }

    // Deposition, donors first: material is carried down the tree and
    // settles below the equilibrium slope and in filled hollows.
    if r.deposition > 0.0 || r.lake_fill > 0.0 {
        let (flux, donor_low) = (&mut tree.flux, &mut tree.donor_low);
        flux.fill(0.0);
        donor_low.fill(f32::MAX);
        for &i in tree.order.iter().rev() {
            let i = i as usize;
            let rc = tree.receiver[i] as usize;
            if rc == i {
                continue;
            }
            let mut q = flux[i];
            if q > 0.0 {
                let room = if tree.lake[i] {
                    r.lake_fill * (tree.filled[i] - z[i])
                } else {
                    let k = tree.dir[i] as usize;
                    let a = tree.area[i];
                    let mut slope = r.tan_deposition;
                    if a > DEPOSITION_AREA {
                        slope *= (a / DEPOSITION_AREA).powf(-r.deposition_exp);
                    }
                    r.deposition * ((z[rc] + slope * g.dist[k]).min(donor_low[i]) - z[i])
                };
                if room > 0.0 {
                    let dep = q.min(room);
                    z[i] += dep;
                    sed[i] += dep;
                    q -= dep;
                }
            }
            q += ero[i].max(0.0);
            if q > 0.0 {
                flux[rc] += q;
                donor_low[rc] = donor_low[rc].min(z[i]);
            }
        }
    }

    settle(g, z, sed, r.tan_sediment, 2);
}

/// Loose sediment steeper than its repose slope slides to lower neighbours:
/// each cell sheds a quarter of its largest excess (at most its sediment),
/// shared in proportion to the excess. Gathered per cell, so it runs in
/// parallel.
fn settle(g: &Lattice, z: &mut [f32], sed: &mut [f32], tan_repose: f32, passes: u32) {
    let n = g.n();
    if !sed.par_iter().any(|v| *v > 0.0) {
        return;
    }
    let excess = |z: &[f32], i: usize, j: usize, k: usize| (z[i] - z[j] - tan_repose * g.dist[k]).max(0.0);
    let mut shed = vec![(0.0f32, 0.0f32); n]; // (amount, total excess)
    let mut next = vec![0.0f32; n];
    for _ in 0..passes {
        {
            let (z, sed) = (&*z, &*sed);
            shed.par_iter_mut().enumerate().for_each(|(i, out)| {
                *out = (0.0, 0.0);
                if sed[i] <= 0.0 {
                    return;
                }
                let (mut total, mut most) = (0.0f32, 0.0f32);
                for k in 0..8 {
                    if let Some(j) = g.neighbour(i, k) {
                        let e = excess(z, i, j, k);
                        total += e;
                        most = most.max(e);
                    }
                }
                if total > 0.0 {
                    *out = ((0.25 * most).min(sed[i]), total);
                }
            });
            next.par_iter_mut().enumerate().for_each(|(j, out)| {
                let mut d = -shed[j].0;
                for k in 0..8 {
                    // Neighbour i in direction k sends along the opposite direction.
                    if let Some(i) = g.neighbour(j, k) {
                        let (amount, total) = shed[i];
                        if amount > 0.0 {
                            d += amount * excess(z, i, j, (k + 4) % 8) / total;
                        }
                    }
                }
                *out = d;
            });
        }
        z.par_iter_mut().zip(sed.par_iter_mut()).zip(next.par_iter()).for_each(|((z, s), d)| {
            if *d != 0.0 {
                *z += d;
                *s = (*s + d).max(0.0);
            }
        });
    }
}

/// `values` (on `from`) upsampled onto `to` through a cubic B-spline, sampled at
/// positions warped by `warp` coarse cells.
fn upsample(values: &[f32], from: GridSpec, to: GridSpec, warp: f32, seed: u32) -> Vec<f32> {
    let sx = (from.width - 1) as f32 / (to.width - 1) as f32;
    let sy = (from.height - 1) as f32 / (to.height - 1) as f32;
    let tw = to.width as usize;
    (0..to.len())
        .into_par_iter()
        .map(|i| {
            let (mut x, mut y) = ((i % tw) as f32 * sx, (i / tw) as f32 * sy);
            if warp > 0.0 {
                // Noise of about two coarse cells' wavelength.
                let p = [x * 0.5, y * 0.5, 0.0];
                x += (value_noise(p, seed) - 0.5) * 2.0 * warp;
                y += (value_noise(p, seed ^ 0x9e37_79b9) - 0.5) * 2.0 * warp;
            }
            bspline(values, from.width as usize, from.height as usize, x, y)
        })
        .collect()
}

/// Cubic B-spline weights at fraction `t`.
fn bspline_weights(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    ]
}

/// `src` (`w` × `h`) at cell position (x, y) through a cubic B-spline: a
/// smoothing, never overshooting interpolant, so the change a coarse level
/// carries down has no ringing and no sharp coarse-cell edges.
fn bspline(src: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let (ix, iy) = (x.floor(), y.floor());
    let (wx, wy) = (bspline_weights(x - ix), bspline_weights(y - iy));
    let (ix, iy) = (ix as isize, iy as isize);
    let mut total = 0.0;
    for (j, wyj) in wy.iter().enumerate() {
        let yy = (iy + j as isize - 1).clamp(0, h as isize - 1) as usize;
        let row = &src[yy * w..(yy + 1) * w];
        let mut acc = 0.0;
        for (k, wxk) in wx.iter().enumerate() {
            acc += wxk * row[(ix + k as isize - 1).clamp(0, w as isize - 1) as usize];
        }
        total += wyj * acc;
    }
    total
}

/// Final state on the simulation grid.
pub struct State {
    pub spec: GridSpec,
    pub height: Vec<f32>,
    /// The finest level's input (the reference for Wear and Deposition).
    pub input: Vec<f32>,
    pub sediment: Vec<f32>,
    /// Drainage area over the reference area, and a cell's.
    pub area: Vec<f32>,
    pub cell_area: f32,
}

/// Run every level from `terrain` (resampled per level).
pub fn simulate(
    s: &Settings,
    levels: &[Level],
    terrain: &Grid,
    strength: Option<&Grid>,
    monitor: &dyn Monitor,
) -> Result<State> {
    let reference = reference_m(s);
    let seed = (s.seed ^ (s.seed >> 32)) as u32;
    let steps = s.steps.max(1);
    let total: f64 = levels.iter().map(|l| l.spec.len() as f64).sum::<f64>().max(1.0);
    let mut done = 0.0;
    let mut previous: Option<(GridSpec, Vec<f32>, Vec<f32>, Vec<f32>)> = None; // spec, height, sediment, input
    let mut last = None;
    for (l, level) in levels.iter().enumerate() {
        check(monitor)?;
        let spec = level.spec;
        let g = Lattice::new(spec, reference);
        let input = if spec == terrain.spec { terrain.data.clone() } else { resample(terrain, spec).data };
        let (mut z, mut sed) = match &previous {
            None => (input.clone(), vec![0.0; g.n()]),
            Some((from, coarse_z, coarse_sed, coarse_input)) => {
                let warp = s.warp.max(0.0) as f32; // in the coarser level's cells
                let lseed = seed ^ l as u32;
                let zs = upsample(coarse_z, *from, spec, warp, lseed);
                let ss = upsample(coarse_sed, *from, spec, warp, lseed);
                let zi = upsample(coarse_input, *from, spec, warp, lseed);
                transfer(&input, &zs, &ss, &zi)
            }
        };
        let mask = strength.map(|m| if m.spec == spec { m.data.clone() } else { resample(m, spec).data });
        let rates = Rates::new(s, level.share / steps as f64);
        let mut tree = Tree::new(g.n());
        let mut ero = vec![0.0f32; g.n()];
        let level_seed = hash(seed ^ hash(spec.width));
        let before = z.clone();
        for _ in 0..steps {
            check(monitor)?;
            step(&g, &rates, &mut tree, &mut z, &mut sed, mask.as_deref(), s.routing.max(0.0) as f32, level_seed, &mut ero);
        }
        if l + 1 == levels.len() && s.smoothing > 0.0 {
            smooth_change(&g, &before, &mut z, s.smoothing.clamp(0.0, 1.0) as f32);
        }
        done += spec.len() as f64;
        monitor.report((done / total) as f32);
        if l + 1 == levels.len() {
            tree.accumulate(&g, &z, None, rates.tan_talus);
            last = Some(State { spec, height: z, input, sediment: sed, area: tree.area, cell_area: g.cell_area });
        } else {
            previous = Some((spec, z, sed, input));
        }
    }
    Ok(last.unwrap())
}

/// A finer level's starting bedrock and sediment from the coarser level's
/// result (`zs` heights, `ss` sediment, `zi` input, all upsampled) and the
/// finer input. The finer input's own detail (what the coarser input lacks)
/// is added to the coarser bedrock, but damped where the coarser level cut
/// much deeper than the detail is tall, so carved valleys stay clean while
/// ridges and slopes keep their texture.
fn transfer(input: &[f32], zs: &[f32], ss: &[f32], zi: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (z, sed): (Vec<f32>, Vec<f32>) = (0..input.len())
        .into_par_iter()
        .map(|i| {
            let ss = ss[i].max(0.0);
            let rock = zs[i] - ss;
            let cut = (rock - zi[i]).abs();
            let detail = input[i] - zi[i];
            let ad = detail.abs();
            let b = rock + if ad > 0.0 { detail * ad / (ad + cut) } else { 0.0 };
            let s = (zs[i] - b).clamp(0.0, 2.0 * ss);
            (b + s, s)
        })
        .unzip();
    (z, sed)
}

/// Blend this level's change towards a 3 × 3 blur of it.
fn smooth_change(g: &Lattice, before: &[f32], z: &mut [f32], amount: f32) {
    let (w, h) = (g.w, g.h);
    let d: Vec<f32> = z.iter().zip(before).map(|(a, b)| a - b).collect();
    let blur = |v: &[f32], horizontal: bool| -> Vec<f32> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let (a, b) = if horizontal {
                    (y * w + x.saturating_sub(1), y * w + (x + 1).min(w - 1))
                } else {
                    (y.saturating_sub(1) * w + x, (y + 1).min(h - 1) * w + x)
                };
                0.25 * (v[a] + v[b]) + 0.5 * v[i]
            })
            .collect()
    };
    let b = blur(&blur(&d, true), false);
    z.par_iter_mut().enumerate().for_each(|(i, v)| *v = before[i] + d[i] + amount * (b[i] - d[i]));
}

/// Which output a mask is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Flow,
    Wear,
    Deposition,
    Sediment,
}

pub fn output(st: &State, which: Output) -> Vec<f32> {
    let top = (st.height.len() as f32).ln();
    (0..st.height.len())
        .into_par_iter()
        .map(|i| {
            let change = st.height[i] - st.input[i];
            let half = |v: f32, h: f32| v / (h + v);
            match which {
                Output::Flow => ((st.area[i] / st.cell_area).max(1.0).ln() / top).clamp(0.0, 1.0),
                Output::Wear => half((-change).max(0.0), WEAR_HALF_M),
                Output::Deposition => half(change.max(0.0), DEPOSITION_HALF_M),
                Output::Sediment => half(st.sediment[i].max(0.0), DEPOSITION_HALF_M),
            }
        })
        .collect()
}

pub struct Outputs {
    pub height: Grid,
    pub flow: Grid,
    pub wear: Grid,
    pub deposition: Grid,
    pub sediment: Grid,
}

/// Erode `terrain`, simulating on [`sim_spec`] and returning grids on the
/// terrain's own grid.
pub fn solve(terrain: &Grid, strength: Option<&Grid>, s: &Settings, monitor: &dyn Monitor) -> Result<Outputs> {
    check(monitor)?;
    let spec = terrain.spec;
    let sim = sim_spec(spec, s);
    let levels = levels(s, sim)?;
    let st = simulate(s, &levels, terrain, strength, monitor)?;
    let same = sim == spec;
    let grid = |which| Grid { spec: sim, data: output(&st, which) };
    let up = |g: Grid| if same { g } else { Grid::from_fn(spec, |x, y| g.sample_bilinear_m(x, y)) };
    let height = if same {
        Grid { spec, data: st.height.clone() }
    } else {
        let delta = Grid { spec: sim, data: st.height.iter().zip(&st.input).map(|(a, b)| a - b).collect() };
        Grid::from_fn_indexed(spec, |i, x, y| terrain.data[i] + delta.sample_bilinear_m(x, y))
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
    use crate::Unmonitored;

    fn cone(n: u32, cell: f64) -> Grid {
        let size = (n - 1) as f64 * cell;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [size, size]);
        Grid::from_fn(spec, |x, y| {
            let r = ((x - size / 2.0).powi(2) + (y - size / 2.0).powi(2)).sqrt();
            ((size * 0.45 - r).max(0.0) * 0.4 + (x * 0.05).sin() * 2.0 + (y * 0.037).cos() * 2.0) as f32
        })
    }

    fn settings() -> Settings {
        Settings { erosion_scale_m: 640.0, detail_m: 10.0, ..Settings::default() }
    }

    #[test]
    fn shares_fall_geometrically_coarsest_first() {
        let sim = GridSpec::new(257, 257, [0.0, 0.0], [2560.0, 2560.0]);
        let l = levels(&settings(), sim).unwrap();
        assert_eq!(l.iter().map(|l| l.spec.width).collect::<Vec<_>>(), vec![33, 65, 129, 257]);
        let r = settings().share_ratio;
        for (i, level) in l.iter().enumerate() {
            assert!((level.share - (1.0 - r) * r.powi(i as i32)).abs() < 1e-12);
        }
        // A preview two levels short sums to the same total.
        let preview = levels(&settings(), GridSpec::new(65, 65, [0.0, 0.0], [2560.0, 2560.0])).unwrap();
        let total = |l: &[Level]| l.iter().map(|l| l.share).sum::<f64>();
        assert_eq!(preview.len(), 2);
        assert!((total(&preview) - total(&l)).abs() < 1e-12);
    }

    #[test]
    fn flood_orders_receivers_first() {
        let g = cone(65, 10.0);
        let lat = Lattice::new(g.spec, 5120.0);
        let mut t = Tree::new(lat.n());
        t.flood(&lat, &g.data);
        t.route(&lat, 2.0, 1);
        assert_eq!(t.order.len(), lat.n());
        for i in 0..lat.n() {
            let r = t.receiver[i] as usize;
            assert!(r == i || t.rank[r] < t.rank[i], "cell {i}");
            assert!(t.filled[i] >= g.data[i]);
        }
    }

    #[test]
    fn erodes_deterministically_and_keeps_heights_finite() {
        let g = cone(129, 10.0);
        let run = || solve(&g, None, &settings(), &Unmonitored).unwrap();
        let out = run();
        assert!(out.height.data.iter().all(|v| v.is_finite()));
        let worn = out.wear.data.iter().filter(|v| **v > 0.01).count();
        assert!(worn > 500, "only {worn} cells worn");
        assert_eq!(out.height.data, run().height.data);
    }

    #[test]
    fn zero_strength_changes_little() {
        let g = cone(65, 10.0);
        let s = Settings { strength: 0.0, thermal: 0.0, debris: 0.0, deposition: 0.0, lake_fill: 0.0, smoothing: 0.0, cliff_deg: 0.0, ..settings() };
        let out = solve(&g, None, &s, &Unmonitored).unwrap();
        let most = g.data.iter().zip(&out.height.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(most < 0.5, "changed by {most} m");
    }
}
