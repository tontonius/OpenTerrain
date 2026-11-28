//! Flow routing shared by erosion and water: Priority-Flood+ε routing,
//! depression filling and D8 flow accumulation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rayon::prelude::*;

/// Flow masks: drained area (m²) on a log scale, black to white.
pub const FLOW_LO_M2: f64 = 5.0e3;
pub const FLOW_HI_M2: f64 = 5.0e7;

/// Routing gradient added across flats and filled pits (m per m).
pub const EPSILON_SLOPE: f64 = 1.0e-5;

/// Neighbour offsets (dx, dy) in a fixed order: 4 edges, then 4 diagonals.
pub const D8: [(i64, i64); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

/// An f64 as an order-preserving integer, for priority queues.
#[inline]
pub fn order_key(v: f64) -> u64 {
    let b = v.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// A fixed pseudo-random value in 0..1 for a cell.
#[inline]
pub fn unit_hash(i: u64) -> f64 {
    (terrain_field::seed::mix64(i ^ 0x9e37_79b9_7f4a_7c15) >> 11) as f64 / (1u64 << 53) as f64
}

/// Kinds of link from a cell to its receiver, indexing [`Routing::lengths`]
/// and the per-step tables built from them.
pub const LINK_X: u8 = 0;
pub const LINK_Y: u8 = 1;
pub const LINK_DIAGONAL: u8 = 2;
pub const LINK_OUTLET: u8 = 3;

/// Flow routing for one surface.
pub struct Routing {
    /// Downstream neighbour of each cell (itself for outlets).
    pub receiver: Vec<usize>,
    /// Kind of link to the receiver (`LINK_*`).
    pub link: Vec<u8>,
    /// Length of each kind of link, metres (1 for outlets).
    pub lengths: [f64; 4],
    /// Cells ordered so every receiver comes before its donors; filled
    /// heights never fall along it.
    pub stack: Vec<usize>,
    /// Surface with pits filled, plus a tiny ε gradient (routing only).
    pub filled: Vec<f64>,
}

impl Routing {
    /// Distance from cell `i` to its receiver, metres.
    #[inline]
    pub fn distance(&self, i: usize) -> f64 {
        self.lengths[self.link[i] as usize]
    }

    /// `f(length)` for every kind of link, so per-cell work can look it up.
    pub fn per_link(&self, f: impl Fn(f64) -> f64) -> [f64; 4] {
        self.lengths.map(f)
    }
}

/// The fixed random factor `0.25 + 1.5 × unit_hash(cell)` that makes ε
/// routing wander across flats (the same for every step).
pub fn flat_jitter(n: usize) -> Vec<f64> {
    (0..n)
        .into_par_iter()
        .map(|j| 0.25 + 1.5 * unit_hash(j as u64))
        .collect()
}

#[inline]
fn is_edge(i: usize, w: usize, ht: usize) -> bool {
    let (x, y) = (i % w, i / w);
    x == 0 || y == 0 || x + 1 == w || y + 1 == ht
}

/// D8 steps in metres: x, x, y, y, then diagonals.
#[inline]
pub fn d8_steps(dx: f64, dy: f64) -> [f64; 8] {
    let diag = (dx * dx + dy * dy).sqrt();
    [dx, dx, dy, dy, diag, diag, diag, diag]
}

/// Priority-Flood+ε (Barnes, Lehman & Mulla 2014) from the world's edges,
/// then steepest-descent (D8, O'Callaghan & Mark 1984) receivers on the
/// filled surface.
pub fn route(h: &[f64], jitter: &[f64], w: usize, ht: usize, dx: f64, dy: f64) -> Routing {
    let n = h.len();
    let step = d8_steps(dx, dy);
    let diag = step[4];
    // Priority-Flood+ε pops cells in order of (filled height, index): every
    // cell it pushes is above the one just popped, so that order only rises.
    //
    // Most cells end up unraised (filled = own height). Such a cell is always
    // discovered before its turn (by a lower neighbour), so these cells pop
    // exactly in order of (height, index): sort them once, in parallel, and
    // walk that list. Only raised cells (pits and flats) go through a heap.
    // A cell still undiscovered when its turn in the list comes will be
    // raised, and joins the heap when discovered. Merging the two gives the
    // same pop order as one heap of every cell.
    let key = |height: f64, cell: usize| ((order_key(height) as u128) << 64) | cell as u128;
    let mut by_height: Vec<u128> = (0..n).into_par_iter().map(|i| key(h[i], i)).collect();
    by_height.par_sort_unstable();
    let mut filled = vec![f64::NAN; n];
    let mut stack = Vec::with_capacity(n);
    let mut raised: BinaryHeap<Reverse<u128>> = BinaryHeap::new();
    for i in (0..n).filter(|&i| is_edge(i, w, ht)) {
        filled[i] = h[i];
    }
    let mut next = 0;
    loop {
        let top = raised.peek().map(|r| r.0);
        let c = match by_height.get(next) {
            Some(&k) if top.is_none_or(|t| k < t) => {
                next += 1;
                let c = k as u64 as usize;
                // Undiscovered (will be raised) or raised (in the heap): not now.
                if filled[c] != h[c] {
                    continue;
                }
                c
            }
            _ => match raised.pop() {
                Some(Reverse(k)) => k as u64 as usize,
                None => break,
            },
        };
        stack.push(c);
        let (cx, cy) = ((c % w) as i64, (c / w) as i64);
        for (k, (ox, oy)) in D8.iter().enumerate() {
            let (x, y) = (cx + ox, cy + oy);
            if x < 0 || y < 0 || x >= w as i64 || y >= ht as i64 {
                continue;
            }
            let j = y as usize * w + x as usize;
            if !filled[j].is_nan() {
                continue;
            }
            // Jittered ε: across flats and filled pits a plain ε makes flow
            // run in straight lines; a per-cell random factor lets it wander.
            filled[j] = h[j].max(filled[c] + EPSILON_SLOPE * step[k] * jitter[j]);
            if filled[j] != h[j] {
                raised.push(Reverse(key(filled[j], j)));
            }
        }
    }
    // Steepest descent on the filled surface (always downhill, thanks to ε).
    let kind = [
        LINK_X,
        LINK_X,
        LINK_Y,
        LINK_Y,
        LINK_DIAGONAL,
        LINK_DIAGONAL,
        LINK_DIAGONAL,
        LINK_DIAGONAL,
    ];
    let (receiver, link): (Vec<usize>, Vec<u8>) = (0..n)
        .into_par_iter()
        .map(|i| {
            if is_edge(i, w, ht) {
                return (i, LINK_OUTLET);
            }
            let (cx, cy) = ((i % w) as i64, (i / w) as i64);
            let mut best = (i, LINK_OUTLET, 0.0);
            for (k, (ox, oy)) in D8.iter().enumerate() {
                let j = (cy + oy) as usize * w + (cx + ox) as usize;
                let s = (filled[i] - filled[j]) / step[k];
                if s > best.2 {
                    best = (j, kind[k], s);
                }
            }
            (best.0, best.1)
        })
        .unzip();
    Routing {
        receiver,
        link,
        lengths: [dx, dy, diag, 1.0],
        stack,
        filled,
    }
}

/// Plain Priority-Flood (no ε): every depression filled flat to the level
/// where it would spill, draining to the world's edges. `h` values of NaN are
/// not allowed.
pub fn fill_depressions(h: &[f64], w: usize, ht: usize) -> Vec<f64> {
    let n = h.len();
    let key = |height: f64, cell: usize| ((order_key(height) as u128) << 64) | cell as u128;
    let mut filled = vec![f64::NAN; n];
    let mut open: BinaryHeap<Reverse<u128>> = BinaryHeap::new();
    for i in (0..n).filter(|&i| is_edge(i, w, ht)) {
        filled[i] = h[i];
        open.push(Reverse(key(h[i], i)));
    }
    while let Some(Reverse(k)) = open.pop() {
        let c = k as u64 as usize;
        let (cx, cy) = ((c % w) as i64, (c / w) as i64);
        for (ox, oy) in D8 {
            let (x, y) = (cx + ox, cy + oy);
            if x < 0 || y < 0 || x >= w as i64 || y >= ht as i64 {
                continue;
            }
            let j = y as usize * w + x as usize;
            if !filled[j].is_nan() {
                continue;
            }
            filled[j] = h[j].max(filled[c]);
            open.push(Reverse(key(filled[j], j)));
        }
    }
    filled
}

/// Drained area of every cell (m²), each cell passing its own area and
/// everything it receives to its receiver.
pub fn accumulate_d8(r: &Routing, cell_area: f64) -> Vec<f64> {
    let mut a = vec![cell_area; r.receiver.len()];
    for &i in r.stack.iter().rev() {
        let j = r.receiver[i];
        if j != i {
            a[j] += a[i];
        }
    }
    a
}

/// Map a positive quantity to 0..1 on a log scale between `lo` and `hi`.
#[inline]
pub fn log_mask(v: f64, lo: f64, hi: f64) -> f32 {
    if v <= 0.0 {
        return 0.0;
    }
    (libm::log10(v.max(lo) / lo) / libm::log10(hi / lo)).min(1.0) as f32
}
