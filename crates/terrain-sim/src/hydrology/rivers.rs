//! Rivers: channels carved where the water draining through a point exceeds
//! a source area, widening and deepening downstream. Courses come from D8
//! routing on the drainage grid, smoothed into curves and drawn at full
//! resolution.

use rayon::prelude::*;
use terrain_field::ops::smoothstep;
use terrain_field::{Grid, GridSpec};

use crate::hydrology::drainage::Drainage;
use crate::hydrology::routing::{Routing, accumulate_d8, log_mask};
use crate::{Monitor, Result, check};
use terrain_field::noise::{self as basis, Basis};

/// Settings, as on the Rivers node.
pub struct Settings {
    /// Area that must drain through a point before a river starts there.
    pub source_area_km2: f64,
    /// Width of the largest rivers (draining 1000 × the source area).
    pub width_m: f64,
    /// Depth of the largest rivers below their water surface.
    pub depth_m: f64,
    /// Width of the sloping bank beside each river.
    pub bank_width_m: f64,
    /// How far rivers wander from the valley line.
    pub meander_m: f64,
}

/// Carved terrain, water and masks.
pub struct Output {
    pub height: Grid,
    pub water_surface: Grid,
    pub river: Grid,
    pub riverbank: Grid,
}

/// A short straight piece of river centreline with its properties at each
/// end: water level (m), half width (m) and depth (m).
#[derive(Clone, Copy)]
pub struct Reach {
    a: [f64; 2],
    b: [f64; 2],
    level: [f64; 2],
    half_width: [f64; 2],
    depth: [f64; 2],
}

impl Reach {
    /// Reach of influence beyond the centreline, metres.
    fn radius(&self, bank: f64) -> f64 {
        self.half_width[0].max(self.half_width[1]) + bank
    }
}

/// Each river bend (a quadratic Bézier) is drawn as this many straight reaches.
const PIECES: usize = 4;

/// River centrelines from the routing: every river cell draws a curve from
/// the middle of its link to the middle of its receiver's link, so D8 steps
/// become smooth bends and tributaries join smoothly.
fn river_reaches(d: &Drainage, r: &Routing, area: &[f64], s: &Settings, seed: u64) -> Vec<Reach> {
    let (w, _) = d.size();
    let source = s.source_area_km2 * 1.0e6;
    let (max_w, depth) = (s.width_m, s.depth_m);
    // Meander: shift the centreline by a smooth random field so rivers
    // don't follow the drainage grid's 45° steps. The shift fades out at
    // the world's edges so rivers still leave through them.
    let amp = s.meander_m;
    let wavelength = (12.0 * amp).max(50.0);
    let spec = d.spec;
    let edge_x = [spec.origin_m[0], spec.origin_m[0] + spec.extent_m[0]];
    let edge_y = [spec.origin_m[1], spec.origin_m[1] + spec.extent_m[1]];
    let pos = |i: usize| {
        let (x, y) = (spec.x_m((i % w) as u32), spec.y_m((i / w) as u32));
        if amp <= 0.0 {
            return [x, y];
        }
        let to_edge = (x - edge_x[0])
            .min(edge_x[1] - x)
            .min(y - edge_y[0])
            .min(edge_y[1] - y);
        let k = amp * (to_edge / (2.0 * amp)).min(1.0);
        let (u, v) = (x / wavelength, y / wavelength);
        [
            x + k * basis::fbm(Basis::Perlin, u, v, seed, 3, 2.0, 0.5),
            y + k * basis::fbm(Basis::Perlin, u, v, seed ^ 0x6d65_616e, 3, 2.0, 0.5),
        ]
    };
    let mid = |a: [f64; 2], b: [f64; 2]| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
    // Size grows with drained area on a log scale, from a tenth at the source
    // to full size at 1000 × the source area.
    let size = |i: usize| log_mask(area[i], source, source * 1000.0) as f64;
    let half_width = |i: usize| 0.5 * max_w * (0.1 + 0.9 * size(i));
    let deep = |i: usize| depth * (0.3 + 0.7 * size(i));
    let level = |i: usize| r.filled[i];
    let is_river = |i: usize| area[i] >= source;
    let mut reaches = Vec::new();
    // Downstream-first order keeps the list deterministic.
    for &i in &r.stack {
        let j = r.receiver[i];
        if j == i || !is_river(i) {
            continue;
        }
        let k = r.receiver[j];
        let (pi, pj) = (pos(i), pos(j));
        let start = mid(pi, pj);
        let (end, end_level, end_hw, end_depth) = if k == j {
            (pj, level(j), half_width(j), deep(j))
        } else {
            (
                mid(pj, pos(k)),
                0.5 * (level(j) + level(k)),
                half_width(j),
                deep(j),
            )
        };
        let start_level = 0.5 * (level(i) + level(j));
        let (start_hw, start_depth) = (0.5 * (half_width(i) + half_width(j)), 0.5 * (deep(i) + deep(j)));
        let point = |t: f64| {
            let u = 1.0 - t;
            [
                u * u * start[0] + 2.0 * u * t * pj[0] + t * t * end[0],
                u * u * start[1] + 2.0 * u * t * pj[1] + t * t * end[1],
            ]
        };
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        for p in 0..PIECES {
            let (t0, t1) = (p as f64 / PIECES as f64, (p + 1) as f64 / PIECES as f64);
            reaches.push(Reach {
                a: point(t0),
                b: point(t1),
                level: [lerp(start_level, end_level, t0), lerp(start_level, end_level, t1)],
                half_width: [lerp(start_hw, end_hw, t0), lerp(start_hw, end_hw, t1)],
                depth: [lerp(start_depth, end_depth, t0), lerp(start_depth, end_depth, t1)],
            });
        }
    }
    // Headwaters: from each river cell no river flows into, to the middle
    // of its first link.
    let mut fed = vec![false; area.len()];
    for &i in &r.stack {
        if is_river(i) && r.receiver[i] != i {
            fed[r.receiver[i]] = true;
        }
    }
    for &i in &r.stack {
        let j = r.receiver[i];
        if j == i || !is_river(i) || fed[i] {
            continue;
        }
        let pi = pos(i);
        reaches.push(Reach {
            a: pi,
            b: mid(pi, pos(j)),
            level: [level(i), 0.5 * (level(i) + level(j))],
            half_width: [half_width(i), 0.5 * (half_width(i) + half_width(j))],
            depth: [deep(i), 0.5 * (deep(i) + deep(j))],
        });
    }
    reaches
}

/// The river courses of `d`; `seed` shapes the meanders.
pub fn plan(d: &Drainage, s: &Settings, seed: u64, monitor: &dyn Monitor) -> Result<Vec<Reach>> {
    let [dx, dy] = d.spec.cell_size_m();
    let r = d.route();
    check(monitor)?;
    let area = accumulate_d8(&r, dx * dy);
    let reaches = river_reaches(d, &r, &area, s, seed);
    check(monitor)?;
    Ok(reaches)
}

/// River channels, banks and water over `spec` (terrain `t`).
pub fn draw(spec: GridSpec, t: &Grid, reaches: &[Reach], s: &Settings) -> Output {
    let (w, ht) = (spec.width as usize, spec.height as usize);
    let bank = s.bank_width_m;
    let [cx, cy] = spec.cell_size_m();
    let pixel = cx.min(cy);
    // Bucket reaches by blocks of rows; each block is then independent.
    const BLOCK: usize = 32;
    let blocks = ht.div_ceil(BLOCK);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); blocks];
    let row_of = |y: f64| (y - spec.origin_m[1]) / cy;
    for (n, reach) in reaches.iter().enumerate() {
        let rad = reach.radius(bank) + pixel;
        let lo = row_of(reach.a[1].min(reach.b[1]) - rad).floor().max(0.0) as usize;
        let hi = (row_of(reach.a[1].max(reach.b[1]) + rad).ceil().max(0.0) as usize).min(ht - 1);
        if lo > hi {
            continue;
        }
        for bucket in &mut buckets[lo / BLOCK..=hi / BLOCK] {
            bucket.push(n as u32);
        }
    }

    let mut height = t.data.clone();
    let mut surface = t.data.clone();
    let mut river = vec![0.0f32; spec.len()];
    let mut riverbank = vec![0.0f32; spec.len()];
    height
        .par_chunks_mut(w * BLOCK)
        .zip(surface.par_chunks_mut(w * BLOCK))
        .zip(river.par_chunks_mut(w * BLOCK))
        .zip(riverbank.par_chunks_mut(w * BLOCK))
        .enumerate()
        .for_each(|(block, (((height, surface), river), riverbank))| {
            let j0 = block * BLOCK;
            let rows = height.len() / w;
            let mut water_level = vec![f64::NEG_INFINITY; height.len()];
            for &n in &buckets[block] {
                let reach = &reaches[n as usize];
                let rad = reach.radius(bank) + pixel;
                let (x0, x1) = (reach.a[0].min(reach.b[0]) - rad, reach.a[0].max(reach.b[0]) + rad);
                let (y0, y1) = (reach.a[1].min(reach.b[1]) - rad, reach.a[1].max(reach.b[1]) + rad);
                let i_lo = ((x0 - spec.origin_m[0]) / cx).floor().max(0.0) as usize;
                let i_hi = (((x1 - spec.origin_m[0]) / cx).ceil().max(0.0) as usize).min(w - 1);
                let r_lo = (row_of(y0).floor().max(j0 as f64) as usize).max(j0);
                let r_hi = (row_of(y1).ceil().max(0.0) as usize).min(j0 + rows - 1);
                let (ax, ay) = (reach.b[0] - reach.a[0], reach.b[1] - reach.a[1]);
                let len2 = ax * ax + ay * ay;
                for j in r_lo..=r_hi {
                    let y = spec.y_m(j as u32);
                    for i in i_lo..=i_hi {
                        let x = spec.x_m(i as u32);
                        let (px, py) = (x - reach.a[0], y - reach.a[1]);
                        let s = if len2 > 0.0 {
                            ((px * ax + py * ay) / len2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let (qx, qy) = (px - s * ax, py - s * ay);
                        let dist = (qx * qx + qy * qy).sqrt();
                        let hw = reach.half_width[0] + (reach.half_width[1] - reach.half_width[0]) * s;
                        if dist >= hw + bank.max(0.5 * pixel) {
                            continue;
                        }
                        let level = reach.level[0] + (reach.level[1] - reach.level[0]) * s;
                        let depth = reach.depth[0] + (reach.depth[1] - reach.depth[0]) * s;
                        let k = (j - j0) * w + i;
                        let h = t.data[j * w + i] as f64;
                        let target = if dist < hw {
                            let u = dist / hw;
                            level - depth * (1.0 - u * u)
                        } else if bank > 0.0 {
                            let u = ((dist - hw) / bank) as f32;
                            level + smoothstep(0.0, 1.0, u) as f64 * (h - level)
                        } else {
                            h
                        };
                        height[k] = height[k].min(target.min(h) as f32);
                        // Share of the pixel covered by water, so rivers
                        // narrower than a pixel still show.
                        let cover = ((hw - dist) / pixel + 0.5).clamp(0.0, 1.0) as f32;
                        river[k] = river[k].max(cover);
                        if dist < hw {
                            water_level[k] = water_level[k].max(level);
                        } else if bank > 0.0 {
                            let u = ((dist - hw) / bank) as f32;
                            riverbank[k] = riverbank[k].max(1.0 - smoothstep(0.0, 1.0, u));
                        }
                    }
                }
            }
            for k in 0..height.len() {
                riverbank[k] *= 1.0 - river[k];
                surface[k] = if water_level[k] > height[k] as f64 {
                    water_level[k] as f32
                } else {
                    height[k]
                };
            }
        });
    Output {
        height: Grid { spec, data: height },
        water_surface: Grid { spec, data: surface },
        river: Grid { spec, data: river },
        riverbank: Grid {
            spec,
            data: riverbank,
        },
    }
}
