//! **Rock Noise** (`surface.rock_noise`): a field of loose rocks on flat
//! ground, modelled on Gaea's RockNoise. Like Gaea's, it is a generator: lay
//! it onto a terrain with Combine (Add or Max), masked by e.g. erosion's
//! Deposits, Slope or Flow.
//!
//! How it works (inferred from Gaea's docs and pictures; theirs names no
//! method): the ground is divided into cells as in Worley noise, and each
//! cell may hold one rock, a little off its centre. A rock is a convex solid
//! seen from above: the lowest of a set of planes, a gently tilted top and
//! steep sides facing in several directions, with a bevel between them, cut
//! off at the ground. Overlapping rocks join (the highest wins), so rocks
//! gather into clusters. Each octave adds rocks half the size in the gaps
//! between the larger ones, like octaves of noise.
//!
//! Every rock is a function of position only, so the field is the same at
//! any resolution and tiles without seams.

use std::sync::Arc;

use rayon::prelude::*;
use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

/// SplitMix64: a well-mixed 64-bit hash.
#[inline]
pub(crate) fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A stream of random numbers 0..1 for one cell.
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn cell(cx: i64, cy: i64, seed: u64) -> Self {
        Rng(mix(mix(seed ^ (cx as u64).wrapping_mul(0x632b_e59b_d9b4_e019)) ^ (cy as u64).wrapping_mul(0x8cb9_2ba7_2f3d_8dd7)))
    }
    #[inline]
    pub(crate) fn next(&mut self) -> f64 {
        self.0 = mix(self.0);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The look of the rocks (Gaea's Style A, B, C).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Style {
    /// Blocky rocks with flat faces and sharp edges.
    Angular,
    /// Smooth, rounded boulders.
    Rounded,
    /// Low, flat slabs with steep edges, like flagstones.
    Slabs,
}

impl Style {
    fn from_key(key: &str) -> Self {
        match key {
            "rounded" => Style::Rounded,
            "slabs" => Style::Slabs,
            _ => Style::Angular,
        }
    }
}

/// How the rocks are laid out.
pub(crate) struct RockField {
    /// Cell size of the first octave, in metres (about the largest rock's width).
    pub(crate) size: f64,
    pub(crate) octaves: u32,
    /// 0 = every rock fills its cell, 1 = sizes from a quarter to all of it.
    pub(crate) variety: f64,
    /// Share of cells holding a rock.
    pub(crate) coverage: f64,
    /// Rock height as a share of its width.
    pub(crate) height_ratio: f64,
    pub(crate) style: Style,
    pub(crate) seed: u64,
}

/// Furthest a rock reaches from its centre, as a multiple of its radius
/// (polygon corners and the jitter of its faces).
const REACH: f64 = 1.35;

impl RockField {
    /// Height in metres at world (x, y), and a random value 0.1..1 naming the
    /// rock there (0 on bare ground).
    pub(crate) fn sample(&self, x: f64, y: f64) -> (f64, f32) {
        let (mut best, mut id) = (0.0f64, 0.0f32);
        for o in 0..self.octaves {
            let cell = self.size / 2f64.powi(o as i32);
            let seed = terrain_core::seed::derive(self.seed, 100 + o as u64);
            // Lattice units, offset per octave so octaves don't share a grid.
            let (u, v) = (x / cell + 0.37 * o as f64, y / cell + 0.71 * o as f64);
            let (ix, iy) = (u.floor() as i64, v.floor() as i64);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (cx, cy) = (ix + dx, iy + dy);
                    let mut r = Rng::cell(cx, cy, seed);
                    if r.next() >= self.coverage {
                        continue;
                    }
                    // Centre within 0.3 of the cell centre and radius at most
                    // 0.48, so with REACH no rock reaches beyond the 3 × 3
                    // neighbourhood.
                    let px = cx as f64 + 0.5 + 0.6 * (r.next() - 0.5);
                    let py = cy as f64 + 0.5 + 0.6 * (r.next() - 0.5);
                    let radius = 0.48 * (1.0 - 0.75 * self.variety * r.next());
                    let (ddx, ddy) = (u - px, v - py);
                    let d2 = ddx * ddx + ddy * ddy;
                    if d2 >= (REACH * radius).powi(2) {
                        continue;
                    }
                    // Normalised: the rock has radius 1 here.
                    let h = rock(self.style, ddx / radius, ddy / radius, self.height_ratio, &mut r);
                    let h = h * radius * cell;
                    if h > best {
                        best = h;
                        id = 0.1 + 0.9 * r.next() as f32;
                    }
                }
            }
        }
        (best, id)
    }
}

/// Height of one rock of radius 1 at offset (x, y) from its centre, in rock
/// radii (0 off the rock). `r` gives this rock's random shape.
fn rock(style: Style, x: f64, y: f64, height_ratio: f64, r: &mut Rng) -> f64 {
    // Each rock's own height, rotation and tilt of its top.
    let aspect = height_ratio * (0.6 + 0.8 * r.next());
    let rot = r.next() * std::f64::consts::TAU;
    let (tx, ty) = (r.next() - 0.5, r.next() - 0.5);
    match style {
        Style::Rounded => {
            // A squashed, slightly lumpy dome: an ellipse in plan, a
            // superellipse in profile (fuller than a sphere at the base).
            let stretch = 0.75 + 0.5 * r.next();
            let (c, s) = (rot.cos(), rot.sin());
            let (a, b) = ((c * x + s * y) / stretch, (-s * x + c * y) * stretch);
            let d = (a * a + b * b).sqrt();
            if d >= 1.0 {
                return 0.0;
            }
            let lump = 1.0 + 0.12 * ((3.0 * (a + rot)).sin() * (2.0 * (b - rot)).cos());
            2.0 * aspect * (1.0 - d.powf(2.5)).powf(0.6) * lump * (1.0 + 0.3 * (tx * x + ty * y))
        }
        Style::Angular | Style::Slabs => {
            let slabs = style == Style::Slabs;
            let top = if slabs { 0.5 * aspect } else { 2.0 * aspect };
            // The top: a gently tilted plane (slabs tilt more, like
            // flagstones settled unevenly).
            let tilt = if slabs { 0.25 } else { 0.35 * top };
            let mut h = top * (1.0 + tilt * (tx * x + ty * y));
            // Sides: one plane per face, facing outwards, reaching the
            // ground at about the radius. Steep, so the rock reads as a
            // block. A bevel ring between top and sides breaks the edge.
            let faces = if slabs { 7 + (r.next() * 3.0) as u32 } else { 5 + (r.next() * 3.0) as u32 };
            let step = std::f64::consts::TAU / faces as f64;
            for j in 0..faces {
                // Slabs break along uneven lines: faces jitter more and sit
                // at more varied distances, so outlines aren't regular polygons.
                let jitter = if slabs { 0.7 } else { 0.35 };
                let angle = rot + step * (j as f64 + jitter * (r.next() - 0.5));
                let (nx, ny) = (angle.cos(), angle.sin());
                let along = nx * x + ny * y;
                let reach = if slabs { 0.6 + 0.45 * r.next() } else { 0.8 + 0.25 * r.next() };
                let steep = if slabs { 6.0 } else { 2.5 + 2.5 * r.next() };
                h = h.min(steep * top.max(0.3) * (reach - along));
                // The bevel: a gentler plane cutting the corner between top
                // and side.
                let bevel = 0.55 + 0.25 * r.next();
                h = h.min(top * (1.0 + 1.1 * (bevel - along)));
            }
            // Round off far corners (where jittered faces leave a wide gap)
            // inside REACH, so no rock is clipped by the search radius.
            let d = (x * x + y * y).sqrt();
            h = h.min(6.0 * top.max(0.3) * (1.25 - d));
            h.max(0.0)
        }
    }
}

pub struct RockNoise {
    schema: NodeSchema,
}

impl Default for RockNoise {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "surface.rock_noise".into(),
                type_version: 1,
                label: "Rock Noise".into(),
                category: "Surface".into(),
                description: "A field of loose rocks on flat ground: faceted blocks, boulders or slabs \
                              of varied size, with smaller rocks filling the gaps between larger ones. \
                              Lay it onto a terrain with Combine (Add or Max), masked where rocks \
                              should lie. Rocks gives each rock its own value, for colouring."
                    .into(),
                inputs: vec![],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("rocks", "Rocks", PortType::Mask),
                ],
                params: vec![
                    ParamDef::metres("size_m", "Size", 200.0, 1.0, 100_000.0)
                        .describe("Width of the largest rocks, in metres."),
                    ParamDef::float("variety", "Variety", 0.5, 0.0, 1.0).describe(
                        "How much the rocks differ in size: 0 makes every rock of an octave the \
                         same size; 1 mixes rocks from a quarter to the full size.",
                    ),
                    ParamDef::int("octaves", "Octaves", 3, 1, 8).describe(
                        "Each octave adds rocks half the size in the gaps between the larger ones \
                         from the octave before.",
                    ),
                    ParamDef::float("coverage", "Coverage", 0.75, 0.0, 1.0)
                        .describe("Share of the ground covered: 1 packs the rocks together, low values scatter them."),
                    ParamDef::float("height_ratio", "Height", 0.5, 0.05, 1.5)
                        .describe("How tall the rocks are, as a share of their width."),
                    ParamDef::choice(
                        "style",
                        "Style",
                        "angular",
                        &[
                            ("angular", "A: Angular (blocks with flat faces)"),
                            ("rounded", "B: Rounded (smooth boulders)"),
                            ("slabs", "C: Slabs (low, flat stones)"),
                        ],
                    ),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for RockNoise {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let field = RockField {
            size: ctx.f64("size_m"),
            octaves: ctx.i64("octaves").clamp(1, 8) as u32,
            variety: ctx.f64("variety"),
            coverage: ctx.f64("coverage"),
            height_ratio: ctx.f64("height_ratio"),
            style: Style::from_key(&ctx.choice("style")),
            seed: ctx.seed,
        };
        // Sample once, then split height and rock ids.
        let s = ctx.spec;
        let w = s.width as usize;
        let mut both = vec![(0.0f32, 0.0f32); s.len()];
        both.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let y = s.y_m(j as u32);
            for (i, v) in row.iter_mut().enumerate() {
                let (h, id) = field.sample(s.x_m(i as u32), y);
                *v = (h as f32, id);
            }
        });
        let height = Grid::from_fn_indexed(s, |i, _, _| both[i].0);
        let rocks = Grid::from_fn_indexed(s, |i, _, _| both[i].1);
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(Arc::new(height))),
            ("rocks".to_string(), Value::Mask(Arc::new(rocks))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(style: Style) -> RockField {
        RockField { size: 100.0, octaves: 3, variety: 0.5, coverage: 0.75, height_ratio: 0.5, style, seed: 7 }
    }

    #[test]
    fn rocks_stand_on_flat_ground() {
        for style in [Style::Angular, Style::Rounded, Style::Slabs] {
            let f = field(style);
            let (mut ground, mut max) = (0, 0.0f64);
            for j in 0..200 {
                for i in 0..200 {
                    let (h, id) = f.sample(i as f64 * 2.5, j as f64 * 2.5);
                    assert!(h.is_finite() && h >= 0.0);
                    assert_eq!(h == 0.0, id == 0.0, "{style:?}: id marks rock exactly");
                    ground += (h == 0.0) as u32;
                    max = max.max(h);
                }
            }
            // Some bare ground, mostly rock, and no rock taller than its width.
            assert!(ground > 400 && ground < 30_000, "{style:?}: {ground} ground samples");
            assert!(max > 10.0 && max < 100.0, "{style:?}: max {max}");
        }
    }

    #[test]
    fn rocks_stay_within_their_neighbourhood() {
        // A rock never reaches past the 3 × 3 cells searched: check the
        // worst case (largest radius, centre at the edge of its range).
        let reach = 0.3 + 0.48 * REACH;
        assert!(reach < 1.0, "{reach}");
    }
}
