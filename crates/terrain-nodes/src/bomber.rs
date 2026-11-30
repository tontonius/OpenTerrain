//! **Bomber** (`surface.bomber`): scatter copies of a shape across the world.
//!
//! After Gaea's Bomber, which "takes an input heightfield and 'stamps' or
//! bombs it across the entire terrain surface" with random size, rotation and
//! height. Gaea documents its settings (Iterations, Size, Rotation,
//! Proportional, Height, Distribution Random/Grid, Jitter, Fade Edges, Blend
//! Mode, Seed) but no method; this one is ours:
//!
//! - Stamp Shrink (Gaea's way): the Shape input's whole extent is one stamp,
//!   shrunk into a square Size across, scaled in height by Height and, with
//!   Proportional, by how much it was shrunk (so a shrunken copy keeps the
//!   shape's proportions). Stamp Cut out: each copy is a square Size across
//!   cut from a random place in the Shape input at its own scale, for
//!   textures such as a Rocky floor. Either way the Shape's lowest height
//!   counts as nothing, and Rotation turns the copy.
//! - Copies are placed at random or on a jittered grid over the whole world,
//!   from the seed only, so they don't move with resolution or tiles. Where
//!   the optional Mask is dark, fewer copies land.
//! - Bury sinks each copy by a share of the shape's typical (median) height
//!   above its floor, so only its upper part shows: a textured floor such as
//!   Rocky then sits in the ground instead of on a plinth.
//! - Fade rounds each square stamp into a soft-edged round patch.
//! - Overlapping copies keep the highest (Max) or stack (Add).
//!
//! The result lies on flat ground at 0 m: set it onto a terrain with Insert
//! (Ids keeps the copies apart) or Combine.

use std::sync::Arc;

use rayon::prelude::*;
use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

use crate::rocks::{Rng, mix};

pub struct Bomber {
    schema: NodeSchema,
}

impl Default for Bomber {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "surface.bomber".into(),
                type_version: 1,
                label: "Bomber".into(),
                category: "Surface".into(),
                description: "Scatters copies of a shape (e.g. a Rocky floor, a mountain, a crater) across the world \
                              with random size, rotation and height, on flat ground. Set the result onto a terrain \
                              with Insert, with Ids connected so each copy sits on its own. Mask limits where \
                              copies land; Fade turns square stamps into round patches."
                    .into(),
                inputs: vec![
                    PortDef::new("shape", "Shape", PortType::Heightfield),
                    PortDef::new("mask", "Mask", PortType::Mask).optional(),
                ],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("ids", "Ids", PortType::Mask),
                ],
                params: vec![
                    ParamDef::int("count", "Count", 150, 1, 20_000)
                        .describe("How many copies to scatter over the whole world (before Mask thins them)."),
                    ParamDef::metres("size_min_m", "Size min", 150.0, 1.0, 100_000.0)
                        .describe("Width of the smallest copies, in metres."),
                    ParamDef::metres("size_max_m", "Size max", 400.0, 1.0, 100_000.0)
                        .describe("Width of the largest copies, in metres."),
                    ParamDef::float("rotation_min_deg", "Rotation min", 0.0, 0.0, 360.0).unit("°"),
                    ParamDef::float("rotation_max_deg", "Rotation max", 360.0, 0.0, 360.0)
                        .unit("°")
                        .describe("Each copy is turned by a random angle between Rotation min and max."),
                    ParamDef::float("height_min", "Height min", 0.6, 0.0, 4.0),
                    ParamDef::float("height_max", "Height max", 1.0, 0.0, 4.0)
                        .describe("Each copy's height is scaled by a random factor between Height min and max."),
                    ParamDef::bool("proportional", "Proportional", true).describe(
                        "With Shrink: scale each copy's height with its size, as if the whole shape were \
                         shrunk; a copy a fifth of the world's width is a fifth as tall. Off keeps the \
                         shape's heights.",
                    ),
                    ParamDef::choice(
                        "stamp",
                        "Stamp",
                        "shrink",
                        &[("shrink", "Shrink the whole shape"), ("cutout", "Cut out at full scale")],
                    )
                    .describe(
                        "Shrink fits the Shape input's whole extent into each copy (a mountain, a crater). Cut out \
                         takes each copy from a random place in it at its real scale (a Rocky floor, a texture).",
                    ),
                    ParamDef::choice(
                        "distribution",
                        "Distribution",
                        "random",
                        &[("random", "Random"), ("grid", "Grid")],
                    ),
                    ParamDef::float("jitter", "Jitter", 0.5, 0.0, 1.0)
                        .describe("For Grid: how far copies stray from their grid points (1 = anywhere in their cell)."),
                    ParamDef::float("bury", "Bury", 0.0, 0.0, 1.5).describe(
                        "Sinks each copy by this share of the shape's typical height above its lowest point, so \
                         only its upper part shows. Use about 1 for textured floors such as Rocky, 0 for single \
                         shapes on flat ground.",
                    ),
                    ParamDef::float("fade", "Fade", 0.4, 0.0, 1.0).describe(
                        "Rounds each copy into a soft-edged patch: 0 keeps the square stamp, 1 fades from the \
                         centre out.",
                    ),
                    ParamDef::choice("overlap", "Overlap", "max", &[("max", "Max"), ("add", "Add")])
                        .describe("Where copies overlap: keep the highest, or stack them."),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

/// One copy: centre (m), half width (m), rotation (cos, sin), height factor,
/// and a value 0.1..1 naming it.
#[derive(Clone, Copy, Debug)]
struct Stamp {
    cx: f64,
    cy: f64,
    half: f64,
    cos: f64,
    sin: f64,
    height: f64,
    id: f32,
    /// Cut out: where in the shape (0..1) this copy's centre is taken from.
    su: f64,
    sv: f64,
}

pub struct Settings {
    pub count: u32,
    pub size_min: f64,
    pub size_max: f64,
    pub rot_min: f64,
    pub rot_max: f64,
    pub height_min: f64,
    pub height_max: f64,
    pub proportional: bool,
    pub cutout: bool,
    pub grid: bool,
    pub jitter: f64,
    pub fade: f64,
    pub bury: f64,
    pub add: bool,
    pub seed: u64,
}

/// The copies over a world `size` metres across (origin at 0, 0), thinned by
/// `density` (0..1 at a world position).
fn copies(s: &Settings, world: [f64; 2], density: impl Fn(f64, f64) -> f32) -> Vec<Stamp> {
    let n = s.count.max(1);
    let cols = (n as f64).sqrt().ceil() as u32;
    let (lo, hi) = (s.size_min.min(s.size_max), s.size_min.max(s.size_max));
    let span = world[0].max(world[1]);
    (0..n)
        .filter_map(|k| {
            let mut r = Rng::cell(k as i64, 0, s.seed);
            let (cx, cy) = if s.grid {
                let (i, j) = (k % cols, k / cols);
                let rows = n.div_ceil(cols);
                (
                    world[0] * (i as f64 + 0.5 + s.jitter * (r.next() - 0.5)) / cols as f64,
                    world[1] * (j as f64 + 0.5 + s.jitter * (r.next() - 0.5)) / rows as f64,
                )
            } else {
                (world[0] * r.next(), world[1] * r.next())
            };
            let size = lo + (hi - lo) * r.next();
            let angle = (s.rot_min + (s.rot_max - s.rot_min) * r.next()).to_radians();
            let mut height = s.height_min + (s.height_max - s.height_min) * r.next();
            if s.proportional && !s.cutout {
                height *= size / span;
            }
            // Far enough from the shape's edge that the turned square fits.
            let margin = (0.5 * size * std::f64::consts::SQRT_2 / span).min(0.5);
            let (su, sv) = (margin + (1.0 - 2.0 * margin) * r.next(), margin + (1.0 - 2.0 * margin) * r.next());
            let keep = r.next() < density(cx, cy) as f64;
            let id = 0.1 + 0.9 * ((mix(r.0) >> 11) as f64 / (1u64 << 53) as f64) as f32;
            keep.then_some(Stamp { cx, cy, half: 0.5 * size, cos: angle.cos(), sin: angle.sin(), height, id, su, sv })
        })
        .collect()
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl NodeKind for Bomber {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let shape = ctx.input_grid("shape")?;
        let mask = ctx.input("mask").map(|v| v.grid().clone());
        let s = Settings {
            count: ctx.i64("count").clamp(1, 20_000) as u32,
            size_min: ctx.f64("size_min_m"),
            size_max: ctx.f64("size_max_m"),
            rot_min: ctx.f64("rotation_min_deg"),
            rot_max: ctx.f64("rotation_max_deg"),
            height_min: ctx.f64("height_min"),
            height_max: ctx.f64("height_max"),
            proportional: ctx.bool("proportional"),
            cutout: ctx.choice("stamp") == "cutout",
            grid: ctx.choice("distribution") == "grid",
            jitter: ctx.f64("jitter"),
            fade: ctx.f64("fade"),
            bury: ctx.f64("bury"),
            add: ctx.choice("overlap") == "add",
            seed: ctx.seed,
        };
        let world = ctx.world.size_m;
        let list = copies(&s, world, |x, y| mask.as_ref().map_or(1.0, |m| m.sample_bilinear_m(x, y).clamp(0.0, 1.0)));

        // The stamp: the shape input over its whole extent, from its floor.
        let floor = shape.data.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
        let floor = if floor.is_finite() { floor } else { 0.0 };
        // Bury: measured from the shape's median height above its floor.
        let sunk = if s.bury > 0.0 {
            let mut d: Vec<f32> = shape.data.iter().copied().filter(|v| v.is_finite()).collect();
            let mid = d.len() / 2;
            let median = if d.is_empty() { floor } else { *d.select_nth_unstable_by(mid, f32::total_cmp).1 };
            s.bury * (median - floor) as f64
        } else {
            0.0
        };
        let whole = shape.spec.whole();
        let stamp = |u: f64, v: f64| -> f64 {
            let x = whole.origin_m[0] + u * whole.extent_m[0];
            let y = whole.origin_m[1] + v * whole.extent_m[1];
            (shape.sample_bilinear_m(x, y) - floor).max(0.0) as f64
        };

        let spec = ctx.spec;
        let w = spec.width as usize;
        let mut height = vec![0.0f32; spec.len()];
        let mut ids = vec![0.0f32; spec.len()];
        // Copies reach at most half √2 × their size from their centre.
        let reach: Vec<f64> = list.iter().map(|c| c.half * std::f64::consts::SQRT_2).collect();
        height.par_chunks_mut(w).zip(ids.par_chunks_mut(w)).enumerate().for_each(|(j, (hrow, irow))| {
            let y = spec.y_m(j as u32);
            let near: Vec<usize> = (0..list.len()).filter(|&k| (list[k].cy - y).abs() <= reach[k]).collect();
            if near.is_empty() {
                return;
            }
            for (i, (h, id)) in hrow.iter_mut().zip(irow.iter_mut()).enumerate() {
                let x = spec.x_m(i as u32);
                let mut best = 0.0f64;
                for &k in &near {
                    let c = &list[k];
                    if (c.cx - x).abs() > reach[k] {
                        continue;
                    }
                    // Into the copy's frame, -1..1 across.
                    let (dx, dy) = ((x - c.cx) / c.half, (y - c.cy) / c.half);
                    let (a, b) = (c.cos * dx + c.sin * dy, -c.sin * dx + c.cos * dy);
                    if a.abs() >= 1.0 || b.abs() >= 1.0 {
                        continue;
                    }
                    let mut v = if s.cutout {
                        // Half the copy's width, as a share of the shape's extent.
                        let (hu, hv) = (c.half / whole.extent_m[0], c.half / whole.extent_m[1]);
                        (stamp(c.su + hu * a, c.sv + hv * b) - sunk).max(0.0) * c.height
                    } else {
                        (stamp(0.5 + 0.5 * a, 0.5 + 0.5 * b) - sunk).max(0.0) * c.height
                    };
                    if s.fade > 0.0 {
                        let r = (a * a + b * b).sqrt();
                        v *= 1.0 - smoothstep(1.0 - s.fade, 1.0, r);
                    }
                    if v <= 0.0 {
                        continue;
                    }
                    if s.add {
                        best += v;
                        *id = c.id;
                    } else if v > best {
                        best = v;
                        *id = c.id;
                    }
                }
                *h = best as f32;
            }
        });
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(Arc::new(Grid { spec, data: height }))),
            ("ids".to_string(), Value::Mask(Arc::new(Grid { spec, data: ids }))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings {
            count: 100,
            size_min: 100.0,
            size_max: 300.0,
            rot_min: 0.0,
            rot_max: 360.0,
            height_min: 0.5,
            height_max: 1.0,
            proportional: true,
            cutout: false,
            grid: false,
            jitter: 0.5,
            fade: 0.4,
            bury: 0.0,
            add: false,
            seed: 4,
        }
    }

    #[test]
    fn copies_depend_only_on_the_seed_and_land_in_the_world() {
        let a = copies(&settings(), [4096.0, 4096.0], |_, _| 1.0);
        let b = copies(&settings(), [4096.0, 4096.0], |_, _| 1.0);
        assert_eq!(a.len(), 100);
        assert!(a.iter().zip(&b).all(|(x, y)| x.cx == y.cx && x.half == y.half));
        assert!(a.iter().all(|c| (0.0..=4096.0).contains(&c.cx) && (50.0..=150.0).contains(&c.half)));
        // Proportional: a 300 m copy in a 4096 m world is about 7% as tall.
        assert!(a.iter().all(|c| c.height <= 300.0 / 4096.0 + 1e-9));
    }

    #[test]
    fn mask_thins_copies() {
        let all = copies(&settings(), [4096.0, 4096.0], |_, _| 1.0).len();
        let west = copies(&settings(), [4096.0, 4096.0], |x, _| if x < 2048.0 { 1.0 } else { 0.0 });
        assert!(west.len() < all && west.iter().all(|c| c.cx < 2048.0));
    }

    #[test]
    fn grid_spreads_copies_evenly() {
        let g = copies(&Settings { grid: true, jitter: 0.0, count: 16, ..settings() }, [400.0, 400.0], |_, _| 1.0);
        let xs: Vec<f64> = g.iter().take(4).map(|c| c.cx).collect();
        assert_eq!(xs, vec![50.0, 150.0, 250.0, 350.0]);
    }
}
