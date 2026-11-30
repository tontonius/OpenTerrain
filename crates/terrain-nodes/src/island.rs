//! **Island** (`terrain.island`): the silhouette of a landmass, as a
//! plateau to build on.
//!
//! After Gaea's Island, which "draws basic shapes from which entire
//! landmasses can be generated": a coarse outline (drawn in Gaea's editor)
//! made irregular by Chaos, at Size, from a Seed. Gaea documents no method;
//! this one is ours:
//!
//! - A silhouette field, positive inside: by default a stretched, turned and
//!   gently warped ellipse from the seed; with the Shape input, that mask
//!   (any outline, e.g. from Polygons or Shape) instead.
//! - Chaos warps the field and adds fractal noise down to fine scales, so the
//!   coast breaks into bays, headlands and, at high values, islets.
//! - Land is where the field is positive, cleaned of slivers and gaps
//!   narrower than about 1% of Size (a morphological opening and closing),
//!   so the coast has no thread-thin fjords or spits.
//! - A flat plateau Height tall, with sheer walls (Edge 0, like Gaea's) or
//!   walls sloping over Edge metres of true distance from the sea.
//!
//! The plateau is a starting point: erode it, raise it with Mountain or
//! noise, or flood it with Sea. Every sample depends on world position only,
//! so the island is the same at any resolution.

use std::sync::Arc;

use rayon::prelude::*;
use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};
use terrain_field::noise::{Basis, fbm};
use terrain_field::ops::distance_to;

/// Radius of the clean-up: slivers and gaps narrower than twice this go.
fn clean_radius(size_m: f64) -> f64 {
    0.006 * size_m
}

/// Remove land narrower than 2 `r` (opening), then fill water narrower than
/// 2 `r` (closing), with distances in metres.
fn clean(spec: terrain_core::GridSpec, land: &[bool], r: f64) -> Vec<bool> {
    let r = r as f32;
    let not = |v: &[bool]| v.iter().map(|b| !b).collect::<Vec<_>>();
    // Opening: erode, then grow back.
    let to_sea = distance_to(spec, &not(land));
    let core: Vec<bool> = to_sea.data.iter().map(|&d| d > r).collect();
    let near_core = distance_to(spec, &core);
    let opened: Vec<bool> = near_core.data.iter().zip(land).map(|(&d, &l)| l && d <= r).collect();
    // Closing: grow, then erode back.
    let to_land = distance_to(spec, &opened);
    let grown: Vec<bool> = to_land.data.iter().map(|&d| d <= r).collect();
    let to_open_sea = distance_to(spec, &not(&grown));
    to_open_sea.data.iter().zip(&opened).map(|(&d, &o)| o || d > r).collect()
}

use crate::rocks::Rng;

pub struct Island {
    schema: NodeSchema,
}

impl Default for Island {
    fn default() -> Self {
        let mut params = vec![
            ParamDef::metres("size_m", "Size", 3000.0, 10.0, 1_000_000.0)
                .describe("Rough width of the island, in metres (of the Shape input's outline, if connected: scale it there)."),
            ParamDef::float("chaos", "Chaos", 0.35, 0.0, 1.0).describe(
                "How ragged the coast is: 0 a smooth outline, higher values bays and headlands, near 1 \
                 a scatter of islets.",
            ),
            ParamDef::metres("height_m", "Height", 200.0, 0.0, 20_000.0).describe("Height of the plateau, in metres."),
            ParamDef::metres("base_m", "Base", 0.0, -10_000.0, 10_000.0)
                .describe("Height of the ground around the island, in metres."),
            ParamDef::metres("edge_m", "Edge", 0.0, 0.0, 100_000.0).describe(
                "Width of the slope from the plateau down to the base, in metres. 0 gives sheer walls, \
                 for erosion or other nodes to shape.",
            ),
        ];
        params.extend(crate::common::position_params());
        params.push(crate::common::seed_param());
        Self {
            schema: NodeSchema {
                type_id: "terrain.island".into(),
                type_version: 1,
                label: "Island".into(),
                category: "Terrain".into(),
                description: "The outline of a landmass as a flat plateau: a blob (or the Shape input's \
                              outline) made ragged by Chaos into bays, headlands and islets. A starting point \
                              to erode, raise or flood with Sea. Mask is white on land."
                    .into(),
                inputs: vec![PortDef::new("shape", "Shape", PortType::Mask).optional()],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("mask", "Mask", PortType::Mask),
                ],
                params,
                gpu: false,
            },
        }
    }
}

/// The silhouette: positive on land, in units of the island's radius.
struct Silhouette<'a> {
    cx: f64,
    cy: f64,
    radius: f64,
    chaos: f64,
    seed: u64,
    /// Ellipse: rotation (cos, sin) and stretch.
    rot: (f64, f64),
    stretch: f64,
    shape: Option<&'a Grid>,
}

impl Silhouette<'_> {
    fn field(&self, x: f64, y: f64) -> f64 {
        let seed = |i| terrain_core::seed::derive(self.seed, i);
        let (u, v) = ((x - self.cx) / self.radius, (y - self.cy) / self.radius);
        // Warp: large bends only; stronger warps fold the noise into threads.
        let warp = 0.22 + 0.15 * self.chaos;
        let (wu, wv) = (
            warp * fbm(Basis::Simplex, 0.8 * u, 0.8 * v, seed(1), 3, 2.0, 0.5),
            warp * fbm(Basis::Simplex, 0.8 * u + 17.3, 0.8 * v - 9.1, seed(2), 3, 2.0, 0.5),
        );
        let (u, v) = (u + wu, v + wv);
        let base = match self.shape {
            // The mask's 0.5 contour is the coast; scaled so a soft edge
            // still reads as about the same steepness as the ellipse.
            Some(m) => {
                let (sx, sy) = (self.cx + u * self.radius, self.cy + v * self.radius);
                2.0 * (m.sample_bilinear_m(sx, sy) as f64 - 0.5)
            }
            None => {
                let (c, s) = self.rot;
                let (a, b) = ((c * u + s * v) / self.stretch, (-s * u + c * v) * self.stretch);
                1.0 - (a * a + b * b).sqrt()
            }
        };
        // Fractal coast: noise from a third of the radius down to fine detail,
        // the large octaves cutting bays and islets, the fine ones the shore.
        // Strongest at the coast, fading inland and out to sea, so the
        // interior stays solid and the sea clear of specks.
        let near_coast = (-(base / (0.25 + 0.5 * self.chaos)).powi(2)).exp();
        base + self.chaos * 1.1 * near_coast * fbm(Basis::Simplex, 2.5 * u, 2.5 * v, seed(3), 6, 2.1, 0.5)
    }
}

impl NodeKind for Island {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    /// The clean-up and the edge look this far around each sample.
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        let r = clean_radius(ctx.f64("size_m"));
        terrain_core::Reach::Local(4.0 * r + ctx.f64("edge_m") + 2.0 * crate::common::cell_m(ctx))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (cx, cy) = crate::common::position(ctx);
        let shape = ctx.input("shape").map(|v| v.grid().clone());
        let mut r = Rng::cell(0, 0, ctx.seed);
        let angle = r.next() * std::f64::consts::PI;
        let island = Silhouette {
            cx,
            cy,
            radius: 0.5 * ctx.f64("size_m"),
            chaos: ctx.f64("chaos"),
            seed: ctx.seed,
            rot: (angle.cos(), angle.sin()),
            stretch: 1.0 + 0.6 * r.next(),
            shape: shape.as_deref(),
        };
        let (height, base, edge) = (ctx.f64("height_m"), ctx.f64("base_m"), ctx.f64("edge_m"));
        let s = ctx.spec;
        let w = s.width as usize;
        let mut field = vec![0.0f64; s.len()];
        field.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let y = s.y_m(j as u32);
            for (i, f) in row.iter_mut().enumerate() {
                *f = island.field(s.x_m(i as u32), y);
            }
        });
        let raw: Vec<bool> = field.iter().map(|&f| f > 0.0).collect();
        let land = clean(s, &raw, clean_radius(ctx.f64("size_m")));
        let shape = if edge > 0.0 {
            let inland = distance_to(s, &land.iter().map(|l| !l).collect::<Vec<_>>());
            inland
                .data
                .iter()
                .map(|&d| {
                    let t = (d as f64 / edge).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                })
                .collect::<Vec<_>>()
        } else {
            land.iter().map(|&l| if l { 1.0 } else { 0.0 }).collect()
        };
        let both: Vec<(f32, f32)> = shape.iter().map(|&t| ((base + height * t) as f32, t as f32)).collect();
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(Arc::new(Grid::from_fn_indexed(s, |i, _, _| both[i].0)))),
            ("mask".to_string(), Value::Mask(Arc::new(Grid::from_fn_indexed(s, |i, _, _| both[i].1)))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn island(chaos: f64) -> Silhouette<'static> {
        Silhouette { cx: 0.0, cy: 0.0, radius: 1000.0, chaos, seed: 7, rot: (1.0, 0.0), stretch: 1.3, shape: None }
    }

    /// Share of a 4 km square around the island that is land.
    fn land_share(s: &Silhouette) -> f64 {
        let n = 200;
        let mut land = 0;
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (-2000.0 + 20.0 * i as f64, -2000.0 + 20.0 * j as f64);
                if s.field(x, y) > 0.0 {
                    land += 1;
                }
            }
        }
        land as f64 / (n * n) as f64
    }

    #[test]
    fn island_is_land_in_the_middle_and_sea_far_away() {
        let s = island(0.35);
        assert!(s.field(0.0, 0.0) > 0.0);
        assert!(s.field(5000.0, 5000.0) < 0.0);
        let share = land_share(&s);
        // About the ellipse's area (π × 1000 × 1000 / 16e6 ≈ 0.2), give or take the coast.
        assert!((0.08..0.4).contains(&share), "{share}");
    }

    #[test]
    fn chaos_makes_the_coast_longer() {
        // Coast length ~ cells whose neighbour differs.
        let coast = |s: &Silhouette| {
            let n = 300;
            let land = |i: usize, j: usize| s.field(-2000.0 + 13.0 * i as f64, -2000.0 + 13.0 * j as f64) > 0.0;
            (0..n - 1).flat_map(|j| (0..n - 1).map(move |i| (i, j))).filter(|&(i, j)| land(i, j) != land(i + 1, j)).count()
        };
        assert!(coast(&island(0.8)) > coast(&island(0.0)));
    }
}
