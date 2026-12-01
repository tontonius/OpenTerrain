//! Line Noise (`noise.lines`): parallel lines, each at its own random height.
//!
//! The lines run along Direction. Across them the ground is divided into
//! bands of jittered width (like the layers in [`crate::stratify`]), and each
//! band takes a height drawn from the chosen distribution, so the result is
//! fins and grooves of varied depth. Rounding turns flat bands into rounded
//! ridges with a groove at every edge. Warp bends the lines. Added onto rock
//! (Combine), it gives faces a fluted, streaked look.
//!
//! Lines can be much thinner than a preview cell, so each sample is the
//! average of the line profile over the cell (a box filter across the
//! lines): a coarse preview shows the mean of the lines instead of aliasing
//! into moiré.

use terrain_core::error::Result;
use terrain_core::{EvalContext, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType};

use crate::common::{angle_param, direction, heightfield_out};
use crate::noise::basis::{Basis, fbm};

/// How line heights are spread.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Spread {
    /// Every height equally likely.
    Random,
    /// Mostly high lines with fewer, deeper dips.
    Gaussian,
    /// Almost all lines high, with a few sharp, deep grooves.
    Impulse,
    /// Almost even, with many shallow dips.
    Uniform,
}

impl Spread {
    fn from_key(key: &str) -> Self {
        match key {
            "gaussian" => Self::Gaussian,
            "impulse" => Self::Impulse,
            "uniform" => Self::Uniform,
            _ => Self::Random,
        }
    }

    /// Height 0..1 of a line, from two independent uniform values 0..1.
    fn height(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Random => a,
            Self::Gaussian => {
                // |N(0, 1)| by Box-Muller, a third of it below the top.
                let n = (-2.0 * (1.0 - a).ln()).sqrt() * (std::f64::consts::TAU * b).cos();
                (1.0 - n.abs() / 3.0).clamp(0.0, 1.0)
            }
            Self::Impulse => {
                if a < 0.12 {
                    0.3 * b
                } else {
                    1.0
                }
            }
            Self::Uniform => 1.0 - 0.25 * a * a,
        }
    }
}

/// A random value 0..1 for an integer and seed.
fn hash01(i: i64, seed: u64) -> f64 {
    (terrain_core::seed::derive(seed, i as u64) >> 11) as f64 / (1u64 << 53) as f64
}

/// The line pattern across the lines, in units of the mean line width.
pub struct Lines {
    /// Width variation 0 (all equal) .. 1 (0.1 to 1.9 times the mean).
    pub variation: f64,
    /// 0 = flat bands, 1 = each line a rounded ridge with a groove at its edges.
    pub rounding: f64,
    pub spread: Spread,
    pub seed: u64,
}

impl Lines {
    /// Lower edge of line `j`.
    fn boundary(&self, j: i64) -> f64 {
        j as f64 + self.variation * 0.45 * (2.0 * hash01(j, self.seed) - 1.0)
    }

    /// The line holding phase `p`.
    fn locate(&self, p: f64) -> i64 {
        let f = p.floor() as i64;
        if p < self.boundary(f) {
            f - 1
        } else if p >= self.boundary(f + 1) {
            f + 1
        } else {
            f
        }
    }

    /// Height 0..1 of line `j`.
    fn height(&self, j: i64) -> f64 {
        let s = terrain_core::seed::derive(self.seed, 1);
        self.spread.height(hash01(2 * j, s), hash01(2 * j + 1, s))
    }

    /// Integral of the profile (1 - r) + r sin(πt) over t in [a, b], within one line.
    fn profile_integral(&self, a: f64, b: f64) -> f64 {
        use std::f64::consts::PI;
        let r = self.rounding;
        (1.0 - r) * (b - a) + r * ((PI * a).cos() - (PI * b).cos()) / PI
    }

    /// Mean height 0..1 over phases [p0, p1] (p1 > p0), or the height at p0
    /// when the interval is empty.
    pub fn mean(&self, p0: f64, p1: f64) -> f64 {
        let mut j = self.locate(p0);
        let mut lo = self.boundary(j);
        if p1 <= p0 {
            let hi = self.boundary(j + 1);
            let t = ((p0 - lo) / (hi - lo)).clamp(0.0, 1.0);
            let r = self.rounding;
            return self.height(j) * ((1.0 - r) + r * (std::f64::consts::PI * t).sin());
        }
        let mut sum = 0.0;
        // Safety cap: a footprint over 4096 lines takes the lines seen so far.
        for _ in 0..4096 {
            let hi = self.boundary(j + 1);
            let width = hi - lo;
            let a = ((p0.max(lo) - lo) / width).clamp(0.0, 1.0);
            let b = ((p1.min(hi) - lo) / width).clamp(0.0, 1.0);
            sum += self.height(j) * self.profile_integral(a, b) * width;
            if hi >= p1 {
                return sum / (p1 - p0);
            }
            j += 1;
            lo = hi;
        }
        sum / (lo - p0)
    }
}

pub struct LineNoise {
    schema: NodeSchema,
}

impl Default for LineNoise {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "noise.lines".into(),
                type_version: 1,
                label: "Line Noise".into(),
                category: "Noise".into(),
                description: "Parallel lines, each at its own random height: fins and grooves of varied depth. \
                              Warp bends them; added onto rock (Combine), they flute and streak its faces."
                    .into(),
                inputs: vec![],
                outputs: vec![PortDef::new("out", "Out", PortType::Heightfield)],
                params: vec![
                    ParamDef::choice(
                        "spread",
                        "Type",
                        "random",
                        &[
                            ("random", "Random: every height equally likely"),
                            ("gaussian", "Gaussian: mostly high, fewer dips"),
                            ("impulse", "Impulse: almost flat, a few sharp grooves"),
                            ("uniform", "Uniform: almost flat, many shallow dips"),
                        ],
                    )
                    .describe("How the line heights are spread."),
                    ParamDef::metres("width_m", "Line width", 30.0, 0.5, 10_000.0)
                        .describe("Average width of a line, in metres."),
                    ParamDef::float("width_variation", "Width variation", 0.7, 0.0, 1.0)
                        .describe("0 = all lines equally wide, 1 = from a tenth to nearly twice the average."),
                    ParamDef::float("rounding", "Rounding", 0.5, 0.0, 1.0).describe(
                        "0 = flat bands with steps between them, 1 = each line a rounded fin with a groove \
                         at its edges.",
                    ),
                    angle_param(
                        "direction_deg",
                        "Direction",
                        90.0,
                        "Which way the lines run: 0° along X (east), 90° along Y.",
                    ),
                    ParamDef::metres("warp_m", "Warp", 60.0, 0.0, 10_000.0)
                        .describe("How far the lines are bent sideways, in metres. 0 = straight lines."),
                    ParamDef::metres("warp_size_m", "Warp size", 800.0, 10.0, 100_000.0)
                        .describe("Size of the bends, in metres."),
                    ParamDef::metres("height_m", "Height", 50.0, 0.0, 20_000.0)
                        .describe("Height of the highest lines above Base, in metres.")
                        .drivable(),
                    ParamDef::metres("base_m", "Base", 0.0, -10_000.0, 10_000.0)
                        .describe("Height of the deepest grooves, in metres."),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for LineNoise {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let lines = Lines {
            variation: ctx.f64("width_variation"),
            rounding: ctx.f64("rounding"),
            spread: Spread::from_key(&ctx.choice("spread")),
            seed: ctx.seed,
        };
        let width = ctx.f64("width_m");
        let (dx, dy) = direction(ctx.f64("direction_deg"));
        // Across the lines.
        let (nx, ny) = (-dy, dx);
        let (warp, warp_size) = (ctx.f64("warp_m"), ctx.f64("warp_size_m"));
        let (sx, sy) = (
            terrain_core::seed::derive(ctx.seed, 2),
            terrain_core::seed::derive(ctx.seed, 3),
        );
        // A cell's extent across the lines, in line widths.
        let cell = ctx.spec.cell_size_m();
        let half = 0.5 * (cell[0] * nx.abs() + cell[1] * ny.abs()) / width;
        let height = ctx.field("height_m");
        let base = ctx.f64("base_m");
        let grid = terrain_core::Grid::from_fn_indexed(ctx.spec, |i, x, y| {
            let (mut px, mut py) = (x, y);
            if warp > 0.0 {
                let (u, v) = (x / warp_size, y / warp_size);
                px += warp * fbm(Basis::Simplex, u, v, sx, 3, 2.0, 0.5);
                py += warp * fbm(Basis::Simplex, u, v, sy, 3, 2.0, 0.5);
            }
            let p = (px * nx + py * ny) / width;
            (base + lines.mean(p - half, p + half) * height.at(i) as f64) as f32
        });
        heightfield_out(grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(rounding: f64) -> Lines {
        Lines {
            variation: 0.7,
            rounding,
            spread: Spread::Random,
            seed: 7,
        }
    }

    #[test]
    fn a_wide_footprint_is_the_mean_of_its_parts() {
        let l = lines(0.6);
        let whole = l.mean(0.3, 9.7) * 9.4;
        let parts = l.mean(0.3, 4.1) * 3.8 + l.mean(4.1, 9.7) * 5.6;
        assert!((whole - parts).abs() < 1e-9, "{whole} vs {parts}");
    }

    #[test]
    fn flat_bands_hold_one_height_and_rounded_lines_fall_to_their_edges() {
        let flat = lines(0.0);
        let j = flat.locate(5.5);
        let (lo, hi) = (flat.boundary(j), flat.boundary(j + 1));
        let mid = 0.5 * (lo + hi);
        assert!((flat.mean(lo + 0.01, lo + 0.02) - flat.mean(mid, mid + 0.01)).abs() < 1e-9);
        let round = lines(1.0);
        assert!(round.mean(lo, lo + 1e-4) < 0.01 * round.mean(mid, mid + 1e-4).max(1e-3) + 1e-3);
    }

    #[test]
    fn spreads_have_their_shape() {
        let mean = |s: Spread| {
            let l = Lines { variation: 0.5, rounding: 0.0, spread: s, seed: 3 };
            (0..2000).map(|j| l.height(j)).sum::<f64>() / 2000.0
        };
        assert!((mean(Spread::Random) - 0.5).abs() < 0.05);
        assert!(mean(Spread::Gaussian) > 0.65);
        assert!(mean(Spread::Impulse) > 0.85);
        assert!(mean(Spread::Uniform) > 0.9);
    }
}
