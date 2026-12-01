//! Aperture (`adjust.aperture`): grows or shrinks every feature of the
//! terrain by a kernel shape (greyscale morphology).
//!
//! Expand takes the highest point within the kernel around each sample, so
//! peaks and ridges swell into flat-topped plateaus shaped like the kernel
//! (a disk, a square, an octagon…), the way out-of-focus highlights become
//! disks in a camera. Contract takes the lowest point, so valleys widen and
//! peaks shrink. Fill gaps (expand, then contract) fills valleys and gaps
//! narrower than the kernel and leaves the rest; Trim peaks (contract, then
//! expand) removes peaks and ridges narrower than the kernel.
//!
//! Radius is in metres and the work is split over Passes, each with a kernel
//! of Radius / Passes. For convex kernels the passes add up to one kernel of
//! the full radius; Ring (which is not convex) and Random kernels make each
//! pass count, giving stepped, irregular shapes.
//!
//! Each kernel is a set of row spans, and each pass costs one sliding
//! minimum or maximum per distinct span width plus one read per span, so a
//! disk of radius R cells costs about 2R operations per sample.

use std::collections::VecDeque;

use rayon::prelude::*;
use terrain_core::error::{CoreError, Result};
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType};

use crate::common::{heightfield_out, lerp, strength_param};

/// Kernel shapes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernel {
    Disk,
    Square,
    Diamond,
    Octagon,
    Cross,
    Ring,
}

impl Kernel {
    const ALL: [Kernel; 6] = [Self::Disk, Self::Square, Self::Diamond, Self::Octagon, Self::Cross, Self::Ring];

    fn from_key(key: &str) -> Self {
        match key {
            "square" => Self::Square,
            "diamond" => Self::Diamond,
            "octagon" => Self::Octagon,
            "cross" => Self::Cross,
            "ring" => Self::Ring,
            _ => Self::Disk,
        }
    }

    /// Row spans `(dy, x_lo, x_hi)` covering the kernel of radius `r` cells.
    /// Every kernel holds the centre, so Expand never lowers a sample and
    /// Contract never raises one.
    pub fn spans(self, r: f64) -> Vec<(i32, i32, i32)> {
        let ri = r.floor() as i32;
        let mut spans = Vec::new();
        for dy in -ri..=ri {
            let d = dy.abs() as f64;
            let disk = || (r * r - d * d).max(0.0).sqrt().floor() as i32;
            match self {
                Self::Disk => spans.push((dy, -disk(), disk())),
                Self::Square => spans.push((dy, -ri, ri)),
                Self::Diamond => spans.push((dy, -(ri - dy.abs()), ri - dy.abs())),
                Self::Octagon => {
                    let a = ri.min((r * std::f64::consts::SQRT_2 - d).floor() as i32);
                    spans.push((dy, -a, a));
                }
                Self::Cross => {
                    let a = if dy == 0 { ri } else { 0 };
                    spans.push((dy, -a, a));
                }
                Self::Ring => {
                    // A band about a quarter of the radius (at least a cell) wide.
                    let outer = disk();
                    let inner_r = r - (0.25 * r).max(1.0);
                    if d < inner_r {
                        let inner = (inner_r * inner_r - d * d).sqrt().ceil() as i32;
                        if inner <= outer {
                            spans.push((dy, -outer, -inner));
                            spans.push((dy, inner, outer));
                        }
                    } else {
                        spans.push((dy, -outer, outer));
                    }
                }
            }
        }
        if self == Self::Ring {
            spans.push((0, 0, 0));
        }
        spans
    }
}

/// Highest (`max`) or lowest sample within `spans` of each sample, with the
/// grid's edges extended outwards.
pub fn morph(grid: &Grid, spans: &[(i32, i32, i32)], max: bool) -> Grid {
    let (w, h) = (grid.spec.width as usize, grid.spec.height as usize);
    let pad = spans.iter().map(|&(_, lo, hi)| lo.abs().max(hi.abs())).max().unwrap_or(0) as usize;
    let better = |a: f32, b: f32| if max { a >= b } else { a <= b };
    let mut out = vec![if max { f32::NEG_INFINITY } else { f32::INFINITY }; w * h];
    let mut widths: Vec<usize> = spans.iter().map(|&(_, lo, hi)| (hi - lo + 1) as usize).collect();
    widths.sort_unstable();
    widths.dedup();
    let len = w + 2 * pad;
    for width in widths {
        // Sliding extremum of each edge-padded row: entry s covers padded
        // samples s .. s + width.
        let n = len + 1 - width;
        let mut slid = vec![0.0f32; h * n];
        slid.par_chunks_mut(n).enumerate().for_each(|(j, dst)| {
            let row = &grid.data[j * w..(j + 1) * w];
            let at = |k: usize| row[k.saturating_sub(pad).min(w - 1)];
            let mut q: VecDeque<usize> = VecDeque::new();
            for k in 0..len {
                while q.back().is_some_and(|&b| better(at(k), at(b))) {
                    q.pop_back();
                }
                q.push_back(k);
                if q[0] + width <= k {
                    q.pop_front();
                }
                if k + 1 >= width {
                    dst[k + 1 - width] = at(q[0]);
                }
            }
        });
        let ours: Vec<_> = spans.iter().filter(|&&(_, lo, hi)| (hi - lo + 1) as usize == width).collect();
        out.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            for &&(dy, lo, _) in &ours {
                let src = (j as i64 + dy as i64).clamp(0, h as i64 - 1) as usize;
                let s = &slid[src * n..(src + 1) * n];
                for (i, v) in row.iter_mut().enumerate() {
                    let c = s[(i as i64 + lo as i64 + pad as i64) as usize];
                    if better(c, *v) {
                        *v = c;
                    }
                }
            }
        });
    }
    Grid { spec: grid.spec, data: out }
}

/// What the passes do.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    Expand,
    Contract,
    Fill,
    Trim,
}

pub struct Aperture {
    schema: NodeSchema,
}

impl Default for Aperture {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "adjust.aperture".into(),
                type_version: 1,
                label: "Aperture".into(),
                category: "Adjust".into(),
                description: "Grows or shrinks every feature by a kernel shape: peaks swell into flat-topped \
                              disks, squares or octagons, or valleys widen. Fill gaps and Trim peaks remove \
                              valleys or peaks narrower than the kernel."
                    .into(),
                inputs: vec![PortDef::new("in", "In", PortType::Heightfield)],
                outputs: vec![PortDef::new("out", "Out", PortType::Heightfield)],
                params: vec![
                    ParamDef::choice(
                        "method",
                        "Method",
                        "expand",
                        &[
                            ("expand", "Expand: peaks and ridges grow"),
                            ("contract", "Contract: valleys and hollows grow"),
                            ("fill", "Fill gaps: fill valleys narrower than the kernel"),
                            ("trim", "Trim peaks: remove peaks narrower than the kernel"),
                        ],
                    )
                    .describe("Whether features grow or shrink."),
                    ParamDef::metres("radius_m", "Radius", 60.0, 0.0, 10_000.0)
                        .describe("How far features grow or shrink, in metres (all passes together)."),
                    ParamDef::int("passes", "Passes", 1, 1, 16).describe(
                        "Splits the radius over this many passes. It only changes the result for Ring and \
                         Random kernels, where each pass adds a step.",
                    ),
                    ParamDef::choice(
                        "kernel",
                        "Kernel",
                        "disk",
                        &[
                            ("disk", "Disk: round"),
                            ("square", "Square"),
                            ("diamond", "Diamond: a square turned 45°"),
                            ("octagon", "Octagon"),
                            ("cross", "Cross: grows only along X and Y"),
                            ("ring", "Ring: stepped, terrace-like rims"),
                        ],
                    )
                    .describe("The shape features grow or shrink by."),
                    ParamDef::bool("random", "Random kernels", false)
                        .describe("Each pass uses a randomly chosen kernel instead of Kernel."),
                    strength_param(),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

fn method(ctx: &EvalContext) -> Method {
    match ctx.choice("method").as_str() {
        "contract" => Method::Contract,
        "fill" => Method::Fill,
        "trim" => Method::Trim,
        _ => Method::Expand,
    }
}

impl NodeKind for Aperture {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        // A square kernel reaches √2 times its radius; Fill and Trim run twice.
        let twice = matches!(method(ctx), Method::Fill | Method::Trim);
        let r = ctx.f64("radius_m") * std::f64::consts::SQRT_2 * if twice { 2.0 } else { 1.0 };
        terrain_core::Reach::Local(r + crate::common::cell_m(ctx))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let input = ctx.input_grid("in")?;
        let passes = ctx.i64("passes").max(1) as u64;
        let cell = crate::common::cell_m(ctx).max(1e-9);
        let r = ctx.f64("radius_m") / passes as f64 / cell;
        let chosen = Kernel::from_key(&ctx.choice("kernel"));
        let random = ctx.bool("random");
        let kernel = |pass: u64| {
            if random {
                let pick = terrain_core::seed::derive(ctx.seed, pass) % Kernel::ALL.len() as u64;
                Kernel::ALL[pick as usize]
            } else {
                chosen
            }
        };
        let run = |grid: &Grid, max: bool| -> Result<Grid> {
            let mut g = grid.clone();
            for pass in 0..passes {
                if ctx.is_cancelled() {
                    return Err(CoreError::Cancelled);
                }
                g = morph(&g, &kernel(pass).spans(r), max);
            }
            Ok(g)
        };
        let effect = match method(ctx) {
            Method::Expand => run(input, true)?,
            Method::Contract => run(input, false)?,
            Method::Fill => run(&run(input, true)?, false)?,
            Method::Trim => run(&run(input, false)?, true)?,
        };
        let strength = ctx.field("strength");
        let out = effect.map_indexed(|i, v| lerp(input.data[i], v, strength.at(i)));
        heightfield_out(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use terrain_core::GridSpec;

    fn grid(w: u32, f: impl Fn(u32, u32) -> f32) -> Grid {
        let spec = GridSpec::new(w, w, [0.0, 0.0], [w as f64 - 1.0, w as f64 - 1.0]);
        let mut g = Grid::filled(spec, 0.0);
        for j in 0..w {
            for i in 0..w {
                g.data[(j * w + i) as usize] = f(i, j);
            }
        }
        g
    }

    /// The obvious, slow version of `morph`.
    fn brute(g: &Grid, spans: &[(i32, i32, i32)], max: bool) -> Grid {
        let w = g.spec.width as i32;
        let mut out = g.clone();
        for j in 0..w {
            for i in 0..w {
                let mut best = if max { f32::NEG_INFINITY } else { f32::INFINITY };
                for &(dy, lo, hi) in spans {
                    for dx in lo..=hi {
                        let v = g.get((i + dx).clamp(0, w - 1) as u32, (j + dy).clamp(0, w - 1) as u32);
                        best = if max { best.max(v) } else { best.min(v) };
                    }
                }
                out.data[(j * w + i) as usize] = best;
            }
        }
        out
    }

    #[test]
    fn morph_matches_the_brute_force_version_for_every_kernel() {
        let g = grid(37, |i, j| ((i * 7919 + j * 104_729) % 97) as f32);
        for k in Kernel::ALL {
            for r in [0.4, 1.0, 2.5, 6.3] {
                for max in [true, false] {
                    let spans = k.spans(r);
                    assert_eq!(morph(&g, &spans, max).data, brute(&g, &spans, max).data, "{k:?} r {r} max {max}");
                }
            }
        }
    }

    #[test]
    fn expand_turns_a_peak_into_a_disk() {
        let g = grid(41, |i, j| if (i, j) == (20, 20) { 1.0 } else { 0.0 });
        let out = morph(&g, &Kernel::Disk.spans(8.0), true);
        assert_eq!(out.get(28, 20), 1.0);
        assert_eq!(out.get(26, 26), 0.0); // √72 ≈ 8.5 > 8
        assert_eq!(out.get(25, 25), 1.0);
        assert_eq!(out.data.iter().filter(|&&v| v == 1.0).count(), Kernel::Disk.spans(8.0).iter().map(|s| (s.2 - s.1 + 1) as usize).sum::<usize>());
    }
}
