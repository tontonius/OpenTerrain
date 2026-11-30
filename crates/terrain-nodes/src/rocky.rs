//! **Rocky** (`surface.rocky`): a shattered rock floor, after Gaea's Rocky.
//!
//! Gaea's Rocky "creates shattered rock floors", always on flat ground (lay
//! it onto a terrain with Insert). Its settings are Style (AA: strong
//! protrusions and more chaos; BA: fewer and milder), Size (of the cracks),
//! Small Rocks, Breakage, Roughness, Jitter, Clusters (Off, Large, Small,
//! Shattered) and Seed. Gaea documents no method; this one is ours:
//!
//! - The ground is cracked into plates: Voronoi cells about Size across,
//!   their points moved off a grid by Jitter. Each plate is a slab with its
//!   own height and tilt, so neighbours meet in steps and ledges, and a
//!   V-shaped crack runs along every edge.
//! - Breakage shatters patches of plates into fragments a third the size,
//!   which sit lower, like rubble where the rock has broken up.
//! - Small Rocks scatters loose rocks (Rock Noise's angular blocks) that show
//!   in the cracks and among the fragments.
//! - Roughness bends the cracks and plates with smooth noise and adds fine
//!   bumps to their faces.
//! - Clusters raises groups of plates and lowers (and breaks) the ground
//!   between them: in large or small groups, or in sharp-edged shattered
//!   blocks.
//!
//! Gaea's Erosion option is not implemented; run an erosion node after it.
//! Every sample is a function of world position only, so the floor is the
//! same at any resolution and tiles without seams.

use std::sync::Arc;

use rayon::prelude::*;
use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};
use terrain_field::noise::{Basis, cellular, fbm};

use crate::rocks::{RockField, Rng, Style as RockStyle, mix};

/// How chaotic the plates are (Gaea's Style AA and BA), in units of the
/// floor's height scale.
#[derive(Clone, Copy)]
struct Style {
    /// Spread of plate heights.
    offset: f64,
    /// Largest tilt of a plate, in height per plate width.
    tilt: f64,
    /// Depth of the cracks.
    crack_depth: f64,
    /// Width of the cracks, in plate widths.
    crack_width: f64,
}

const AA: Style = Style { offset: 0.9, tilt: 0.5, crack_depth: 0.8, crack_width: 0.2 };
const BA: Style = Style { offset: 0.35, tilt: 0.2, crack_depth: 0.5, crack_width: 0.14 };

#[derive(Clone, Copy, PartialEq, Eq)]
enum Clusters {
    Off,
    Large,
    Small,
    Shattered,
}

struct Floor {
    /// Plate width (crack spacing), in metres.
    size: f64,
    /// Height scale, in metres.
    height: f64,
    style: Style,
    small_rocks: f64,
    breakage: f64,
    roughness: f64,
    /// Voronoi jitter, 0.5 (fairly regular) .. 1 (random).
    jitter: f64,
    clusters: Clusters,
    seed: u64,
    rocks: RockField,
}

/// The plate at lattice position (u, v): its id, its point, and the distance
/// to its nearest edge (all in lattice units).
struct Plate {
    id: u64,
    px: f64,
    py: f64,
    edge: f64,
}

fn plate(u: f64, v: f64, seed: u64, jitter: f64) -> Plate {
    let (ix, iy) = (u.floor() as i64, v.floor() as i64);
    let mut pts = [(0.0f64, 0.0f64, 0u64); 25];
    let mut k = 0;
    for dy in -2..=2 {
        for dx in -2..=2 {
            let (cx, cy) = (ix + dx, iy + dy);
            let mut r = Rng::cell(cx, cy, seed);
            let id = mix(r.0);
            let px = cx as f64 + 0.5 + jitter * (r.next() - 0.5);
            let py = cy as f64 + 0.5 + jitter * (r.next() - 0.5);
            pts[k] = (px, py, id);
            k += 1;
        }
    }
    let d2 = |p: &(f64, f64, u64)| (p.0 - u).powi(2) + (p.1 - v).powi(2);
    let nearest = pts
        .iter()
        .min_by(|a, b| d2(a).total_cmp(&d2(b)))
        .copied()
        .unwrap_or((0.0, 0.0, 0));
    let dn = d2(&nearest);
    // Distance to the bisector with each other point; the nearest is the edge.
    let edge = pts
        .iter()
        .filter(|p| p.2 != nearest.2)
        .map(|p| {
            let sep = ((p.0 - nearest.0).powi(2) + (p.1 - nearest.1).powi(2)).sqrt().max(1e-9);
            (d2(p) - dn) / (2.0 * sep)
        })
        .fold(f64::MAX, f64::min);
    Plate { id: nearest.2, px: nearest.0, py: nearest.1, edge }
}

/// Height of a plate surface at (u, v), in height units, without its crack;
/// the crack's depth there; and the plate's id.
fn slab(u: f64, v: f64, seed: u64, jitter: f64, style: Style) -> (f64, f64, u64) {
    let p = plate(u, v, seed, jitter);
    let mut r = Rng(p.id);
    let offset = style.offset * r.next();
    let (tx, ty) = (style.tilt * 2.0 * (r.next() - 0.5), style.tilt * 2.0 * (r.next() - 0.5));
    let (du, dv) = (u - p.px, v - p.py);
    // The top: a tilted plane, cut by two steeper planes facing random ways
    // (the lowest wins), so faces meet in sharp creases like broken rock.
    let mut top = offset + tx * du + ty * dv;
    for _ in 0..2 {
        let a = r.next() * std::f64::consts::TAU;
        let steep = style.tilt * (1.5 + 2.0 * r.next());
        let lift = 0.05 + 0.3 * r.next();
        top = top.min(offset + lift - steep * (a.cos() * du + a.sin() * dv));
    }
    // A facet bevels the chunk; it doesn't cut through it.
    let top = top.max(offset - 0.5);
    // Each plate is a chunk: its sides fall away towards its edges, gently
    // at first and steeply at the crack, like a broken block.
    let t = (1.0 - p.edge / style.crack_width).max(0.0);
    let crack = style.crack_depth * t.powf(1.6);
    (top, crack, p.id)
}

fn smoothstep(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Floor {
    /// Height in metres, how much of a crack the point is in (0..1), and a
    /// value 0.1..1 naming the plate or fragment there.
    fn sample(&self, x: f64, y: f64) -> (f64, f32, f32) {
        let s = self.style;
        let seed = |i: u64| terrain_core::seed::derive(self.seed, i);
        let (mut u, mut v) = (x / self.size, y / self.size);

        // Roughness: bend the cracks and plates.
        if self.roughness > 0.0 {
            let w = 0.35 * self.roughness;
            let (du, dv) = (
                fbm(Basis::Simplex, 0.6 * u, 0.6 * v, seed(1), 3, 2.0, 0.5),
                fbm(Basis::Simplex, 0.6 * u + 31.7, 0.6 * v - 17.3, seed(2), 3, 2.0, 0.5),
            );
            u += w * du;
            v += w * dv;
        }

        // Clusters: raised groups of plates, broken ground between them.
        let cluster = match self.clusters {
            Clusters::Off => 0.5,
            Clusters::Large => 0.5 + 0.5 * fbm(Basis::Simplex, u / 7.0, v / 7.0, seed(3), 3, 2.0, 0.5),
            Clusters::Small => 0.5 + 0.5 * fbm(Basis::Simplex, u / 2.5, v / 2.5, seed(3), 3, 2.0, 0.5),
            Clusters::Shattered => cellular(u / 4.0, v / 4.0, seed(3), 1.0).cell_value,
        };
        let cluster = smoothstep(0.25, 0.75, cluster);

        // Intact plates, each broken into a few smaller chunks on top. In
        // places the plates are twice as large, with fewer chunks: big slabs
        // among the rubble.
        let big = smoothstep(0.5, 0.65, 0.5 + 0.5 * fbm(Basis::Simplex, u / 3.0, v / 3.0, seed(9), 2, 2.0, 0.5));
        let (top, crack, id) = if big > 0.5 {
            let (t, c, i) = slab(0.5 * u, 0.5 * v, seed(10), self.jitter, s);
            (2.0 * t, 2.0 * c, i)
        } else {
            slab(u, v, seed(4), self.jitter, s)
        };
        let (ctop, ccrack, _) = slab(2.3 * u, 2.3 * v, seed(8), 1.0, s);
        let mut h = top - crack + (0.4 - 0.3 * big) * (ctop - ccrack);
        // Gentle swells of the whole floor.
        h += 0.8 * fbm(Basis::Simplex, u / 6.0, v / 6.0, seed(11), 3, 2.0, 0.5);
        let mut in_crack = crack / s.crack_depth;
        let mut name = id;

        // Breakage: patches of the floor shattered into smaller, lower fragments.
        let breakage = (self.breakage + 0.6 * (0.5 - cluster) * f64::from(self.clusters != Clusters::Off)).clamp(0.0, 1.0);
        if breakage > 0.0 {
            let n = 0.5 + 0.5 * fbm(Basis::Simplex, u / 2.2, v / 2.2, seed(5), 3, 2.0, 0.5);
            let t = 1.0 - 0.9 * breakage;
            let broken = smoothstep(t - 0.08, t + 0.08, n);
            if broken > 0.0 {
                let (ftop, fcrack, fid) = slab(3.0 * u, 3.0 * v, seed(6), 1.0, s);
                let fragments = 0.55 * top + (ftop - fcrack) / 3.0;
                h += broken * (fragments - h);
                in_crack += broken * (fcrack / s.crack_depth - in_crack);
                if broken > 0.5 {
                    name = fid;
                }
            }
        }

        h += 0.9 * (cluster - 0.5);

        // Fine fractures on the faces: a third, much smaller scale of
        // chunks, and a little noise.
        if self.roughness > 0.0 {
            let (ftop, fcrack, _) = slab(5.5 * u, 5.5 * v, seed(12), 1.0, s);
            // Big slabs keep smoother faces.
            let fine = 0.22 * (1.0 - 0.75 * big);
            h += self.roughness * (fine * (ftop - fcrack) + 0.02 * fbm(Basis::Simplex, 9.0 * u, 9.0 * v, seed(7), 2, 2.0, 0.5));
        }

        // Lift so the deepest cracks (doubled under big slabs, and in the
        // troughs of the swells) sit at about 0 m.
        let lift = 2.0 * s.crack_depth + 1.0;
        let mut metres = (h + lift) * self.height;

        // Small rocks: loose blocks resting at the bottom of the cracks.
        if self.small_rocks > 0.0 {
            let (rock, rid) = self.rocks.sample(x, y);
            let floor = (top - s.crack_depth + 0.9 * (cluster - 0.5) + lift) * self.height;
            if rock > 0.0 && floor + rock > metres {
                metres = floor + rock;
                in_crack = 0.0;
                name = mix(rid.to_bits() as u64);
            }
        }

        let label = 0.1 + 0.9 * ((mix(name) >> 11) as f64 / (1u64 << 53) as f64);
        (metres, in_crack.clamp(0.0, 1.0) as f32, label as f32)
    }
}

pub struct Rocky {
    schema: NodeSchema,
}

impl Default for Rocky {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "surface.rocky".into(),
                type_version: 1,
                label: "Rocky".into(),
                category: "Surface".into(),
                description: "A shattered rock floor on flat ground: plates of rock at different heights and tilts, \
                              split by cracks, broken into rubble in places, with loose rocks in the gaps. Lay it \
                              onto a terrain with Insert. Cracks and Plates are masks for colouring."
                    .into(),
                inputs: vec![],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("cracks", "Cracks", PortType::Mask),
                    PortDef::new("plates", "Plates", PortType::Mask),
                ],
                params: vec![
                    ParamDef::choice(
                        "style",
                        "Style",
                        "aa",
                        &[
                            ("aa", "AA: strong protrusions, more chaos"),
                            ("ba", "BA: fewer protrusions, milder"),
                        ],
                    ),
                    ParamDef::metres("size_m", "Size", 40.0, 1.0, 100_000.0)
                        .describe("Width of the rock plates (the spacing of the cracks), in metres."),
                    ParamDef::float("height_ratio", "Height", 0.35, 0.01, 2.0)
                        .describe(
                            "Height scale of the floor, as a share of Size. Most of the floor spans about twice \
                             this; from the deepest cracks to the highest slabs about five times.",
                        ),
                    ParamDef::float("small_rocks", "Small Rocks", 0.5, 0.0, 1.0)
                        .describe("How many loose rocks lie in the cracks and among the rubble."),
                    ParamDef::float("breakage", "Breakage", 0.5, 0.0, 1.0)
                        .describe("How much of the floor is shattered into smaller fragments."),
                    ParamDef::float("roughness", "Roughness", 0.5, 0.0, 1.0)
                        .describe("Bends the cracks and plates and roughens their faces."),
                    ParamDef::float("jitter", "Jitter", 0.5, 0.0, 1.0)
                        .describe("How irregular the plates are: 0 lays them out on a loose grid, 1 at random."),
                    ParamDef::choice(
                        "clusters",
                        "Clusters",
                        "off",
                        &[
                            ("off", "Off"),
                            ("large", "Large"),
                            ("small", "Small"),
                            ("shattered", "Shattered"),
                        ],
                    )
                    .describe("Raise groups of plates, with lower, broken ground between them."),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Rocky {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let size = ctx.f64("size_m");
        let style = if ctx.choice("style") == "ba" { BA } else { AA };
        let small = ctx.f64("small_rocks");
        let floor = Floor {
            size,
            height: size * ctx.f64("height_ratio"),
            style,
            small_rocks: small,
            breakage: ctx.f64("breakage"),
            roughness: ctx.f64("roughness"),
            jitter: 0.5 + 0.5 * ctx.f64("jitter"),
            clusters: match ctx.choice("clusters").as_str() {
                "large" => Clusters::Large,
                "small" => Clusters::Small,
                "shattered" => Clusters::Shattered,
                _ => Clusters::Off,
            },
            seed: ctx.seed,
            rocks: RockField {
                size: 0.35 * size,
                octaves: 2,
                variety: 0.7,
                coverage: 0.85 * small,
                height_ratio: 0.45 * ctx.f64("height_ratio") / 0.25,
                style: RockStyle::Angular,
                seed: terrain_core::seed::derive(ctx.seed, 50),
            },
        };
        let s = ctx.spec;
        let w = s.width as usize;
        let mut all = vec![(0.0f32, 0.0f32, 0.0f32); s.len()];
        all.par_chunks_mut(w).enumerate().for_each(|(j, row)| {
            let y = s.y_m(j as u32);
            for (i, v) in row.iter_mut().enumerate() {
                let (h, c, id) = floor.sample(s.x_m(i as u32), y);
                *v = (h as f32, c, id);
            }
        });
        let grid = |f: fn(&(f32, f32, f32)) -> f32| Arc::new(Grid::from_fn_indexed(s, |i, _, _| f(&all[i])));
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(grid(|t| t.0))),
            ("cracks".to_string(), Value::Mask(grid(|t| t.1))),
            ("plates".to_string(), Value::Mask(grid(|t| t.2))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor(style: Style) -> Floor {
        Floor {
            size: 40.0,
            height: 10.0,
            style,
            small_rocks: 0.5,
            breakage: 0.5,
            roughness: 0.5,
            jitter: 0.75,
            clusters: Clusters::Off,
            seed: 3,
            rocks: RockField {
                size: 14.0,
                octaves: 2,
                variety: 0.7,
                coverage: 0.4,
                height_ratio: 0.45,
                style: RockStyle::Angular,
                seed: 9,
            },
        }
    }

    #[test]
    fn cracks_run_between_plates() {
        let f = floor(AA);
        let mut cracked = 0;
        let n = 200;
        for j in 0..n {
            for i in 0..n {
                let (_, c, _) = f.sample(i as f64 * 2.0, j as f64 * 2.0);
                if c > 0.5 {
                    cracked += 1;
                }
            }
        }
        let share = cracked as f64 / (n * n) as f64;
        assert!((0.02..0.4).contains(&share), "crack share {share}");
    }

    #[test]
    fn heights_stay_in_a_sensible_range() {
        for style in [AA, BA] {
            let f = floor(style);
            let (mut lo, mut hi) = (f64::MAX, f64::MIN);
            for j in 0..100 {
                for i in 0..100 {
                    let (h, _, _) = f.sample(i as f64 * 3.0, j as f64 * 3.0);
                    assert!(h.is_finite());
                    lo = lo.min(h);
                    hi = hi.max(h);
                }
            }
            // About four times the height scale (10 m here) from the deepest
            // crack to the highest slab, starting near 0 m.
            assert!(lo > -10.0 && hi < 60.0 && hi - lo > 5.0, "{lo}..{hi}");
        }
    }

    #[test]
    fn aa_is_rougher_than_ba() {
        let spread = |style| {
            let f = floor(style);
            let hs: Vec<f64> = (0..10_000).map(|i| f.sample((i % 100) as f64 * 3.0, (i / 100) as f64 * 3.0).0).collect();
            let m = hs.iter().sum::<f64>() / hs.len() as f64;
            (hs.iter().map(|h| (h - m).powi(2)).sum::<f64>() / hs.len() as f64).sqrt()
        };
        assert!(spread(AA) > spread(BA));
    }
}
