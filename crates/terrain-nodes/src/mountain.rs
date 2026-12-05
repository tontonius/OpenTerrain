//! Mountain: a single mountain, either a Massif or a Peak with erosion built
//! in, or the Classic version-1 shape (noise only).
//!
//! The built-in erosion is the Multiscale Erosion node's, run lightly: big
//! valleys from the summit and gullies branching off them, while the shape's
//! fine detail survives. Downcutting 0 skips it, and the node is then a cheap
//! per-point generator like the other landforms.

use std::collections::BTreeMap;
use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::ops::smoothstep64;
use terrain_core::seed::derive;
use terrain_core::node::param_port_key;
use terrain_core::{
    EvalContext, Field, Gpu, Grid, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, ParamValue, PortDef,
    PortType, Upsample, Value, WorldPass,
};
use terrain_sim::erosion::multiscale::{self, Settings};

use crate::common::{
    angle_param, direction, height_params, point_wise, position, position_params, seed_param, solved, Progress,
};
use crate::noise::basis::{self, Basis};
use crate::terrain::{fbm_m, roughness_param, terrain_schema};

/// Mask outputs of the built-in erosion (all zero without it).
const MASKS: [(&str, &str); 3] = [("flow", "Flow"), ("wear", "Wear"), ("deposition", "Deposition")];

/// Version-1 parameters whose default changed in version 2, at their old
/// defaults (pinned on migration so old projects keep their look).
const V1_DEFAULTS: [(&str, f64); 1] = [("ridges", 0.6)];

/// A single mountain.
pub struct Mountain {
    schema: NodeSchema,
}

impl Default for Mountain {
    fn default() -> Self {
        const ERODED: &[&str] = &["massif", "peak"];
        let shape = |d: ParamDef| d.in_group("Shape");
        let mut params = vec![ParamDef::choice(
            "style",
            "Style",
            "massif",
            &[
                ("massif", "Massif (broad summit, several peaks)"),
                ("peak", "Peak (one main summit)"),
                ("classic", "Classic (no built-in erosion)"),
            ],
        )];
        params.push(shape(
            ParamDef::metres("radius_m", "Radius", 3500.0, 10.0, 1_000_000.0).scrub_logarithmic()
                .describe("Radius of the mountain's footprint, in metres."),
        ));
        params.extend(height_params(1800.0, 0.0).into_iter().map(shape));
        params.extend([
            shape(ParamDef::choice(
                "classic_style",
                "Profile",
                "alpine",
                &[
                    ("alpine", "Alpine (sharp ridges)"),
                    ("rounded", "Rounded (old, worn hills)"),
                ],
            ))
            .shown_when("style", &["classic"]),
            shape(ParamDef::float("summit_width", "Summit width", 0.35, 0.0, 1.0))
                .describe("Size of the summit area, from a single point to a broad, rough crown.")
                .shown_when("style", ERODED),
            shape(ParamDef::int("peaks", "Peaks", 3, 1, 5))
                .describe("Summits along the crest, with saddles between them.")
                .shown_when("style", &["massif"]),
            shape(ParamDef::float("elongation", "Elongation", 0.3, 0.0, 1.0))
                .describe("Stretches the mountain into a longer massif along Direction.")
                .shown_when("style", ERODED),
            shape(angle_param("direction_deg", "Direction", 30.0, "Direction the mountain is stretched along."))
                .shown_when("style", ERODED),
            shape(
                ParamDef::float("ridges", "Ridges", 0.12, 0.0, 1.0)
                    .describe("How strongly ridges and gullies cut into the flanks before erosion."),
            ),
            shape(roughness_param(0.5)),
            ParamDef::float("downcutting", "Downcutting", 0.5, 0.0, 2.0)
                .describe("How deeply the built-in erosion cuts valleys and gullies. Zero turns it off.")
                .in_group("Erosion")
                .shown_when("style", ERODED),
            ParamDef::metres("detail_m", "Detail size", 4.0, 1.0, 100.0)
                .describe("Finest scale the built-in erosion works at (cell size in metres). Larger is faster.")
                .in_group("Erosion")
                .shown_when("style", ERODED),
        ]);
        params.extend(position_params().into_iter().map(|d| d.in_group("Placement")));
        params.push(seed_param().in_group("Placement"));
        let mut schema = terrain_schema(
            "terrain.mountain",
            "Mountain",
            "A single mountain. Massif and Peak come eroded: valleys from the summit with gullies \
             branching off them. Classic is a plain shape to erode yourself.",
            vec![],
            params,
        );
        schema.type_version = 2;
        schema.gpu = true;
        for (key, label) in MASKS {
            schema.outputs.push(PortDef::new(key, label, PortType::Mask));
        }
        Self { schema }
    }
}

/// Everything the shape needs, read once per evaluation.
struct Shape<'a> {
    centre: (f64, f64),
    radius: f64,
    height: Field<'a>,
    base: f64,
    ridges: f64,
    rough: f64,
    seed: u64,
    kind: Kind,
}

enum Kind {
    Classic { alpine: bool },
    Eroded { summit: f64, stretch: f64, dir: (f64, f64), peaks: Vec<Summit> },
}

/// One cone of the shape: position along and across the stretched axes and
/// radius (in units of the Radius), and relative height.
struct Summit {
    u: f64,
    v: f64,
    w: f64,
    h: f64,
}

/// A deterministic number in 0..1 from a seed.
fn unit(seed: u64) -> f64 {
    (derive(seed, 0x51) >> 11) as f64 / (1u64 << 53) as f64
}

fn eroded(ctx: &EvalContext) -> bool {
    ctx.choice("style") != "classic" && ctx.f64("downcutting") > 0.0
}

impl<'a> Shape<'a> {
    fn new(ctx: &'a EvalContext) -> Self {
        let seed = ctx.seed;
        let style = ctx.choice("style");
        let kind = if style == "classic" {
            Kind::Classic { alpine: ctx.choice("classic_style") == "alpine" }
        } else {
            let peak = style == "peak";
            let n = if peak { 1 } else { ctx.i64("peaks").clamp(1, 5) as usize };
            let summit = ctx.f64("summit_width").clamp(0.0, 1.0) * if peak { 0.4 } else { 1.0 };
            // Full-size cones, one per summit: the highest in the middle, the
            // others ringed around it at random angles, so they make one
            // broad mountain with a many-headed crown (only Elongation makes
            // it long).
            let spread = 0.08 + 0.3 * summit;
            let turn = unit(derive(seed, 99)) * std::f64::consts::TAU;
            let peaks = (0..n)
                .map(|i| {
                    if i == 0 {
                        return Summit { u: 0.0, v: 0.0, w: 1.0, h: 1.0 };
                    }
                    let s = derive(seed, 100 + i as u64);
                    let a = turn + (i as f64 + (unit(s) - 0.5) * 0.5) / (n - 1) as f64 * std::f64::consts::TAU;
                    let d = spread * (0.7 + 0.6 * unit(s ^ 7));
                    let h = 0.7 + 0.2 * unit(s ^ 13);
                    Summit { u: a.cos() * d, v: a.sin() * d, w: 1.0, h }
                })
                .collect();
            Kind::Eroded {
                summit,
                stretch: 1.0 + ctx.f64("elongation").clamp(0.0, 1.0),
                dir: direction(ctx.f64("direction_deg")),
                peaks,
            }
        };
        Self {
            centre: position(ctx),
            radius: ctx.f64("radius_m"),
            height: ctx.field("height_m"),
            base: ctx.f64("base_m"),
            ridges: ctx.f64("ridges"),
            rough: ctx.f64("roughness"),
            seed,
            kind,
        }
    }

    fn grid(&self, spec: GridSpec) -> Grid {
        Grid::from_fn_indexed(spec, |i, x, y| self.at(i, x, y))
    }

    /// Height at world position (x, y), sample `i` (for a driven Height).
    fn at(&self, i: usize, x: f64, y: f64) -> f32 {
        let (seed, radius) = (self.seed, self.radius);
        // An irregular footprint: warp the distance from the centre.
        let wx = fbm_m(x, y, radius * 1.2, derive(seed, 1), 3);
        let wy = fbm_m(x + 1234.5, y, radius * 1.2, derive(seed, 2), 3);
        let (px, py) = (x - self.centre.0 + wx * radius * 0.35, y - self.centre.1 + wy * radius * 0.35);
        let (body, r, octaves) = match &self.kind {
            Kind::Classic { alpine } => {
                let r = (px * px + py * py).sqrt() / radius;
                if r >= 1.0 {
                    return self.base as f32;
                }
                // Concave flanks, rounded or pointed summit.
                let body = if *alpine {
                    (1.0 - r) * (1.0 - r) * (1.0 + r * 0.6)
                } else {
                    let t = 1.0 - r * r;
                    t * t
                };
                (body, r, if *alpine { (5, 7) } else { (3, 4) })
            }
            Kind::Eroded { summit, stretch, dir, peaks } => {
                // Along and across the stretched axis, in radii.
                let u = (px * dir.0 + py * dir.1) / (radius * stretch);
                let v = (-px * dir.1 + py * dir.0) / radius;
                // A smooth union of every summit's cone, so saddles form
                // between them.
                let s = summit * 0.2;
                let norm = (1.0 + s * s).sqrt() - s;
                let mut sum = 0.0;
                for p in peaks {
                    let d = ((u - p.u).powi(2) + (v - p.v).powi(2)).sqrt() / p.w;
                    if d < 1.0 {
                        // Rounded off over the summit width: flat-ish at the
                        // top instead of a point.
                        let re = ((d * d + s * s).sqrt() - s) / norm;
                        sum += (p.h * (1.0 - re) * (1.0 - re) * (1.0 + re * 0.6)).powi(6);
                    }
                }
                if sum <= 0.0 {
                    return self.base as f32;
                }
                let r = (u * u + v * v).sqrt().min(1.0);
                (sum.powf(1.0 / 6.0), r, (5, 7))
            }
        };
        // Ridges run down from the summit: sample ridged noise on a circle
        // that grows slowly with distance, so it changes quickly around the
        // mountain and slowly along each radius (seam-free polar coordinates).
        let len = (px * px + py * py).sqrt().max(1e-9);
        let k = 1.3 + r * 1.1;
        let (qx, qy) = (px / len * k, py / len * k);
        // Few octaves: fine detail in these coordinates becomes thin streaks.
        let radial = basis::ridged(Basis::Perlin, qx + 31.7, qy - 12.9, derive(seed, 3), octaves.0, 2.0, 0.45);
        let random = basis::ridged(
            Basis::Perlin,
            x / (radius * 0.5),
            y / (radius * 0.5),
            derive(seed, 5),
            octaves.1,
            2.0,
            0.5,
        );
        // Near the summit the polar pattern pinches; blend towards plain noise there.
        let rid = random + (radial - random) * smoothstep64(0.0, 0.35, r) * 0.75;
        let carve = self.ridges * (1.0 - r * 0.3);
        let shaped = body * (1.0 - carve + carve * (rid * 1.35).min(1.0));
        let mut detail = fbm_m(x, y, radius * 0.12, derive(seed, 4), 6) * self.rough * 0.08 * body.sqrt();
        if let Kind::Eroded { .. } = self.kind {
            // A rougher crown: crags and knobs on the summit area.
            let crown = smoothstep64(0.6, 0.95, body);
            detail += fbm_m(x, y, radius * 0.05, derive(seed, 7), 4) * self.rough * 0.05 * crown;
        }
        (self.base + self.height.at(i) as f64 * (shaped + detail).max(0.0)) as f32
    }
}

/// The built-in erosion's settings: Multiscale Erosion, run lightly, with
/// its largest valleys scaled to the mountain.
fn erosion(ctx: &EvalContext) -> Settings {
    Settings {
        duration: 1.0,
        downcutting: 0.5 * ctx.f64("downcutting"),
        gully_depth: 0.2,
        erosion_scale_m: (ctx.f64("radius_m") * 0.25).clamp(20.0, 20_000.0),
        detail_m: ctx.f64("detail_m"),
        shape: 0.7,
        repose_deg: 33.0,
        repose_variation: 0.22,
        deposition: 0.05,
        seed: derive(ctx.seed, 0x6d73),
    }
}

impl NodeKind for Mountain {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn migrate(&self, from_version: u32, params: &mut BTreeMap<String, ParamValue>) -> Result<()> {
        if from_version < 2 {
            // Version 1 is the Classic style, with its old Style choice now
            // the Classic profile.
            if let Some(old) = params.remove("style") {
                params.insert("classic_style".into(), old);
            }
            params.insert("style".into(), ParamValue::Text("classic".into()));
            for (key, value) in V1_DEFAULTS {
                params.entry(key.into()).or_insert(ParamValue::Float(value));
            }
        }
        Ok(())
    }

    fn report_migration(&self, _: u32) -> bool {
        // Old projects come out exactly as before.
        false
    }

    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        if eroded(ctx) { terrain_core::Reach::Global } else { point_wise() }
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(multiscale::sim_spec(ctx.spec.whole(), &erosion(ctx)))
    }

    fn finish_tile(&self, ctx: &EvalContext, world: &WorldPass) -> Result<Outputs> {
        let shape = Shape::new(ctx);
        let mut outputs = Outputs::new();
        // The shape at tile resolution plus the erosion's change on the
        // world-pass grid, so the shape's fine detail survives.
        if let (Some(spec), Some(height)) = (world.spec, world.outputs.get("out")) {
            // The shape on the world-pass grid, with a driving Height mask
            // taken from that grid too.
            let mut on_world = Shape::new(ctx);
            if let (Field::Driven { value, min, max, .. }, Some(m)) =
                (shape.height, world.inputs.get(&param_port_key("height_m")))
            {
                on_world.height = Field::Driven { value, min, max, mask: m.grid() };
            }
            let coarse = on_world.grid(spec);
            let height = height.grid();
            let change = Grid {
                spec,
                data: height.data.iter().zip(&coarse.data).map(|(h, s)| h - s).collect(),
            };
            let out = Grid::from_fn_indexed(ctx.spec, |i, x, y| shape.at(i, x, y) + change.sample_bilinear_m(x, y));
            outputs.insert("out".into(), Value::Heightfield(Arc::new(out)));
        }
        for (key, _) in MASKS {
            if let Some(v) = world.outputs.get(key) {
                outputs.insert(key.into(), terrain_core::node::upsample_value(ctx, world, v, &Upsample::Bilinear)?);
            }
        }
        Ok(outputs)
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let shape = Shape::new(ctx).grid(ctx.spec);
        if !eroded(ctx) {
            return Ok(plain(shape));
        }
        let out = solved(ctx, multiscale::solve(&shape, None, &erosion(ctx), &Progress(ctx)))?;
        Ok(Outputs::from([
            ("out".into(), Value::Heightfield(Arc::new(out.height))),
            ("flow".into(), Value::Mask(Arc::new(out.flow))),
            ("wear".into(), Value::Mask(Arc::new(out.wear))),
            ("deposition".into(), Value::Mask(Arc::new(out.deposition))),
        ]))
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        let shape = Shape::new(ctx).grid(ctx.spec);
        if !eroded(ctx) {
            return Ok(plain(shape));
        }
        let full = gpu.upload(&shape.data)?;
        let mut outputs = crate::erosion::multiscale_gpu(ctx, gpu, &erosion(ctx), &shape, &full, None)?;
        if let Some(height) = outputs.remove("height") {
            outputs.insert("out".into(), height);
        }
        Ok(outputs)
    }
}

/// The shape alone, with empty erosion masks.
fn plain(shape: Grid) -> Outputs {
    let zeros = Arc::new(Grid { spec: shape.spec, data: vec![0.0; shape.data.len()] });
    let mut outputs = Outputs::from([("out".into(), Value::Heightfield(Arc::new(shape)))]);
    for (key, _) in MASKS {
        outputs.insert(key.into(), Value::Mask(zeros.clone()));
    }
    outputs
}
