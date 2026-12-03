use super::*;
use crate::common::Progress;
use terrain_core::{GridSpec, NodeKind};
use terrain_sim::erosion::stream::{self, Settings};

/// Implicit stream-power erosion on a drainage tree, coarse to fine:
/// `terrain_sim::erosion::stream`.
pub struct Stream {
    schema: NodeSchema,
}

impl Default for Stream {
    fn default() -> Self {
        let d = Settings::default();
        let outputs = [
            ("height", "Height", PortType::Heightfield),
            ("flow", "Flow", PortType::Mask),
            ("wear", "Wear", PortType::Mask),
            ("deposition", "Deposition", PortType::Mask),
            ("sediment", "Sediment", PortType::Mask),
        ]
        .map(|(k, l, t)| PortDef::new(k, l, t))
        .to_vec();
        Self {
            schema: NodeSchema {
                type_id: "simulate.stream".into(),
                type_version: 1,
                label: "Stream Erosion".into(),
                category: "Simulate".into(),
                description: "Fast, crisp erosion that keeps the terrain's form: rivers cut branching valleys \
                              from coarse to fine, sharp ridges stand between them, steep slopes shed debris \
                              and sediment settles in valley floors and hollows. Deterministic; runs on the CPU."
                    .into(),
                gpu: false,
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("mask", "Strength", PortType::Mask).optional(),
                ],
                outputs,
                params: vec![
                    ParamDef::float("strength", "Strength", d.strength, 0.0, 2.0)
                        .describe("How much water erodes overall. Higher cuts deeper valleys and gullies."),
                    ParamDef::float("downcutting", "Downcutting limit", d.downcutting, 0.01, 1.0).describe(
                        "Drainage area beyond which rivers stop cutting deeper. Lower keeps big valleys from \
                         outgrowing the small ones, so the form of the terrain stays.",
                    ),
                    ParamDef::float("area_exp", "River power", d.area_exp, 0.05, 0.8).describe(
                        "How much more large rivers cut than small ones (the stream-power area exponent).",
                    ),
                    ParamDef::metres("erosion_scale_m", "Erosion scale", d.erosion_scale_m, 20.0, 50_000.0)
                        .describe(
                            "Size of the largest erosion features. Everything scales with it: a terrain twice \
                             the size eroded at twice the scale looks the same.",
                        ),
                    ParamDef::metres("detail_m", "Detail size", d.detail_m, 1.0, 1000.0).describe(
                        "Finest scale simulated (cell size in metres). Larger is faster and leaves fine \
                         detail to later nodes.",
                    ),
                    ParamDef::float("talus_deg", "Talus angle", d.talus_deg, 1.0, 80.0)
                        .unit("°")
                        .describe("Slopes steeper than this relax as hillslopes, beside the river cutting."),
                    ParamDef::float("thermal", "Slope relaxation", d.thermal, 0.0, 1.0)
                        .describe("How fast slopes above the talus angle wear back."),
                    ParamDef::float("debris", "Debris", d.debris, 0.0, 1000.0).describe(
                        "Extra wear below large steep areas, as debris flows: rounds valley heads under \
                         steep faces.",
                    ),
                    ParamDef::float("cliff_deg", "Cliff angle", d.cliff_deg, 0.0, 89.0).unit("°").describe(
                        "Steepest slope that stands along a flow line; zero for no limit. Gives the crisp, \
                         faceted ridges.",
                    ),
                    ParamDef::float("deposition", "Deposition", d.deposition, 0.0, 2.0)
                        .describe("How readily sediment settles where the ground flattens. Zero disables it."),
                    ParamDef::float("deposition_deg", "Deposition angle", d.deposition_deg, 0.0, 60.0)
                        .unit("°")
                        .describe("Sediment settles on ground flatter than this (less along big rivers)."),
                    ParamDef::float("lake_fill", "Lake fill", d.lake_fill, 0.0, 1.0)
                        .describe("Share of a closed hollow that sediment may fill."),
                    ParamDef::float("sediment_erodibility", "Sediment softness", d.sediment_erodibility, 0.1, 10.0)
                        .describe("How much faster loose sediment erodes than rock."),
                    ParamDef::float("sediment_deg", "Sediment angle", d.sediment_deg, 1.0, 60.0)
                        .unit("°")
                        .describe("Steepest slope loose sediment holds."),
                    ParamDef::float("routing", "Flow focus", d.routing, 0.1, 3.0).describe(
                        "How strictly water takes the steepest way down: low lets channels wander and \
                         branch, high makes straight ones.",
                    ),
                    ParamDef::int("steps", "Steps per scale", d.steps as i64, 1, 20)
                        .describe("Steps at each scale. More is slower and a little smoother."),
                    ParamDef::float("share_ratio", "Fine share", d.share_ratio, 0.1, 0.95).describe(
                        "How much of the erosion is left to the finer scales: high favours gullies, low \
                         big valleys.",
                    ),
                    ParamDef::float("warp", "Warp", d.warp, 0.0, 2.0)
                        .describe("Bends the change carried between scales, hiding the grid."),
                    ParamDef::float("smoothing", "Smoothing", d.smoothing, 0.0, 1.0)
                        .describe("Softens the finest scale's change."),
                    ParamDef::int("seed", "Seed", 0, 0, 999_999).describe("Change for a different variation."),
                ],
            },
        }
    }
}

fn settings(ctx: &EvalContext) -> Settings {
    Settings {
        strength: ctx.f64("strength"),
        downcutting: ctx.f64("downcutting"),
        area_exp: ctx.f64("area_exp"),
        steps: ctx.i64("steps").clamp(1, 100) as u32,
        share_ratio: ctx.f64("share_ratio"),
        talus_deg: ctx.f64("talus_deg"),
        thermal: ctx.f64("thermal"),
        debris: ctx.f64("debris"),
        cliff_deg: ctx.f64("cliff_deg"),
        deposition: ctx.f64("deposition"),
        deposition_deg: ctx.f64("deposition_deg"),
        deposition_exp: Settings::default().deposition_exp,
        lake_fill: ctx.f64("lake_fill"),
        sediment_erodibility: ctx.f64("sediment_erodibility"),
        sediment_deg: ctx.f64("sediment_deg"),
        routing: ctx.f64("routing"),
        warp: ctx.f64("warp"),
        smoothing: ctx.f64("smoothing"),
        erosion_scale_m: ctx.f64("erosion_scale_m"),
        detail_m: ctx.f64("detail_m"),
        seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
    }
}

impl NodeKind for Stream {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(stream::sim_spec(ctx.spec.whole(), &settings(ctx)))
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        check_cancel(ctx)?;
        let terrain = ctx.input_grid("in")?;
        let strength = ctx.input("mask").map(|v| v.grid().clone());
        let out = solved(ctx, stream::solve(terrain.as_ref(), strength.as_deref(), &settings(ctx), &Progress(ctx)))?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("flow".into(), mask(out.flow)),
            ("wear".into(), mask(out.wear)),
            ("deposition".into(), mask(out.deposition)),
            ("sediment".into(), mask(out.sediment)),
        ]))
    }
}
