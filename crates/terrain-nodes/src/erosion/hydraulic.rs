use super::*;
use terrain_core::{GridSpec, NodeKind};
use terrain_sim::erosion::hydraulic;
use terrain_sim::hydrology::drainage::simulation_spec;

use crate::common::Progress;

/// Rivers carve valleys over geological time and drop their sediment where
/// they slow down: the stream-power model in `terrain_sim::erosion::hydraulic`.
pub struct Hydraulic {
    schema: NodeSchema,
}
impl Default for Hydraulic {
    fn default() -> Self {
        Self {
            schema: schema(
                "simulate.hydraulic",
                "Hydraulic Erosion",
                "Rivers carve branching valleys over geological time and drop their sediment where they slow \
                 down. Strength limits where it acts; hardness resists wear. Water leaves at the world's edges.",
                &[
                    ("flow", "Flow"),
                    ("wear", "Wear"),
                    ("deposition", "Deposition"),
                    ("sediment", "Sediment"),
                ],
                vec![
                    ParamDef::float("duration_kyr", "Duration", 1000.0, 0.0, 5000.0)
                        .unit("kyr")
                        .describe("Time simulated, in thousands of years. Zero leaves the terrain unchanged."),
                    ParamDef::float("rainfall_m_yr", "Rainfall", 1.0, 0.0, 10.0)
                        .unit("m/yr")
                        .describe("Yearly rainfall. More rain makes bigger rivers that cut faster."),
                    ParamDef::float("rock_softness", "Rock softness", 0.5, 0.0, 1.0)
                        .describe("How easily rivers wear the rock; multiplied by 1 - hardness."),
                    ParamDef::float("sediment_capacity", "Sediment capacity", 1.5, 0.0, 10.0).describe(
                        "How much sediment a river can carry, relative to what it erodes. \
                         Lower values leave more sediment in valleys.",
                    ),
                    ParamDef::float("deposition_rate", "Deposition", 0.5, 0.0, 1.0).describe(
                        "Share of the excess sediment that settles per 100 m of flow. 0 = never settles.",
                    ),
                    ParamDef::float("evaporation", "Evaporation", 0.02, 0.0, 1.0)
                        .describe("Share of the water lost per kilometre it flows."),
                    ParamDef::float("downcutting", "Downcutting", 1.0, 0.0, 4.0)
                        .describe("Multiplier on river erosion. Zero stops new wear."),
                    ParamDef::metres("detail_m", "Detail size", 8.0, 1.0, 1000.0).scrub_logarithmic().describe(
                        "Cell size the rivers are simulated at, in metres: about the width of the smallest \
                         valleys. Smaller is slower. The result is the same at any preview or build resolution.",
                    ),
                    ParamDef::float("creep_m2_yr", "Hillslope creep", 0.002, 0.0, 1.0).scrub_curve(0.001)
                        .unit("m²/yr")
                        .describe("Soil creep that rounds hillslopes and smooths small rills between rivers."),
                ],
            ),
        }
    }
}

impl NodeKind for Hydraulic {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(simulation_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }
    fn finish_tile(&self, ctx: &EvalContext, world: &terrain_core::WorldPass) -> Result<Outputs> {
        let mut outputs = Outputs::new();
        for port in &self.schema.outputs {
            if let Some(v) = world.outputs.get(&port.key) {
                let how = self.upsample(port);
                outputs.insert(
                    port.key.clone(),
                    terrain_core::node::upsample_value(ctx, world, v, &how)?,
                );
            }
        }
        // As untiled: ground with zero strength keeps its input exactly.
        if let (Some(mask), Some(Value::Heightfield(h))) = (ctx.input("mask"), outputs.get("height")) {
            let (mask, input) = (mask.grid(), ctx.input_grid("in")?);
            let kept = h.map_indexed(|i, v| if mask.data[i] > 0.0 { v } else { input.data[i] });
            outputs.insert("height".into(), Value::Heightfield(Arc::new(kept)));
        }
        Ok(outputs)
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let inputs = inputs(ctx)?;
        let settings = hydraulic::Settings {
            duration_kyr: ctx.f64("duration_kyr"),
            rainfall_m_yr: ctx.f64("rainfall_m_yr"),
            rock_softness: ctx.f64("rock_softness"),
            sediment_capacity: ctx.f64("sediment_capacity"),
            deposition_rate: ctx.f64("deposition_rate"),
            evaporation: ctx.f64("evaporation"),
            downcutting: ctx.f64("downcutting"),
            detail_m: ctx.f64("detail_m"),
            creep_m2_yr: ctx.f64("creep_m2_yr"),
        };
        let out = solved(ctx, hydraulic::solve(&inputs, &settings, &Progress(ctx)))?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("flow".into(), mask(out.flow)),
            ("wear".into(), mask(out.wear)),
            ("deposition".into(), mask(out.deposition)),
            ("sediment".into(), mask(out.sediment)),
        ]))
    }
}
