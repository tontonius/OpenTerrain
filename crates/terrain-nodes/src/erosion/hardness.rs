use std::sync::Arc;
use terrain_core::error::Result;
use terrain_core::{EvalContext, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};
use terrain_sim::erosion::hardness;

use crate::common::solved;

/// Horizontal rock beds sampled from terrain elevation (`terrain_sim::erosion::hardness`).
pub struct RockHardness {
    schema: NodeSchema,
}
impl Default for RockHardness {
    fn default() -> Self {
        Self { schema: NodeSchema {
            type_id: "data.rock_hardness".into(), type_version: 1,
            label: "Rock Hardness".into(), category: "Data".into(), gpu: false,
            description: "Alternating soft and hard horizontal beds. Connect to an erosion node's Rock hardness input.".into(),
            inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
            outputs: vec![PortDef::new("out", "Hardness", PortType::Mask)],
            params: vec![
                ParamDef::metres("layer_thickness_m", "Layer thickness", 50.0, 0.01, 10_000.0)
                    .describe("Thickness of each soft or hard bed; one repeat contains two beds."),
                ParamDef::metres("offset_m", "Vertical offset", 0.0, -20_000.0, 20_000.0),
                ParamDef::float("soft_hardness", "Soft bed hardness", 0.1, 0.0, 1.0),
                ParamDef::float("hard_hardness", "Hard bed hardness", 0.9, 0.0, 1.0),
            ],
        } }
    }
}
impl NodeKind for RockHardness {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        super::check_cancel(ctx)?;
        let input = ctx.input_grid("in")?;
        let settings = hardness::Settings {
            layer_thickness_m: ctx.f64("layer_thickness_m"),
            offset_m: ctx.f64("offset_m"),
            soft_hardness: ctx.f32("soft_hardness"),
            hard_hardness: ctx.f32("hard_hardness"),
        };
        let grid = solved(ctx, hardness::solve(ctx.spec, input, &settings))?;
        super::check_cancel(ctx)?;
        Ok(Outputs::from([("out".into(), Value::Mask(Arc::new(grid)))]))
    }
}
