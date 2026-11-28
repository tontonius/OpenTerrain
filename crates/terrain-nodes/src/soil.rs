//! Soil depth, moisture and estimated substrate layers.

use std::sync::Arc;

use terrain_core::error::{CoreError, Result};
use terrain_core::{
    EvalContext, FieldUnit, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, ScalarGrid,
    Value,
};
use terrain_sim::soil::{self, Inputs, Settings};

use crate::common::{Progress, solved};

pub struct Soil {
    schema: NodeSchema,
}

impl Default for Soil {
    fn default() -> Self {
        Self { schema: NodeSchema {
            type_id: "data.soil".into(), type_version: 2, label: "Soil".into(), category: "Data".into(),
            description: "Estimated soil depth, annual moisture availability and substrate masks. These are landscape proxies, not measured soils.".into(),
            inputs: vec![
                PortDef::new("in", "Terrain", PortType::Heightfield),
                PortDef::new("precipitation", "Precipitation", PortType::ScalarField).with_unit(FieldUnit::MillimetresPerYear).optional(),
                PortDef::new("flow", "Contributing flow", PortType::Mask).optional(),
                PortDef::new("wetness", "Wetness", PortType::Mask).optional(),
                PortDef::new("hardness", "Hardness", PortType::Mask).optional(),
                PortDef::new("deposition", "Deposition", PortType::Mask).optional(),
                PortDef::new("heat_load", "Heat load", PortType::ScalarField).with_unit(FieldUnit::UnitlessIndex).optional(),
            ],
            outputs: vec![
                PortDef::new("soil_depth", "Soil depth", PortType::ScalarField).with_unit(FieldUnit::Metres),
                PortDef::new("soil_moisture", "Soil moisture", PortType::Mask),
                PortDef::new("fertility", "Estimated fertility", PortType::Mask),
                PortDef::new("bare_rock", "Bare rock", PortType::Mask),
                PortDef::new("scree", "Scree", PortType::Mask),
            ],
            params: vec![
                ParamDef::bool("legacy_math", "Preserve draft v1 math", false).describe("Preserve platform-dependent math in old development graphs. New graphs use portable CPU math for reproducibility."),
                ParamDef::metres("analysis_detail_m", "Analysis detail", 64.0, 4.0, 1024.0).describe("Fixed world-pass spacing in metres, independent of preview and tile size."),
                ParamDef::metres("min_depth_m", "Minimum depth", 0.05, 0.0, 10.0),
                ParamDef::metres("max_depth_m", "Maximum depth", 2.0, 0.1, 20.0),
                ParamDef::float("slope_scale", "Slope scale", 0.7, 0.01, 5.0).describe("Slope tangent where the depth loss reaches its maximum."),
                ParamDef::metres("curvature_scale_m", "Curvature scale", 0.05, 0.001, 10.0).describe("Signed neighbourhood relief scale for convex ridge and concave valley response."),
                ParamDef::float("flow_strength", "Flow strength", 0.25, 0.0, 1.0),
                ParamDef::float("hardness_strength", "Hardness strength", 0.5, 0.0, 1.0),
                ParamDef::float("deposition_strength", "Deposition strength", 0.5, 0.0, 1.0),
                ParamDef::float("base_precip_mm", "Base precipitation", 1000.0, 0.0, 10000.0).unit("mm/yr").describe("Used when precipitation is unconnected."),
                ParamDef::float("holding_capacity_mm_per_m", "Holding capacity", 300.0, 1.0, 2000.0).unit("mm/m"),
                ParamDef::float("drainage_mm", "Drainage", 300.0, 0.0, 5000.0).unit("mm/yr"),
                ParamDef::float("evaporation_mm", "Evaporation", 500.0, 0.0, 5000.0).unit("mm/yr"),
                ParamDef::float("heat_strength", "Heat effect", 0.0, 0.0, 1.0).describe("Heat-load adjustment to evaporation; zero is neutral."),
                ParamDef::float("scree_slope_deg", "Scree slope", 35.0, 0.0, 90.0).unit("°"),
            ], gpu: false,
        } }
    }
}

impl NodeKind for Soil {
    fn migrate(
        &self,
        from_version: u32,
        params: &mut std::collections::BTreeMap<String, terrain_core::ParamValue>,
    ) -> Result<()> {
        if from_version < 2 {
            params.insert("legacy_math".into(), terrain_core::ParamValue::Bool(true));
        }
        Ok(())
    }
    fn report_migration(&self, _: u32) -> bool {
        false
    }
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).map_err(|e| {
            CoreError::NodeFailed {
                node: ctx.node_id.into(),
                message: e.to_string(),
            }
        })?;
        let mask = |key: &str| ctx.input(key).map(|v| v.grid().as_ref());
        let scalar = |key: &str| ctx.input(key).and_then(Value::scalar).map(|v| v.grid.as_ref());
        let settings = Settings {
            legacy_math: ctx.bool("legacy_math"),
            min_depth_m: ctx.f32("min_depth_m"),
            max_depth_m: ctx.f32("max_depth_m"),
            slope_scale: ctx.f32("slope_scale"),
            curvature_scale_m: ctx.f32("curvature_scale_m"),
            flow_strength: ctx.f32("flow_strength"),
            hardness_strength: ctx.f32("hardness_strength"),
            deposition_strength: ctx.f32("deposition_strength"),
            base_precip_mm: ctx.f32("base_precip_mm"),
            holding_capacity_mm_per_m: ctx.f32("holding_capacity_mm_per_m"),
            drainage_mm: ctx.f32("drainage_mm"),
            evaporation_mm: ctx.f32("evaporation_mm"),
            heat_strength: ctx.f32("heat_strength"),
            scree_slope_deg: ctx.f32("scree_slope_deg"),
        };
        let out = solved(
            ctx,
            soil::solve(
                ctx.input_grid("in")?,
                &Inputs {
                    precipitation: scalar("precipitation"),
                    flow: mask("flow"),
                    wetness: mask("wetness"),
                    hardness: mask("hardness"),
                    deposition: mask("deposition"),
                    heat_load: scalar("heat_load"),
                },
                &settings,
                &Progress(ctx),
            ),
        )?;
        Ok(Outputs::from([
            (
                "soil_depth".into(),
                Value::Scalar(Arc::new(ScalarGrid::new(out.depth_m, FieldUnit::Metres))),
            ),
            ("soil_moisture".into(), Value::Mask(Arc::new(out.moisture))),
            ("fertility".into(), Value::Mask(Arc::new(out.fertility))),
            ("bare_rock".into(), Value::Mask(Arc::new(out.bare_rock))),
            ("scree".into(), Value::Mask(Arc::new(out.scree))),
        ]))
    }
}
