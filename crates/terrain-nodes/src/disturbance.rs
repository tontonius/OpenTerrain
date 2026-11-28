use crate::common::{Progress, seed_param, solved};
use crate::ecology::{mask, put_mask, put_scalar, scalar};
use terrain_core::error::Result;
use terrain_core::{
    EvalContext, FieldUnit, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType,
};
use terrain_sim::disturbance::{self, Cause, Inputs, Settings};

pub struct Disturbance {
    schema: NodeSchema,
    cause: Cause,
}
impl Disturbance {
    pub fn new(cause: Cause) -> Self {
        let (name, label) = match cause {
            Cause::Fire => ("fire", "Fire"),
            Cause::Flood => ("flood", "Flood"),
            Cause::Avalanche => ("avalanche", "Avalanche"),
            Cause::Landslide => ("landslide", "Landslide"),
            Cause::Grazing => ("grazing", "Grazing"),
        };
        Self {
            cause,
            schema: NodeSchema {
                type_id: format!("simulate.{name}"),
                type_version: 1,
                label: format!("{label} Disturbance"),
                category: "Simulate".into(),

                description: "Dated cause-based vegetation damage on a fixed physical grid. Fire requires \
ignition/fuel and dry ground; avalanche requires a snow trigger; landslide needs an \
authored failure trigger; flood requires physical inundation; grazing requires \
authored pressure. Transport and damage coefficients are artistic estimates, not \
hazard forecasts."
                    .into(),

                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    mask("trigger", "Ignition / cause / pressure").optional(),
                    mask("fuel", "Fuel").optional(),
                    mask("moisture", "Moisture").optional(),
                    mask("snow", "Snow loading").optional(),
                    scalar("depth", "Inundation depth", FieldUnit::Metres).optional(),
                    PortDef::new("water_surface", "Water surface", PortType::Heightfield).optional(),
                    mask("allowed", "Allowed area").optional(),
                ],

                outputs: vec![
                    mask("severity", "Severity"),
                    scalar("event_year", "Event year", FieldUnit::Years),
                    scalar("time_since", "Years since event", FieldUnit::Years),
                ],

                params: vec![
                    ParamDef::metres("analysis_detail_m", "Analysis detail", 32., 2., 1024.),
                    ParamDef::int("steps", "Spread steps", 8, 0, 256),
                    ParamDef::metres("runout_m", "Runout cutoff", 500., 0., 10000.),
                    ParamDef::float("strength", "Severity strength", 1., 0., 1.),
                    ParamDef::float("wind_to_deg", "Wind toward", 90., 0., 360.),
                    ParamDef::float("wind_strength", "Wind bias", 0., 0., 1.),
                    ParamDef::float("slope_threshold_deg", "Estimated failure slope", 30., 0., 90.),
                    ParamDef::float("duration", "Duration", 24., 0., 1000.).unit("h"),
                    ParamDef::int("event_year", "Event year", 0, 0, 255),
                    ParamDef::int("observation_year", "Observation year", 0, 0, 256),
                    seed_param(),
                ],
                gpu: false,
            },
        }
    }
}
impl NodeKind for Disturbance {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn upsample(&self, port: &PortDef) -> terrain_core::Upsample {
        if port.key == "severity" {
            terrain_core::Upsample::Bilinear
        } else {
            terrain_core::Upsample::Nearest
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let optional = |key| ctx.input(key).map(|v| v.grid().as_ref());
        let terrain = ctx.input_grid("in")?;
        let derived_depth = optional("water_surface").map(|surface| terrain_core::Grid {
            spec: terrain.spec,
            data: surface
                .data
                .iter()
                .zip(&terrain.data)
                .map(|(surface, ground)| (surface - ground).max(0.))
                .collect(),
        });
        let input = Inputs {
            terrain: ctx.input_grid("in")?,
            trigger: optional("trigger"),
            fuel: optional("fuel"),
            moisture: optional("moisture"),
            snow: optional("snow"),
            depth: optional("depth").or(derived_depth.as_ref()),
            allowed: optional("allowed"),
        };
        let s = Settings {
            cause: self.cause,
            steps: ctx.i64("steps") as u32,
            runout_m: ctx.f64("runout_m"),
            strength: ctx.f32("strength"),
            wind_to_deg: ctx.f32("wind_to_deg"),
            wind_strength: ctx.f32("wind_strength"),
            slope_threshold_deg: ctx.f32("slope_threshold_deg"),
            duration: ctx.f32("duration"),
            event_year: ctx.i64("event_year") as u32,
            observation_year: ctx.i64("observation_year") as u32,
        };
        let result = solved(ctx, disturbance::solve(&input, &s, ctx.seed, &Progress(ctx)))?;
        let mut out = Outputs::new();
        put_mask(&mut out, "severity", result.severity);
        put_scalar(&mut out, "event_year", result.event_year, FieldUnit::Years);
        put_scalar(&mut out, "time_since", result.time_since, FieldUnit::Years);
        Ok(out)
    }
}
