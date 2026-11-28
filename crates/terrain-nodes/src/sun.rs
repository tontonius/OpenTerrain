//! Physical sun, aspect and heat-load outputs for ecological graphs.

use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::{
    EvalContext, FieldUnit, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Reach, ScalarGrid,
    Value,
};
use terrain_sim::{Monitor, insolation, sun};

use crate::common::solved;

pub struct SunAspect {
    schema: NodeSchema,
}

impl Default for SunAspect {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "data.sun_aspect".into(),
                type_version: 1,
                label: "Sun and Aspect".into(),
                category: "Data".into(),
                description: "Compass aspect, potential direct sun energy and topographic heat load. Flat aspect is undefined. Radiation assumes clear air; horizon sampling is optional.".into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("aspect", "Aspect", PortType::ScalarField).with_unit(FieldUnit::Degrees),
                    PortDef::new("aspect_defined", "Aspect defined", PortType::Mask),
                    PortDef::new("insolation", "Insolation", PortType::ScalarField).with_unit(FieldUnit::MegajoulesPerSquareMetre),
                    PortDef::new("potential_radiation", "Annual potential radiation", PortType::ScalarField).with_unit(FieldUnit::MegajoulesPerSquareMetrePerYear),
                    PortDef::new("heat_load", "Heat load", PortType::ScalarField).with_unit(FieldUnit::UnitlessIndex),
                ],
                params: vec![
                    ParamDef::float("latitude_deg", "Latitude", 40.0, -60.0, 60.0)
                        .unit("°")
                        .describe("Signed latitude. The McCune–Keon heat-load regression is documented to 60° in either hemisphere."),
                    ParamDef::float("north_orientation_deg", "North orientation", 0.0, -180.0, 180.0)
                        .unit("°")
                        .describe("Clockwise rotation of true north from the top of the terrain view."),
                    ParamDef::int("first_day", "First day", 1, 1, 365)
                        .describe("First day of a non-leap year in the insolation period."),
                    ParamDef::int("last_day", "Last day", 365, 1, 365)
                        .describe("Last day of the period, inclusive. A smaller day wraps into the next year."),
                    ParamDef::float("transmissivity", "Clear-air transmission", 0.9, 0.0, 1.0)
                        .describe("Direct-beam transmission per unit air mass. 0.9 is the clear mountain-site value used by McCune and Keon; it does not represent cloud cover."),
                    ParamDef::metres("horizon_distance_m", "Horizon distance", 0.0, 0.0, 20_000.0)
                        .describe("Maximum terrain-shadow search distance. Zero disables horizon shadows."),
                    ParamDef::metres("horizon_step_m", "Horizon step", 20.0, 1.0, 1000.0)
                        .describe("Fixed world-metre interval along each horizon ray."),
                    ParamDef::int("horizon_azimuths", "Horizon azimuths", 16, 8, 64)
                        .describe("Number of directions sampled around each terrain point."),
                ],
                gpu: false,
            },
        }
    }
}

struct Stage<'a, 'b> {
    ctx: &'a EvalContext<'b>,
    start: f32,
    span: f32,
}

impl Monitor for Stage<'_, '_> {
    fn is_cancelled(&self) -> bool {
        self.ctx.is_cancelled()
    }

    fn report(&self, fraction: f32) {
        self.ctx.report_progress(self.start + self.span * fraction);
    }
}

fn field(grid: terrain_core::Grid, unit: FieldUnit) -> Value {
    Value::Scalar(Arc::new(ScalarGrid::new(grid, unit)))
}

impl NodeKind for SunAspect {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn reach(&self, ctx: &EvalContext) -> Reach {
        let cell = ctx.spec.whole().cell_size_m();
        let derivative = cell[0].max(cell[1]);
        Reach::Local(ctx.f64("horizon_distance_m") + derivative)
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let terrain = ctx.input_grid("in")?;
        let aspect_settings = sun::Settings {
            latitude_deg: ctx.f64("latitude_deg"),
            north_orientation_deg: ctx.f64("north_orientation_deg"),
        };
        let sun = solved(
            ctx,
            sun::solve(
                terrain,
                aspect_settings,
                &Stage {
                    ctx,
                    start: 0.0,
                    span: 0.35,
                },
            ),
        )?;
        let horizon_distance = ctx.f64("horizon_distance_m");
        let horizon = (horizon_distance > 0.0).then_some(insolation::Horizon {
            distance_m: horizon_distance,
            step_m: ctx.f64("horizon_step_m"),
            azimuth_samples: ctx.i64("horizon_azimuths") as u8,
        });
        let energy = solved(
            ctx,
            insolation::solve(
                terrain,
                insolation::Settings {
                    aspect: aspect_settings,
                    period: insolation::Period {
                        first_day: ctx.i64("first_day") as u16,
                        last_day: ctx.i64("last_day") as u16,
                    },
                    transmissivity: ctx.f64("transmissivity"),
                    horizon,
                },
                &Stage {
                    ctx,
                    start: 0.35,
                    span: 0.65,
                },
            ),
        )?;
        Ok(Outputs::from([
            ("aspect".into(), field(sun.aspect_deg, FieldUnit::Degrees)),
            ("aspect_defined".into(), Value::Mask(Arc::new(sun.aspect_defined))),
            (
                "insolation".into(),
                field(energy, FieldUnit::MegajoulesPerSquareMetre),
            ),
            (
                "potential_radiation".into(),
                field(
                    sun.radiation_mj_m2_year,
                    FieldUnit::MegajoulesPerSquareMetrePerYear,
                ),
            ),
            ("heat_load".into(), field(sun.heat_load, FieldUnit::UnitlessIndex)),
        ]))
    }
}
