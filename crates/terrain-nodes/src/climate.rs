//! Climate node: a thin schema and unit wrapper around `terrain_sim::climate`.

use std::sync::Arc;

use terrain_core::error::{CoreError, Result};
use terrain_core::{
    EvalContext, FieldUnit, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, ScalarGrid,
    Value,
};
use terrain_sim::climate::{self, Settings};

use crate::common::{Progress, solved};

pub struct Climate {
    schema: NodeSchema,
}

impl Default for Climate {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "data.climate".into(),
                type_version: 1,
                label: "Climate".into(),
                category: "Data".into(),
                description: "Idealized annual temperature, precipitation and growing degree-days from terrain, latitude and a finite windward moisture path. Raw outputs retain °C, mm/yr and degree-day units; preview masks use fixed display ranges. Not a weather forecast.".into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("baseline_temperature", "Sea-level temperature", PortType::ScalarField).with_unit(FieldUnit::Celsius).optional(),
                    PortDef::new("baseline_precipitation", "Base precipitation", PortType::ScalarField).with_unit(FieldUnit::MillimetresPerYear).optional(),
                ],
                outputs: vec![
                    PortDef::new("temperature", "Temperature", PortType::ScalarField).with_unit(FieldUnit::Celsius),
                    PortDef::new("precipitation", "Precipitation", PortType::ScalarField).with_unit(FieldUnit::MillimetresPerYear),
                    PortDef::new("growing_season", "Growing season", PortType::ScalarField).with_unit(FieldUnit::DegreeDays),
                    PortDef::new("temperature_preview", "Temperature preview", PortType::Mask),
                    PortDef::new("precipitation_preview", "Precipitation preview", PortType::Mask),
                    PortDef::new("growing_season_preview", "Growing season preview", PortType::Mask),
                ],
                params: vec![
                    ParamDef::float("sea_level_temp_c", "Sea-level temperature", 15.0, -50.0, 50.0).unit("°C").describe("Annual mean at sea level and 45° latitude; an input field overrides it."),
                    ParamDef::float("latitude_deg", "Latitude", 45.0, -90.0, 90.0).unit("°").describe("Latitude at the world centre; poleward ground is cooler."),
                    ParamDef::float("north_deg", "World north", 0.0, 0.0, 360.0).unit("°").describe("Clockwise rotation of north from the world's positive Y direction."),
                    ParamDef::float("lapse_rate_c_per_km", "Lapse rate", 6.5, 0.0, 20.0).unit("°C/km").describe("Cooling per kilometre of calibrated terrain height."),
                    ParamDef::float("height_scale", "Height scale", 1.0, 0.001, 10000.0).describe("Multiply incoming metre heights before climate; 1 preserves the project's physical heights."),
                    ParamDef::metres("height_offset_m", "Height offset", 0.0, -10000.0, 10000.0).describe("Add to scaled height for explicit sea-level calibration."),
                    ParamDef::float("base_precip_mm", "Base precipitation", 1000.0, 0.0, 10000.0).unit("mm/yr").describe("Flat-ground annual precipitation; an input field overrides it."),
                    ParamDef::float("wind_to_deg", "Wind toward", 90.0, 0.0, 360.0).unit("°").describe("Direction the prevailing wind travels, clockwise from world north."),
                    ParamDef::float("orographic_strength", "Orographic strength", 1.0, 0.0, 4.0).describe("Rain enhancement on rising terrain and moisture loss in its lee; 0 gives base precipitation."),
                    ParamDef::metres("transport_distance_m", "Transport distance", 4000.0, 0.0, 20000.0).describe("Finite upwind path affecting precipitation; longer paths cost more."),
                    ParamDef::metres("transport_detail_m", "Transport detail", 64.0, 4.0, 1000.0).describe("Metre spacing of upwind samples, independent of preview resolution."),
                    ParamDef::metres("analysis_detail_m", "Analysis detail", 64.0, 4.0, 1024.0).describe("Fixed metre spacing of the climate world pass, independent of build resolution."),
                    ParamDef::float("seasonal_amplitude_c", "Seasonal amplitude", 10.0, 0.0, 30.0).unit("°C").describe("Amplitude of an idealized annual cosine cycle of daily mean temperature."),
                    ParamDef::float("gdd_base_c", "GDD base", 5.0, -20.0, 30.0).unit("°C").describe("Only daily mean heat above this temperature adds to the growing season."),
                ],
                gpu: false,
            },
        }
    }
}

fn settings(ctx: &EvalContext) -> Settings {
    Settings {
        sea_level_temp_c: ctx.f32("sea_level_temp_c"),
        latitude_deg: ctx.f32("latitude_deg"),
        north_deg: ctx.f32("north_deg"),
        lapse_rate_c_per_km: ctx.f32("lapse_rate_c_per_km"),
        height_scale: ctx.f32("height_scale"),
        height_offset_m: ctx.f32("height_offset_m"),
        base_precip_mm: ctx.f32("base_precip_mm"),
        wind_to_deg: ctx.f32("wind_to_deg"),
        orographic_strength: ctx.f32("orographic_strength"),
        transport_distance_m: ctx.f64("transport_distance_m"),
        transport_detail_m: ctx.f64("transport_detail_m"),
        seasonal_amplitude_c: ctx.f32("seasonal_amplitude_c"),
        gdd_base_c: ctx.f32("gdd_base_c"),
    }
}

fn field_outputs(key: &str, grid: terrain_core::Grid, unit: FieldUnit, outputs: &mut Outputs) {
    let scalar = Arc::new(ScalarGrid::new(grid, unit));
    outputs.insert(key.into(), Value::Scalar(scalar.clone()));
    outputs.insert(format!("{key}_preview"), Value::Mask(Arc::new(scalar.preview())));
}

impl NodeKind for Climate {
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
        let height = ctx.input_grid("in")?;
        let baseline = |key: &str| ctx.input(key).and_then(Value::scalar).map(|f| f.grid.as_ref());
        let out = solved(
            ctx,
            climate::solve(
                height,
                baseline("baseline_temperature"),
                baseline("baseline_precipitation"),
                &settings(ctx),
                &Progress(ctx),
            ),
        )?;
        let mut outputs = Outputs::new();
        field_outputs("temperature", out.temperature, FieldUnit::Celsius, &mut outputs);
        field_outputs(
            "precipitation",
            out.precipitation,
            FieldUnit::MillimetresPerYear,
            &mut outputs,
        );
        field_outputs(
            "growing_season",
            out.growing_season,
            FieldUnit::DegreeDays,
            &mut outputs,
        );
        Ok(outputs)
    }
}
