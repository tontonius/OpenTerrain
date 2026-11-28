//! Vegetation nodes: Trees, Shrubs and Grass populations, Debris / Rocks,
//! and packing masks into RGBA. The simulations are in `terrain_sim::ecosystem`.

use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::{
    ColorGrid, EvalContext, FieldUnit, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType,
    ScalarGrid, Value,
};
use terrain_sim::ecosystem::{
    self as ecosystem, DEAD_RUNOUT_SIGMA_M, NEAR_SIGMA_M, Occupied, PointSettings, RELIEF_SIGMA_M,
    scatter_reach,
};

use crate::common::{Progress, seed_param, solved};
use terrain_sim::habitat::{Combination, FACTORS, HabitatResponses, Response, ResponseCurve, ResponseMode};

pub use terrain_sim::ecosystem::MAX_POINT_CELLS;

// ---- shared parameters ------------------------------------------------------

fn species_param(default: &str) -> ParamDef {
    ParamDef::text("species", "Species", default).describe(
        "Name written with each point in exported point files (e.g. scots_pine), so import scripts \
         can pick the matching mesh.",
    )
}

fn point_params(spacing: f64, scale_min: f64, scale_max: f64) -> Vec<ParamDef> {
    vec![
        ParamDef::float("spacing_m", "Spacing", spacing, 0.25, 1000.0)
            .unit("m")
            .describe("Minimum distance between two points, in metres."),
        ParamDef::float("rotation_min_deg", "Rotation min", 0.0, 0.0, 360.0)
            .unit("°")
            .describe("Each point turns by a random angle between Rotation min and max."),
        ParamDef::float("rotation_max_deg", "Rotation max", 360.0, 0.0, 360.0).unit("°"),
        ParamDef::float("scale_min", "Scale min", scale_min, 0.01, 100.0)
            .describe("Each point gets a random scale between Scale min and max (1 = the mesh as modelled)."),
        ParamDef::float("scale_max", "Scale max", scale_max, 0.01, 100.0),
    ]
}

fn patch_params(patches: f64, size: f64) -> Vec<ParamDef> {
    vec![
        ParamDef::float("patches", "Patches", patches, 0.0, 1.0)
            .describe("Groups plants into clumps and clearings. 0 = even cover."),
        ParamDef::metres("patch_size_m", "Patch size", size, 5.0, 20_000.0)
            .describe("Typical size of clumps and clearings, in metres."),
    ]
}

fn point_settings(ctx: &EvalContext) -> PointSettings {
    PointSettings {
        spacing_m: ctx.f64("spacing_m"),
        rotation_min_deg: ctx.f32("rotation_min_deg"),
        rotation_max_deg: ctx.f32("rotation_max_deg"),
        scale_min: ctx.f32("scale_min"),
        scale_max: ctx.f32("scale_max"),
        species: ctx.text("species"),
    }
}

// Fixed x domains for normalized response curves, in physical units.
const RESPONSE_DOMAINS: [[f32; 2]; 8] = [
    [0.0, 90.0],
    [-10_000.0, 20_000.0],
    [0.0, 1.0],
    [-50.0, 50.0],
    [0.0, 5000.0],
    [0.0, 10.0],
    [0.0, 1400.0],
    [0.0, 180.0],
];
const RESPONSE_OPTIMA: [f64; 8] = [30.0, 1000.0, 0.5, 15.0, 1000.0, 1.0, 700.0, 180.0];
const RESPONSE_TOLERANCES: [f64; 8] = [15.0, 500.0, 0.25, 10.0, 500.0, 1.0, 350.0, 45.0];
const RESPONSE_UNITS: [&str; 8] = ["°", "m", "", "°C", "mm/yr", "m", "W/m²", "°"];

fn response_params() -> Vec<ParamDef> {
    let mut params = vec![
        ParamDef::choice(
            "response_combination",
            "Combine responses",
            "product",
            &[
                ("product", "Product"),
                ("geometric_mean", "Geometric mean"),
                ("minimum", "Minimum (Liebig)"),
            ],
        )
        .describe("Combine present habitat factors. Missing inputs do not count."),
    ];
    for (i, name) in FACTORS.iter().enumerate() {
        let prefix = format!("response_{name}");
        params.push(
            ParamDef::choice(
                &format!("{prefix}_mode"),
                &format!("{name} response"),
                "legacy",
                &[
                    ("legacy", "Legacy / neutral"),
                    ("gaussian", "Optimum and tolerance"),
                    ("curve", "Editable curve"),
                ],
            )
            .describe("Legacy keeps the current habitat behavior; new factors are neutral until enabled."),
        );
        let optimum_range = if i == 7 { [0.0, 360.0] } else { RESPONSE_DOMAINS[i] };
        params.push(
            ParamDef::float(
                &format!("{prefix}_optimum"),
                &format!("{name} optimum"),
                RESPONSE_OPTIMA[i],
                optimum_range[0] as f64,
                optimum_range[1] as f64,
            )
            .unit(RESPONSE_UNITS[i])
            .describe("Physical optimum for a Gaussian response; aspect uses compass degrees."),
        );
        params.push(
            ParamDef::float(
                &format!("{prefix}_tolerance"),
                &format!("{name} tolerance"),
                RESPONSE_TOLERANCES[i],
                0.001,
                (RESPONSE_DOMAINS[i][1] - RESPONSE_DOMAINS[i][0]) as f64,
            )
            .unit(RESPONSE_UNITS[i])
            .describe("Gaussian standard deviation in the factor's physical unit."),
        );
        params.push(
            ParamDef::curve(&format!("{prefix}_curve"), &format!("{name} curve"))
                .describe("Suitability 0–1 across the documented physical x domain."),
        );
    }
    for param in &mut params {
        param.group = "Habitat responses".into();
    }
    params
}

fn response_settings(ctx: &EvalContext) -> HabitatResponses {
    let combination = match ctx.choice("response_combination").as_str() {
        "geometric_mean" => Combination::GeometricMean,
        "minimum" => Combination::Minimum,
        _ => Combination::Product,
    };
    let factors = std::array::from_fn(|i| {
        let name = FACTORS[i];
        let key = |suffix: &str| format!("response_{name}_{suffix}");
        let mode = match ctx.choice(&key("mode")).as_str() {
            "gaussian" => ResponseMode::Gaussian,
            "curve" => ResponseMode::Curve,
            _ => ResponseMode::Legacy,
        };
        Response {
            mode,
            domain: RESPONSE_DOMAINS[i],
            optimum: ctx.f32(&key("optimum")),
            tolerance: ctx.f32(&key("tolerance")),
            curve: ResponseCurve::new(&ctx.curve(&key("curve")).points().collect::<Vec<_>>()),
            circular: i == 7,
        }
    });
    HabitatResponses { factors, combination }
}

// ---- populations: Trees, Shrubs, Grass -------------------------------------------

/// Default settings that make Trees, Shrubs and Grass differ.
struct Defaults {
    type_id: &'static str,
    label: &'static str,
    description: &'static str,
    species: &'static str,
    spacing_m: f64,
    scale: (f64, f64),
    slope_max_deg: f64,
    height_max_m: f64,
    water_preference: f64,
    avoid_peaks: f64,
    dead_zones: f64,
    patches: f64,
    patch_size_m: f64,
    spread_m: f64,
}

/// One plant population (Trees, Shrubs or Grass).
pub struct Population {
    schema: NodeSchema,
}

impl Population {
    fn new(d: Defaults) -> Self {
        let mut params =
            vec![
            species_param(d.species),
            ParamDef::float("coverage", "Coverage", 0.8, 0.0, 1.0)
                .describe("Density where conditions are ideal. 1 packs plants as closely as Spacing allows.")
                .drivable(),
            // Growth / health
            ParamDef::float("health", "Health", 0.8, 0.0, 1.0).describe(
                "How well the plants cope with poor ground. Lower health leaves only the best spots covered.",
            ),
            ParamDef::float("water_preference", "Water preference", d.water_preference, -1.0, 1.0).describe(
                "Above 0 the plants seek water, below 0 they avoid it. Water is the Water input (e.g. \
                 a Wetness mask), or valleys if it isn't connected.",
            ),
            ParamDef::metres("spread_m", "Spread", d.spread_m, 0.0, 2000.0)
                .describe("How far plants spread beyond the ground that suits them, in metres."),
        ];
        params.extend(patch_params(d.patches, d.patch_size_m));
        params.extend([
            ParamDef::float("randomness", "Randomness", 0.3, 0.0, 1.0)
                .describe("Fine, random thinning of the cover."),
            // Inhibitors
            ParamDef::float("slope_min_deg", "Slope min", 0.0, 0.0, 90.0)
                .unit("°")
                .describe("Plants grow on slopes between Slope min and max."),
            ParamDef::float("slope_max_deg", "Slope max", d.slope_max_deg, 0.0, 90.0).unit("°"),
            ParamDef::float("slope_falloff_deg", "Slope falloff", 6.0, 0.0, 45.0)
                .unit("°")
                .describe("How gradually cover fades outside the slope range."),
            ParamDef::metres("height_min_m", "Altitude min", -10_000.0, -10_000.0, 20_000.0)
                .describe("Plants grow between Altitude min and max, in metres."),
            ParamDef::metres(
                "height_max_m",
                "Altitude max",
                d.height_max_m,
                -10_000.0,
                20_000.0,
            ),
            ParamDef::metres("height_falloff_m", "Altitude falloff", 100.0, 0.0, 5000.0)
                .describe("How gradually cover fades outside the altitude range (the tree line)."),
            ParamDef::float("avoid_peaks", "Avoid peaks", d.avoid_peaks, 0.0, 1.0)
                .describe("Thins cover on exposed peaks and ridge crests."),
            ParamDef::float("snow_tolerance", "Snow tolerance", 0.2, 0.0, 1.0)
                .describe("How much snow (Snow input) the plants survive. 0 = none."),
            ParamDef::choice(
                "occupied_mode",
                "Occupied",
                "avoid",
                &[
                    ("avoid", "Avoid"),
                    ("intermingle", "Intermingle"),
                    ("near", "Grow near"),
                ],
            )
            .describe(
                "How this population treats ground taken by earlier ones (Occupied input): keep out, \
                 share it thinly, or cluster around its edges.",
            ),
            ParamDef::float("occupied_strength", "Occupied strength", 1.0, 0.0, 1.0),
            // Dead zones
            ParamDef::float("dead_zones", "Dead zones", d.dead_zones, 0.0, 1.0).describe(
                "Clears scree slopes, their run-outs and snow-slide paths. Also an output, for placing \
                 rocks.",
            ),
            ParamDef::float("dead_slope_deg", "Dead zone slope", 38.0, 0.0, 90.0)
                .unit("°")
                .describe("Slopes steeper than this become dead zones."),
        ]);
        params.extend(point_params(d.spacing_m, d.scale.0, d.scale.1));
        params.push(seed_param());
        params.extend(response_params());
        Self {
            schema: NodeSchema {
                type_id: d.type_id.into(),
                type_version: 2,
                label: d.label.into(),
                category: "Vegetation".into(),
                description: d.description.into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("water", "Water", PortType::Mask).optional(),
                    PortDef::new("snow", "Snow", PortType::Mask).optional(),
                    PortDef::new("area", "Allowed area", PortType::Mask).optional(),
                    PortDef::new("occupied", "Occupied", PortType::Mask).optional(),
                    PortDef::new("temperature", "Temperature", PortType::ScalarField)
                        .with_unit(FieldUnit::Celsius)
                        .optional(),
                    PortDef::new("precipitation", "Precipitation", PortType::ScalarField)
                        .with_unit(FieldUnit::MillimetresPerYear)
                        .optional(),
                    PortDef::new("soil_depth", "Soil depth", PortType::ScalarField)
                        .with_unit(FieldUnit::Metres)
                        .optional(),
                    PortDef::new("soil_moisture", "Soil moisture", PortType::Mask).optional(),
                    PortDef::new("insolation", "Annual potential insolation", PortType::ScalarField)
                        .with_unit(FieldUnit::MegajoulesPerSquareMetrePerYear)
                        .optional(),
                    PortDef::new("light", "Light", PortType::ScalarField)
                        .with_unit(FieldUnit::WattsPerSquareMetre)
                        .optional(),
                    PortDef::new("aspect", "Aspect", PortType::ScalarField)
                        .with_unit(FieldUnit::Degrees)
                        .optional(),
                ],
                outputs: vec![
                    PortDef::new("density", "Density", PortType::Mask),
                    PortDef::new("points", "Points", PortType::PointSet),
                    PortDef::new("dead_zones", "Dead zones", PortType::Mask),
                    PortDef::new("occupied", "Occupied", PortType::Mask),
                    PortDef::new("water", "Water influence", PortType::Mask),
                    PortDef::new("limiting_factor", "Limiting factor", PortType::ScalarField)
                        .with_unit(FieldUnit::UnitlessIndex),
                    PortDef::new("suitability_slope", "Slope suitability", PortType::Mask),
                    PortDef::new("suitability_altitude", "Altitude suitability", PortType::Mask),
                    PortDef::new("suitability_moisture", "Moisture suitability", PortType::Mask),
                    PortDef::new(
                        "suitability_temperature",
                        "Temperature suitability",
                        PortType::Mask,
                    ),
                    PortDef::new(
                        "suitability_precipitation",
                        "Precipitation suitability",
                        PortType::Mask,
                    ),
                    PortDef::new("suitability_soil_depth", "Soil depth suitability", PortType::Mask),
                    PortDef::new("suitability_light", "Light suitability", PortType::Mask),
                    PortDef::new("suitability_aspect", "Aspect suitability", PortType::Mask),
                ],
                params,
                gpu: false,
            },
        }
    }

    pub fn trees() -> Self {
        Self::new(Defaults {
            type_id: "vegetation.trees",
            label: "Trees",
            description: "A tree population: where trees grow (Density) and one point per tree \
                          (Points), from slope, altitude, water and earlier populations (Occupied). \
                          Dead zones marks scree and slide paths. Occupied is the ground taken (all \
                          of it from a density of 0.5) added to the Occupied input, for chaining \
                          populations.",
            species: "tree",
            spacing_m: 7.0,
            scale: (0.8, 1.2),
            slope_max_deg: 35.0,
            height_max_m: 1400.0,
            water_preference: 0.2,
            avoid_peaks: 0.4,
            dead_zones: 0.5,
            patches: 0.4,
            patch_size_m: 150.0,
            spread_m: 20.0,
        })
    }

    pub fn shrubs() -> Self {
        Self::new(Defaults {
            type_id: "vegetation.shrubs",
            label: "Shrubs",
            description: "A shrub population: bushes and undergrowth, denser and hardier than trees. \
                          Outputs as for Trees.",
            species: "shrub",
            spacing_m: 3.0,
            scale: (0.7, 1.3),
            slope_max_deg: 42.0,
            height_max_m: 1800.0,
            water_preference: 0.1,
            avoid_peaks: 0.2,
            dead_zones: 0.3,
            patches: 0.5,
            patch_size_m: 60.0,
            spread_m: 10.0,
        })
    }

    pub fn grass() -> Self {
        Self::new(Defaults {
            type_id: "vegetation.grass",
            label: "Grass",
            description: "A grass population: meadows and ground cover, mostly used as a Density mask \
                          for engine grass painting. Points are clumps. Outputs as for Trees.",
            species: "grass",
            spacing_m: 2.0,
            scale: (0.6, 1.4),
            slope_max_deg: 45.0,
            height_max_m: 2200.0,
            water_preference: 0.3,
            avoid_peaks: 0.0,
            dead_zones: 0.2,
            patches: 0.3,
            patch_size_m: 40.0,
            spread_m: 5.0,
        })
    }
}

impl NodeKind for Population {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn migrate(
        &self,
        from_version: u32,
        params: &mut std::collections::BTreeMap<String, terrain_core::ParamValue>,
    ) -> Result<()> {
        if from_version < 2 {
            params.insert(
                "response_combination".into(),
                terrain_core::ParamValue::Text("product".into()),
            );
            for name in FACTORS {
                params.insert(
                    format!("response_{name}_mode"),
                    terrain_core::ParamValue::Text("legacy".into()),
                );
            }
        }
        Ok(())
    }

    fn report_migration(&self, from_version: u32) -> bool {
        from_version >= 2
    }

    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        use crate::common::{blur_reach, cell_m};
        // Slope, then relief and Spread blurs, dead-zone run-out and "grow
        // near", then the point sampler.
        let blurs = blur_reach(RELIEF_SIGMA_M)
            + blur_reach(ctx.f64("spread_m") * 0.5)
            + blur_reach(DEAD_RUNOUT_SIGMA_M).max(blur_reach(NEAR_SIGMA_M));
        terrain_core::Reach::Local(2.0 * cell_m(ctx) + blurs + scatter_reach(ctx.f64("spacing_m")))
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let height = ctx.input_grid("in")?.clone();
        let optional = |key: &str| ctx.input(key).map(|v| v.grid().clone());
        let (water, snow, area, occupied, soil_moisture) = (
            optional("water"),
            optional("snow"),
            optional("area"),
            optional("occupied"),
            optional("soil_moisture"),
        );
        let scalar = |key: &str| ctx.input(key).and_then(|v| v.scalar().cloned());
        let (temperature, precipitation, soil_depth, light, insolation, aspect) = (
            scalar("temperature"),
            scalar("precipitation"),
            scalar("soil_depth"),
            scalar("light"),
            scalar("insolation"),
            scalar("aspect"),
        );
        let s = ecosystem::PopulationSettings {
            health: ctx.f32("health"),
            water_preference: ctx.f32("water_preference"),
            spread_m: ctx.f64("spread_m"),
            patches: ctx.f32("patches"),
            patch_size_m: ctx.f64("patch_size_m"),
            randomness: ctx.f32("randomness"),
            slope_min_deg: ctx.f32("slope_min_deg"),
            slope_max_deg: ctx.f32("slope_max_deg"),
            slope_falloff_deg: ctx.f32("slope_falloff_deg"),
            height_min_m: ctx.f32("height_min_m"),
            height_max_m: ctx.f32("height_max_m"),
            height_falloff_m: ctx.f32("height_falloff_m"),
            avoid_peaks: ctx.f32("avoid_peaks"),
            snow_tolerance: ctx.f32("snow_tolerance"),
            occupied_mode: match ctx.choice("occupied_mode").as_str() {
                "intermingle" => Occupied::Intermingle,
                "near" => Occupied::Near,
                _ => Occupied::Avoid,
            },
            occupied_strength: ctx.f32("occupied_strength"),
            dead_zones: ctx.f32("dead_zones"),
            dead_slope_deg: ctx.f32("dead_slope_deg"),
            points: point_settings(ctx),
            responses: response_settings(ctx),
        };
        let masks = ecosystem::Masks {
            water: water.as_deref(),
            snow: snow.as_deref(),
            area: area.as_deref(),
            occupied: occupied.as_deref(),
            temperature: temperature.as_deref(),
            precipitation: precipitation.as_deref(),
            soil_depth: soil_depth.as_deref(),
            soil_moisture: soil_moisture.as_deref(),
            light: light.as_deref(),
            insolation: insolation.as_deref(),
            aspect: aspect.as_deref(),
        };
        let coverage = ctx.field("coverage");
        let out = solved(
            ctx,
            ecosystem::population(&height, masks, &|i| coverage.at(i), &s, ctx.seed, &Progress(ctx)),
        )?;
        let mut outputs = Outputs::from([
            ("density".to_string(), Value::Mask(Arc::new(out.density))),
            ("points".to_string(), Value::Points(Arc::new(out.points))),
            ("dead_zones".to_string(), Value::Mask(Arc::new(out.dead_zones))),
            ("occupied".to_string(), Value::Mask(Arc::new(out.occupied))),
            ("water".to_string(), Value::Mask(Arc::new(out.water))),
            (
                "limiting_factor".to_string(),
                Value::Scalar(Arc::new(ScalarGrid::new(
                    out.limiting_factor,
                    FieldUnit::UnitlessIndex,
                ))),
            ),
        ]);
        for (name, grid) in FACTORS.into_iter().zip(out.factors) {
            outputs.insert(format!("suitability_{name}"), Value::Mask(Arc::new(grid)));
        }
        Ok(outputs)
    }
}

// ---- Debris / Rocks ---------------------------------------------------------------

/// Rocks and debris: gathers below steep ground (or on a talus mask such as
/// Thermal Erosion's Debris output) and in dead zones.
pub struct Debris {
    schema: NodeSchema,
}

impl Default for Debris {
    fn default() -> Self {
        let mut params = vec![
            species_param("rock"),
            ParamDef::float("coverage", "Coverage", 0.8, 0.0, 1.0)
                .describe("Density where debris gathers most.")
                .drivable(),
            ParamDef::float("slope_min_deg", "Shedding slope", 32.0, 0.0, 90.0)
                .unit("°")
                .describe("Slopes steeper than this shed rocks (when no Talus input is connected)."),
            ParamDef::metres("reach_m", "Reach", 60.0, 0.0, 2000.0)
                .describe("How far rocks roll out from steep ground, in metres (without a Talus input)."),
            ParamDef::float("talus_weight", "Talus", 1.0, 0.0, 1.0)
                .describe("How much debris lies on talus (the Talus input, or ground below steep slopes)."),
            ParamDef::float("dead_zone_weight", "Dead zones", 1.0, 0.0, 1.0)
                .describe("How much debris lies in dead zones (Dead zones input)."),
        ];
        params.extend(patch_params(0.4, 50.0));
        params.extend(point_params(4.0, 0.4, 1.8));
        params.push(seed_param());
        Self {
            schema: NodeSchema {
                type_id: "vegetation.debris".into(),
                type_version: 1,
                label: "Debris / Rocks".into(),
                category: "Vegetation".into(),
                description: "Scatters rocks where they collect: talus below cliffs and steep slopes (or \
                              the Talus input, e.g. Thermal Erosion's Debris) and a population's Dead \
                              zones. Outputs a Density mask and one point per rock."
                    .into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("talus", "Talus", PortType::Mask).optional(),
                    PortDef::new("dead_zones", "Dead zones", PortType::Mask).optional(),
                    PortDef::new("area", "Allowed area", PortType::Mask).optional(),
                ],
                outputs: vec![
                    PortDef::new("density", "Density", PortType::Mask),
                    PortDef::new("points", "Points", PortType::PointSet),
                ],
                params,
                gpu: false,
            },
        }
    }
}

impl NodeKind for Debris {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        use crate::common::{blur_reach, cell_m};
        let blur = blur_reach(ctx.f64("reach_m") * 0.5);
        terrain_core::Reach::Local(2.0 * cell_m(ctx) + blur + scatter_reach(ctx.f64("spacing_m")))
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let height = ctx.input_grid("in")?.clone();
        let input = |key: &str| ctx.input(key).map(|v| v.grid().clone());
        let (talus, dead, area) = (input("talus"), input("dead_zones"), input("area"));
        let s = ecosystem::DebrisSettings {
            slope_min_deg: ctx.f32("slope_min_deg"),
            reach_m: ctx.f64("reach_m"),
            talus_weight: ctx.f32("talus_weight"),
            dead_zone_weight: ctx.f32("dead_zone_weight"),
            patches: ctx.f32("patches"),
            patch_size_m: ctx.f64("patch_size_m"),
            points: point_settings(ctx),
        };
        let coverage = ctx.field("coverage");
        let out = solved(
            ctx,
            ecosystem::debris(
                &height,
                talus.as_deref(),
                dead.as_deref(),
                area.as_deref(),
                &|i| coverage.at(i),
                &s,
                ctx.seed,
                &Progress(ctx),
            ),
        )?;
        Ok(Outputs::from([
            ("density".to_string(), Value::Mask(Arc::new(out.density))),
            ("points".to_string(), Value::Points(Arc::new(out.points))),
        ]))
    }
}

// ---- Pack Masks (RGBA) ----------------------------------------------------------

/// Four masks in the R, G, B and A channels of one image, e.g. four
/// population densities for an engine's foliage or grass tool.
pub struct PackMasks {
    schema: NodeSchema,
}

impl Default for PackMasks {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "output.pack_masks".into(),
                type_version: 1,
                label: "Pack Masks (RGBA)".into(),
                category: "Output".into(),
                description: "Packs up to four masks into the red, green, blue and alpha channels of one \
                              image, values unchanged (not normalised, unlike Splat Map). Unconnected \
                              channels are 0. Export as PNG 8 for engines."
                    .into(),
                inputs: ["r", "g", "b", "a"]
                    .iter()
                    .zip(["Red", "Green", "Blue", "Alpha"])
                    .map(|(k, l)| PortDef::new(k, l, PortType::Mask).optional())
                    .collect(),
                outputs: vec![PortDef::new("out", "Packed (RGBA)", PortType::ColorMap)],
                params: vec![],
                gpu: false,
            },
        }
    }
}

impl NodeKind for PackMasks {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let channels: Vec<Option<Arc<Grid>>> = ["r", "g", "b", "a"]
            .iter()
            .map(|k| ctx.input(k).map(|v| v.grid().clone()))
            .collect();
        let packed = ColorGrid::from_fn_indexed(ctx.spec, |i, _, _| {
            std::array::from_fn(|c| channels[c].as_ref().map_or(0.0, |g| g.data[i].clamp(0.0, 1.0)))
        });
        Ok(Outputs::from([(
            "out".to_string(),
            Value::ColorMap(Arc::new(packed)),
        )]))
    }
}
