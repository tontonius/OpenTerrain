//! Canonical ecological state nodes. New paths are opt-in and do not change
//! released static population defaults or the five-float point transform.
use crate::common::{Progress, seed_param, solved};
use std::sync::Arc;
use terrain_core::ecosystem::{
    EcosystemState, PlantState, StateConfig, StateLimits, StateMonitor, StatePlan, StateStep, simulate_state,
};
use terrain_core::error::{CoreError, Result};
use terrain_core::points::PointSet;
use terrain_core::{
    EvalContext, FieldUnit, Grid, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType,
    ScalarGrid, Value,
};
use terrain_sim::growth::{self, Environment, Settings, Species};

pub fn mask(key: &str, label: &str) -> PortDef {
    PortDef::new(key, label, PortType::Mask)
}
pub fn scalar(key: &str, label: &str, unit: FieldUnit) -> PortDef {
    PortDef::new(key, label, PortType::ScalarField).with_unit(unit)
}
pub fn put_mask(out: &mut Outputs, key: &str, grid: Grid) {
    out.insert(key.into(), Value::Mask(Arc::new(grid)));
}
pub fn put_scalar(out: &mut Outputs, key: &str, grid: Grid, unit: FieldUnit) {
    out.insert(key.into(), Value::Scalar(Arc::new(ScalarGrid::new(grid, unit))));
}

pub struct Simulation(NodeSchema);
impl Default for Simulation {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "vegetation.ecosystem".into(),
            type_version: 1,
            label: "Ecosystem Simulation".into(),
            category: "Vegetation".into(),

            description:
                "Optional annual individual growth, canopy/root competition, bounded recruitment and \
dated disturbances. Species quantities require explicit source or estimate status. \
Heuristic landscape authoring model; CPU reference on a fixed physical grid."
                    .into(),

            inputs: vec![
                PortDef::new("in", "Terrain", PortType::Heightfield),
                PortDef::new("initial", "Initial plants", PortType::PointSet).optional(),
                scalar("temperature", "Temperature", FieldUnit::Celsius).optional(),
                scalar("growing_season", "Growing season", FieldUnit::DegreeDays).optional(),
                mask("moisture", "Soil moisture").optional(),
                mask("light", "Available light").optional(),
                mask("suitability", "Habitat suitability").optional(),
                mask("exposure", "Wind exposure").optional(),
                mask("snow", "Snow stress").optional(),
                mask("seed_area", "Establishment area").optional(),
                mask("disturbance", "Dated disturbance severity").optional(),
                scalar("event_year", "Disturbance year", FieldUnit::Years).optional(),
                mask("grazing", "Grazing pressure").optional(),
            ],

            outputs: vec![
                PortDef::new("points", "Simulated plants", PortType::PointSet),
                mask("canopy_cover", "Canopy cover"),
                scalar("canopy_height", "Canopy height", FieldUnit::Metres),
                mask("light_at_ground", "Light at ground"),
                scalar("age_class", "Age class", FieldUnit::UnitlessIndex),
                mask("health", "Plant health"),
                mask("seed_limited", "Suitable habitat without seed arrival"),
                mask("seed_arrival", "Seed arrivals"),
                mask("rejected_habitat", "Rejected establishment"),
                mask("density_thinning", "Recruitment density thinning"),
                mask("established", "Established recruits"),
            ],

            params: vec![
                ParamDef::text("species_config", "Species configuration", "[]").describe(
                    "Version 1 JSON list of species quantities with a source or estimated:true. Unknown \
                    traits are errors; see the ecological workflow guide.",
                ),
                ParamDef::int("years", "Years", 10, 0, 256),
                ParamDef::bool("self_thinning", "Even-aged cohort thinning", true).describe(
                    "Local crown-overlap thinning within the same species and age cohort; an explicit \
                    geometric authoring approximation.",
                ),
                ParamDef::bool("initialize_legacy", "Initialize legacy points", true).describe(
                    "Explicitly initialize unknown age to zero and unknown size to a small seedling. Zero \
                    years preserves the input unchanged.",
                ),
                ParamDef::metres("analysis_detail_m", "Analysis detail", 16., 1., 1024.),
                ParamDef::metres("interaction_m", "Interaction radius", 20., 0., 200.),
                ParamDef::int("max_plants", "Plant limit", 250_000, 1, 2_000_000),
                ParamDef::float("seed_rain", "Ambient seed rain", 0., 0., 1.),
                ParamDef::metres("seed_spacing_m", "Ambient seed spacing", 100., 1., 10000.),
                ParamDef::int("seeds_per_parent", "Seeds per mature parent", 0, 0, 16),
                ParamDef::metres("dispersal_m", "Dispersal cutoff", 50., 0., 10000.),
                ParamDef::float("wind_to_deg", "Wind toward", 90., 0., 360.).unit("°"),
                ParamDef::float("wind_strength", "Wind bias", 0., 0., 1.),
                ParamDef::bool("treeline", "Climate stress and treeline", false),
                ParamDef::float("minimum_gdd", "Estimated GDD threshold", 300., 1., 5000.)
                    .unit("degree-days"),
                ParamDef::float("exposure_strength", "Estimated exposure stress", 0.5, 0., 1.),
                ParamDef::float("snow_strength", "Estimated snow stress", 0.5, 0., 1.),
                ParamDef::int("event_year", "Disturbance year", 0, 0, 255),
                ParamDef::int("grazing_start", "Grazing start year", 0, 0, 255),
                ParamDef::int("grazing_duration", "Grazing years", 0, 0, 256),
                ParamDef::float("grazing_selectivity", "Browse small plants", 1., 0., 1.),
                seed_param(),
            ],
            gpu: false,
        })
    }
}
fn settings(ctx: &EvalContext) -> Settings {
    Settings {
        self_thinning: ctx.bool("self_thinning"),
        interaction_m: ctx.f64("interaction_m"),
        seed_rain: ctx.f32("seed_rain"),
        seed_spacing_m: ctx.f64("seed_spacing_m"),
        dispersal_m: ctx.f64("dispersal_m"),
        seeds_per_parent: ctx.i64("seeds_per_parent") as u32,
        wind_to_deg: ctx.f32("wind_to_deg"),
        wind_strength: ctx.f32("wind_strength"),
        treeline: ctx.bool("treeline"),
        minimum_gdd: ctx.f32("minimum_gdd"),
        exposure_strength: ctx.f32("exposure_strength"),
        snow_strength: ctx.f32("snow_strength"),
        event_year: ctx.i64("event_year") as u32,
        grazing_start: ctx.i64("grazing_start") as u32,
        grazing_duration: ctx.i64("grazing_duration") as u32,
        grazing_selectivity: ctx.f32("grazing_selectivity"),
        max_plants: ctx.i64("max_plants") as usize,
        initialize_legacy: ctx.bool("initialize_legacy"),
    }
}
fn field<'a>(ctx: &'a EvalContext, key: &str) -> Option<&'a Grid> {
    ctx.input(key).map(|v| v.grid().as_ref())
}

struct AnnualStep<'a> {
    recruitment: &'a std::sync::Mutex<[Grid; 4]>,
    env: Environment<'a>,
    species: Vec<Species>,
    settings: Settings,
    ctx: &'a EvalContext<'a>,
}
struct CombinedMonitor<'a> {
    state: &'a dyn StateMonitor,
    ctx: &'a EvalContext<'a>,
}
impl terrain_sim::Monitor for CombinedMonitor<'_> {
    fn is_cancelled(&self) -> bool {
        self.state.is_cancelled() || self.ctx.is_cancelled()
    }
    fn report(&self, f: f32) {
        self.state.report(f);
    }
}
impl StateStep for AnnualStep<'_> {
    fn advance(
        &self,
        year: u32,
        plants: &[PlantState],
        species: &[String],
        monitor: &dyn StateMonitor,
    ) -> Result<Vec<PlantState>> {
        let state = EcosystemState {
            spec: self.env.terrain.spec,
            species: species.to_vec(),
            plants: plants.to_vec(),
        };
        let out = solved(
            self.ctx,
            growth::advance_observed(
                &state.to_point_set(),
                &self.species,
                &self.env,
                &self.settings,
                year,
                self.ctx.seed,
                &CombinedMonitor {
                    state: monitor,
                    ctx: self.ctx,
                },
                &|x, y, event| {
                    let spec = self.env.terrain.spec;
                    let col = spec.column_at(x).round().clamp(0., f64::from(spec.width - 1)) as usize;
                    let row = spec.row_at(y).round().clamp(0., f64::from(spec.height - 1)) as usize;
                    let which = match event {
                        growth::RecruitmentEvent::Arrival => 0,
                        growth::RecruitmentEvent::Unsuitable => 1,
                        growth::RecruitmentEvent::Crowded => 2,
                        growth::RecruitmentEvent::Established => 3,
                    };
                    if let Ok(mut grids) = self.recruitment.lock() {
                        grids[which].data[row * spec.width as usize + col] = 1.;
                    }
                },
            ),
        )?;
        Ok((0..out.len())
            .map(|i| PlantState {
                id: out.stable_id_at(i),
                point: out.get(i),
                attributes: out.attributes_at(i).copied(),
            })
            .collect())
    }
}
impl NodeKind for Simulation {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn upsample(&self, port: &PortDef) -> terrain_core::Upsample {
        if port.key == "age_class" {
            terrain_core::Upsample::Nearest
        } else {
            terrain_core::Upsample::Bilinear
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        if ctx.is_cancelled() {
            return Err(CoreError::Cancelled);
        }
        let config: Vec<Species> = serde_json::from_str(&ctx.text("species_config"))
            .map_err(|e| CoreError::Project(format!("species configuration: {e}")))?;
        let mut points = ctx
            .input("initial")
            .and_then(Value::points)
            .map_or_else(|| PointSet::new(ctx.spec, ""), |p| p.as_ref().clone());
        // Analysis grids may pad their final edge sample. Physical plants may
        // not occupy that padding or reproduce beyond the authored world.
        let physical = GridSpec::new(
            ctx.spec.width,
            ctx.spec.height,
            ctx.spec.origin_m,
            ctx.world.size_m,
        );
        points = points.within(physical);
        points.spec = ctx.spec;
        let recruitment = std::sync::Mutex::new(std::array::from_fn(|_| Grid::filled(ctx.spec, 0.)));
        if points.is_empty() && points.species == [""] {
            points.species = config.iter().map(|sp| sp.name.clone()).collect();
        }
        let settings = settings(ctx);
        let years = ctx.i64("years") as u32;
        let env = Environment {
            world_size_m: Some(ctx.world.size_m),
            terrain: ctx.input_grid("in")?,
            temperature: field(ctx, "temperature"),
            moisture: field(ctx, "moisture"),
            light: field(ctx, "light"),
            suitability: field(ctx, "suitability"),
            growing_season: field(ctx, "growing_season"),
            exposure: field(ctx, "exposure"),
            snow: field(ctx, "snow"),
            seed_area: field(ctx, "seed_area"),
            disturbance: field(ctx, "disturbance"),
            disturbance_year: field(ctx, "event_year"),
            grazing: field(ctx, "grazing"),
        };
        if years > 0 {
            points = solved(ctx, growth::initialize(&points, &config, &settings))?;
            let initial = EcosystemState {
                spec: ctx.spec,
                species: points.species.clone(),
                plants: (0..points.len())
                    .map(|i| PlantState {
                        id: points.stable_id_at(i),
                        point: points.get(i),
                        attributes: points.attributes_at(i).copied(),
                    })
                    .collect(),
            };
            // A guarded canonical world fallback is intentionally used in this
            // first authoring model; PointSet inputs never stream via raster grids.
            let plan = StatePlan::new(
                ctx.spec,
                StateConfig {
                    years,
                    initial_reach_m: 0.,
                    interaction_reach_m: settings.interaction_m.max(1.),
                    dispersal_reach_m: if settings.seeds_per_parent > 0 {
                        settings.dispersal_m
                    } else {
                        0.
                    },
                    tile_size: 4097,
                    limits: StateLimits {
                        max_plants: settings.max_plants,
                        ..StateLimits::default()
                    },
                },
            )?;
            let progress = |f| ctx.report_progress(f * 0.8);
            points = simulate_state(
                &initial,
                &plan,
                &AnnualStep {
                    recruitment: &recruitment,
                    env,
                    species: config,
                    settings,
                    ctx,
                },
                None,
                Some(&progress),
            )?
            .to_point_set();
        }
        let canopy = solved(ctx, growth::canopy(&points, ctx.spec, 100., &FinalProgress(ctx)))?;
        let mut health = Grid::filled(ctx.spec, 0.);
        let mut counts = vec![0usize; ctx.spec.len()];
        for (i, p) in points.iter().enumerate() {
            let x = ctx
                .spec
                .column_at(f64::from(p.x_m))
                .round()
                .clamp(0., f64::from(ctx.spec.width - 1)) as usize;
            let y = ctx
                .spec
                .row_at(f64::from(p.y_m))
                .round()
                .clamp(0., f64::from(ctx.spec.height - 1)) as usize;
            let index = y * ctx.spec.width as usize + x;
            health.data[index] += points.attributes_at(i).and_then(|a| a.health).unwrap_or(0.);
            counts[index] += 1;
        }
        for (v, n) in health.data.iter_mut().zip(counts) {
            if n > 0 {
                *v /= n as f32;
            }
        }
        let recruitment = recruitment
            .into_inner()
            .map_err(|_| CoreError::Project("recruitment diagnostics failed".into()))?;
        let seed_limited = Grid::from_fn_indexed(ctx.spec, |i, _, _| {
            if canopy.cover.data[i] == 0. && recruitment[0].data[i] == 0. {
                field(ctx, "suitability").map_or(1., |g| g.data[i]).clamp(0., 1.)
            } else {
                0.
            }
        });
        let mut out = Outputs::new();
        for (name, grid) in [
            "seed_arrival",
            "rejected_habitat",
            "density_thinning",
            "established",
        ]
        .into_iter()
        .zip(recruitment)
        {
            put_mask(&mut out, name, grid);
        }
        out.insert("points".into(), Value::Points(Arc::new(points)));
        put_mask(&mut out, "canopy_cover", canopy.cover);
        put_scalar(&mut out, "canopy_height", canopy.height, FieldUnit::Metres);
        put_mask(&mut out, "light_at_ground", canopy.light);
        put_scalar(&mut out, "age_class", canopy.age, FieldUnit::UnitlessIndex);
        put_mask(&mut out, "health", health);
        put_mask(&mut out, "seed_limited", seed_limited);
        Ok(out)
    }
}

/// Merge independent populations, retaining species identities and attributes.
pub struct MergePlants(NodeSchema);
impl Default for MergePlants {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "vegetation.merge_plants".into(),
            type_version: 1,
            label: "Merge Plant Populations".into(),
            category: "Vegetation".into(),
            description:
                "Combine up to three plant populations on a fixed world grid, preserving exact IDs and \
physical attributes."
                    .into(),

            inputs: ["a", "b", "c"]
                .into_iter()
                .map(|k| PortDef::new(k, k, PortType::PointSet).optional())
                .collect(),
            outputs: vec![
                mask("density", "Point density"),
                PortDef::new("points", "Plants", PortType::PointSet),
            ],

            params: vec![ParamDef::metres(
                "analysis_detail_m",
                "Analysis detail",
                16.,
                1.,
                1024.,
            )],
            gpu: false,
        })
    }
}
impl NodeKind for MergePlants {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let tile = terrain_core::tiled::Tile {
            index: [0, 0],
            core: ctx.spec,
        };
        let mut assembler =
            terrain_core::ecosystem::PointAssembler::new(ctx.spec, ctx.world.size_m, StateLimits::default());
        for key in ["a", "b", "c"] {
            if let Some(points) = ctx.input(key).and_then(Value::points) {
                assembler.push(&tile, points)?;
            }
        }
        let points = assembler.finish()?.to_point_set();
        let density = points.rasterise(ctx.spec).map(|v| v.clamp(0., 1.));
        Ok(Outputs::from([
            ("density".into(), Value::Mask(Arc::new(density))),
            ("points".into(), Value::Points(Arc::new(points))),
        ]))
    }
}

pub struct Canopy(NodeSchema);
impl Default for Canopy {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "vegetation.canopy".into(),
            type_version: 1,
            label: "Canopy and Succession".into(),
            category: "Vegetation".into(),
            description:
                "Physical crowns produce optical cover, ground light, top canopy height and fixed age \
classes (under 5, 20, 80, or older). Unknown legacy dimensions produce no invented \
canopy."
                    .into(),

            inputs: vec![PortDef::new("plants", "Plants", PortType::PointSet).optional()],
            outputs: vec![
                mask("cover", "Canopy cover"),
                mask("light", "Ground light"),
                scalar("height", "Canopy height", FieldUnit::Metres),
                scalar("age_class", "Age class", FieldUnit::UnitlessIndex),
            ],

            params: vec![
                ParamDef::metres("analysis_detail_m", "Analysis detail", 16., 1., 1024.),
                ParamDef::metres("max_radius_m", "Maximum canopy radius", 100., 0., 100.),
            ],
            gpu: false,
        })
    }
}
impl NodeKind for Canopy {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn upsample(&self, port: &PortDef) -> terrain_core::Upsample {
        if port.key == "age_class" {
            terrain_core::Upsample::Nearest
        } else {
            terrain_core::Upsample::Bilinear
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let empty = PointSet::new(ctx.spec, "");
        let points = ctx
            .input("plants")
            .and_then(Value::points)
            .map_or(&empty, |p| p.as_ref());
        let canopy = solved(
            ctx,
            growth::canopy(points, ctx.spec, ctx.f64("max_radius_m"), &Progress(ctx)),
        )?;
        let mut out = Outputs::new();
        put_mask(&mut out, "cover", canopy.cover);
        put_mask(&mut out, "light", canopy.light);
        put_scalar(&mut out, "height", canopy.height, FieldUnit::Metres);
        put_scalar(&mut out, "age_class", canopy.age, FieldUnit::UnitlessIndex);
        Ok(out)
    }
}

struct FinalProgress<'a>(&'a EvalContext<'a>);
impl terrain_sim::Monitor for FinalProgress<'_> {
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
    fn report(&self, f: f32) {
        self.0.report_progress(0.8 + 0.2 * f);
    }
}
