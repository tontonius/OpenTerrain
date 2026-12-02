//! Water and hydrology nodes: flow, lakes, rivers, sea, snow and wetness.
//! The simulations are in `terrain_sim::hydrology`, `coast` and `snow`.

use std::sync::{Arc, Mutex, Weak};

use terrain_core::error::{CoreError, Result};
use terrain_core::{
    EvalContext, Grid, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value,
};
use terrain_sim::coast as sea;
use terrain_sim::hydrology::drainage::{Drainage, simulation_spec};
use terrain_sim::hydrology::{flow, lakes, rivers, wetness};
use terrain_sim::snow;

use crate::common::{Progress, solved};

fn fail(ctx: &EvalContext, message: &str) -> CoreError {
    CoreError::NodeFailed {
        node: ctx.node_id.into(),
        message: message.into(),
    }
}

/// The terrain input, checked to be finite.
fn terrain<'a>(ctx: &'a EvalContext) -> Result<&'a Grid> {
    let g = ctx.input_grid("in")?.as_ref();
    solved(ctx, terrain_sim::check_terrain(ctx.spec, g))?;
    Ok(g)
}

/// "Detail size": the fixed grid drainage is computed on.
fn detail_param(default: f64) -> ParamDef {
    ParamDef::metres("detail_m", "Detail size", default, 1.0, 1000.0).describe(
        "Cell size water is routed at, in metres: about the width of the smallest streams. Smaller is \
         slower. The result is the same at any preview or build resolution.",
    )
}

/// The terrain a world pass ran on.
fn world_terrain<'w>(ctx: &EvalContext, world: &'w terrain_core::WorldPass) -> Result<&'w Arc<Grid>> {
    world
        .inputs
        .get("in")
        .map(|v| v.grid())
        .ok_or_else(|| fail(ctx, "the world pass has no terrain"))
}

/// An analysis of a world pass's terrain (lakes, river courses), kept while
/// that terrain exists so every tile of a build shares one.
pub(crate) struct Memo<T> {
    slot: Mutex<Option<(Weak<Grid>, Arc<T>)>>,
}

impl<T> Default for Memo<T> {
    fn default() -> Self {
        Self {
            slot: Mutex::new(None),
        }
    }
}

impl<T> Memo<T> {
    fn get(&self, terrain: &Arc<Grid>, make: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((held, value)) = slot.as_ref()
            // Alive, so the same address is the same terrain.
            && held.upgrade().is_some_and(|g| Arc::ptr_eq(&g, terrain))
        {
            return Ok(value.clone());
        }
        let value = Arc::new(make()?);
        *slot = Some((Arc::downgrade(terrain), value.clone()));
        Ok(value)
    }
}

fn mask(grid: Grid) -> Value {
    Value::Mask(Arc::new(grid.map(|v| v.clamp(0.0, 1.0))))
}

/// A Heightfield output.
fn heightfield(grid: Grid) -> Value {
    Value::Heightfield(Arc::new(grid))
}

/// The Depth mask: water depth (`surface` − `bed`) over `range` metres, black
/// at the shore and white at `range` or deeper; 0 on dry ground.
fn depth_mask(surface: &Grid, bed: &Grid, range: f64) -> Value {
    let r = range.max(1.0e-3) as f32;
    let data = surface.data.iter().zip(&bed.data).map(|(s, b)| ((s - b) / r).clamp(0.0, 1.0)).collect();
    Value::Mask(Arc::new(Grid { spec: surface.spec, data }))
}

/// "Depth range": the depth shown white in the Depth mask.
fn depth_range_param(default: f64) -> ParamDef {
    ParamDef::metres("depth_range_m", "Depth range", default, 0.1, 10_000.0)
        .describe("Water depth shown as white in the Depth mask (shallower is darker), in metres.")
}

// ---- Lakes ------------------------------------------------------------------

/// Fill the terrain's depressions with water up to where each would spill.
pub struct Lakes {
    schema: NodeSchema,
    memo: Memo<lakes::Plan>,
}

impl Default for Lakes {
    fn default() -> Self {
        Self {
            memo: Memo::default(),
            schema: NodeSchema {
                type_id: "simulate.lakes".into(),
                type_version: 2,
                label: "Lakes".into(),
                category: "Simulate".into(),
                description:
                    "Fills hollows with water up to the level where each would overflow. Height is the \
                              lake bed (flattened by sediment), Water surface the lake level (the ground \
                              elsewhere), Lakes is white on water, Shore along the waterline, and Depth \
                              shades the water from the shore to Depth range."
                        .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("water_surface", "Water surface", PortType::Heightfield),
                    PortDef::new("lakes", "Lakes", PortType::Mask),
                    PortDef::new("shore", "Shore", PortType::Mask),
                    PortDef::new("depth", "Depth", PortType::Mask),
                ],
                params: vec![
                    ParamDef::metres("min_depth_m", "Min depth", 1.0, 0.0, 1000.0)
                        .describe("Hollows shallower than this at their deepest point stay dry."),
                    ParamDef::float("min_area_m2", "Min area", 5000.0, 0.0, 1.0e9)
                        .unit("m²")
                        .describe("Lakes smaller than this stay dry, so puddles don't clutter the map."),
                    ParamDef::float("infill", "Sediment infill", 0.3, 0.0, 1.0).describe(
                        "Share of each lake's depth filled with sediment, giving it a flat floor. \
                         0 keeps the original bed; 1 fills the lake to its surface.",
                    ),
                    ParamDef::metres("shore_width_m", "Shore width", 30.0, 0.0, 10_000.0)
                        .describe("Width of the Shore mask on each side of the waterline, in metres."),
                    depth_range_param(20.0),
                    detail_param(8.0),
                ],
                gpu: false,
            },
        }
    }
}

fn lake_settings(ctx: &EvalContext) -> lakes::Settings {
    lakes::Settings {
        min_depth_m: ctx.f64("min_depth_m"),
        min_area_m2: ctx.f64("min_area_m2"),
        infill: ctx.f64("infill"),
        shore_width_m: ctx.f64("shore_width_m"),
    }
}

fn lake_outputs(out: lakes::Output, depth_range: f64) -> Outputs {
    let depth = depth_mask(&out.water_surface, &out.height, depth_range);
    Outputs::from([
        ("depth".into(), depth),
        ("height".into(), heightfield(out.height)),
        ("water_surface".into(), heightfield(out.water_surface)),
        ("lakes".into(), mask(out.lakes)),
        ("shore".into(), mask(out.shore)),
    ])
}

impl NodeKind for Lakes {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    /// Version 2 only added the Depth output: old projects are unchanged.
    fn report_migration(&self, _: u32) -> bool {
        false
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(simulation_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }
    fn finish_reach(&self, ctx: &EvalContext) -> f64 {
        ctx.f64("shore_width_m") + 2.0 * crate::common::cell_m(ctx)
    }
    fn finish_tile(&self, ctx: &EvalContext, world: &terrain_core::WorldPass) -> Result<Outputs> {
        let t = terrain(ctx)?;
        let coarse = world_terrain(ctx, world)?;
        let s = lake_settings(ctx);
        let plan = self.memo.get(coarse, || {
            solved(ctx, lakes::plan(&Drainage::whole(coarse), &s, &Progress(ctx)))
        })?;
        Ok(lake_outputs(lakes::draw(ctx.spec, t, &plan, &s), ctx.f64("depth_range_m")))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        ctx.report_progress(0.0);
        let s = lake_settings(ctx);
        let drainage = Drainage::new(t, ctx.f64("detail_m"));
        let plan = solved(ctx, lakes::plan(&drainage, &s, &Progress(ctx)))?;
        let outputs = lake_outputs(lakes::draw(ctx.spec, t, &plan, &s), ctx.f64("depth_range_m"));
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}

// ---- Rivers -----------------------------------------------------------------

/// Carve river channels where enough water collects.
pub struct Rivers {
    schema: NodeSchema,
    memo: Memo<Vec<rivers::Reach>>,
}

impl Default for Rivers {
    fn default() -> Self {
        Self {
            memo: Memo::default(),
            schema: NodeSchema {
                type_id: "simulate.rivers".into(),
                type_version: 2,
                label: "Rivers".into(),
                category: "Simulate".into(),
                description: "Carves river channels where the water draining through a point exceeds Source \
                              area, widening and deepening downstream. Rivers run to the world's edges, \
                              crossing hollows at their spill level. Outputs the carved Height, the Water \
                              surface, the River mask, a Riverbank mask and Depth (white at Depth)."
                    .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("water_surface", "Water surface", PortType::Heightfield),
                    PortDef::new("river", "River", PortType::Mask),
                    PortDef::new("riverbank", "Riverbank", PortType::Mask),
                    PortDef::new("depth", "Depth", PortType::Mask),
                ],
                params: vec![
                    ParamDef::float("source_area_km2", "Source area", 0.5, 0.001, 10_000.0)
                        .unit("km²")
                        .describe(
                            "Area that must drain through a point before a river starts there. Smaller \
                             values give more, smaller streams.",
                        ),
                    ParamDef::metres("width_m", "Width", 40.0, 0.1, 5000.0).describe(
                        "Width of the largest rivers (draining 1000 × Source area), in metres. Streams \
                         start at a tenth of this.",
                    ),
                    ParamDef::metres("depth_m", "Depth", 4.0, 0.0, 500.0)
                        .describe("Depth of the largest rivers below their water surface, in metres."),
                    ParamDef::metres("bank_width_m", "Bank width", 20.0, 0.0, 5000.0)
                        .describe("Width of the sloping bank beside each river, and of the Riverbank mask."),
                    ParamDef::metres("meander_m", "Meander", 30.0, 0.0, 1000.0).describe(
                        "How far rivers wander from the valley line, in metres, in bends about 12 times as \
                         long. 0 follows the drainage exactly.",
                    ),
                    detail_param(8.0),
                ],
                gpu: false,
            },
        }
    }
}

fn river_settings(ctx: &EvalContext) -> rivers::Settings {
    rivers::Settings {
        source_area_km2: ctx.f64("source_area_km2"),
        width_m: ctx.f64("width_m"),
        depth_m: ctx.f64("depth_m"),
        bank_width_m: ctx.f64("bank_width_m"),
        meander_m: ctx.f64("meander_m"),
    }
}

fn river_outputs(out: rivers::Output, depth_range: f64) -> Outputs {
    let depth = depth_mask(&out.water_surface, &out.height, depth_range);
    Outputs::from([
        ("depth".into(), depth),
        ("height".into(), heightfield(out.height)),
        ("water_surface".into(), heightfield(out.water_surface)),
        ("river".into(), mask(out.river)),
        ("riverbank".into(), mask(out.riverbank)),
    ])
}

impl NodeKind for Rivers {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    /// Version 2 only added the Depth output: old projects are unchanged.
    fn report_migration(&self, _: u32) -> bool {
        false
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(simulation_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }
    fn finish_tile(&self, ctx: &EvalContext, world: &terrain_core::WorldPass) -> Result<Outputs> {
        let t = terrain(ctx)?;
        let coarse = world_terrain(ctx, world)?;
        let s = river_settings(ctx);
        let reaches = self.memo.get(coarse, || {
            solved(
                ctx,
                rivers::plan(&Drainage::whole(coarse), &s, ctx.seed, &Progress(ctx)),
            )
        })?;
        Ok(river_outputs(rivers::draw(ctx.spec, t, &reaches, &s), s.depth_m))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        ctx.report_progress(0.0);
        let s = river_settings(ctx);
        let drainage = Drainage::new(t, ctx.f64("detail_m"));
        let reaches = solved(ctx, rivers::plan(&drainage, &s, ctx.seed, &Progress(ctx)))?;
        ctx.report_progress(0.4);
        let outputs = river_outputs(rivers::draw(ctx.spec, t, &reaches, &s), s.depth_m);
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}

// ---- Sea --------------------------------------------------------------------

/// Flood everything below sea level (that the sea can reach) and shape the coast.
pub struct Sea {
    schema: NodeSchema,
}

impl Default for Sea {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "simulate.sea".into(),
                type_version: 3,
                label: "Sea".into(),
                category: "Simulate".into(),
                description: "Floods the terrain below Sea level from the world's edges and wears the coast \
                              into a beach Shore width wide, rising to Beach height, with land behind it cut \
                              back into sea cliffs. Outputs the coast-worn Height, the Water surface, the Sea \
                              mask, a Shallows mask (fading with depth), a Shoreline mask and Depth \
                              (white at Depth range)."
                    .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("water_surface", "Water surface", PortType::Heightfield),
                    PortDef::new("sea", "Sea", PortType::Mask),
                    PortDef::new("shallow", "Shallows", PortType::Mask),
                    PortDef::new("shoreline", "Shoreline", PortType::Mask),
                    PortDef::new("depth", "Depth", PortType::Mask),
                ],
                params: vec![
                    ParamDef::metres("sea_level_m", "Sea level", 200.0, -10_000.0, 20_000.0)
                        .describe("Height of the sea surface, in metres."),
                    ParamDef::bool("from_edges", "Only from edges", true).describe(
                        "Flood only ground the sea can reach from the world's edges. Off: everything below \
                         sea level is sea, even inland hollows.",
                    ),
                    ParamDef::metres("shallow_depth_m", "Shallows depth", 30.0, 0.1, 10_000.0)
                        .describe("Depth at which the Shallows mask fades to black."),
                    depth_range_param(100.0),
                    ParamDef::metres("shore_width_m", "Shore width", 60.0, 0.0, 10_000.0).describe(
                        "Width of the beach, inland from the waterline, and of the Shoreline mask on each \
                         side of it.",
                    ),
                    ParamDef::metres("beach_height_m", "Beach height", 10.0, 0.0, 1000.0).describe(
                        "Height of the beach's inner edge above sea level. Land higher than that behind \
                         the beach is cut back into a sea cliff.",
                    ),
                    ParamDef::float("coastal_erosion", "Coastal erosion", 0.6, 0.0, 1.0).describe(
                        "How much the coast is worn to the beach and cliff: 0 leaves it unchanged, 1 cuts \
                         it fully.",
                    ),
                    ParamDef::bool("legacy_beaches", "Version 1 beaches", false).describe(
                        "Sea version 1's beaches, which only lowered land just above the sea slightly. Set \
                         on projects saved with that version so they keep their results.",
                    ),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Sea {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    /// Version 1 projects keep their beaches.
    fn migrate(
        &self,
        from_version: u32,
        params: &mut std::collections::BTreeMap<String, terrain_core::ParamValue>,
    ) -> Result<()> {
        if from_version < 2 {
            params.insert("legacy_beaches".into(), terrain_core::ParamValue::Bool(true));
        }
        Ok(())
    }
    fn report_migration(&self, _: u32) -> bool {
        false
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        let s = sea::Settings {
            sea_level_m: ctx.f32("sea_level_m"),
            from_edges: ctx.bool("from_edges"),
            shallow_depth_m: ctx.f32("shallow_depth_m"),
            shore_width_m: ctx.f64("shore_width_m"),
            beach_height_m: ctx.f32("beach_height_m"),
            coastal_erosion: ctx.f32("coastal_erosion"),
            legacy_beaches: ctx.bool("legacy_beaches"),
        };
        let out = solved(ctx, sea::solve(t, &s, &Progress(ctx)))?;
        let depth = depth_mask(&out.water_surface, &out.height, ctx.f64("depth_range_m"));
        Ok(Outputs::from([
            ("depth".into(), depth),
            ("height".into(), heightfield(out.height)),
            ("water_surface".into(), heightfield(out.water_surface)),
            ("sea".into(), mask(out.sea)),
            ("shallow".into(), mask(out.shallow)),
            ("shoreline".into(), mask(out.shoreline)),
        ]))
    }
}

// ---- Snow -------------------------------------------------------------------

/// Snow cover by altitude, slope and aspect, with melt.
pub struct Snow {
    schema: NodeSchema,
}

impl Default for Snow {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "simulate.snow".into(),
                type_version: 1,
                label: "Snow".into(),
                category: "Simulate".into(),
                description:
                    "Snow settles above the Snow line, lower on slopes facing away from the sun, and \
                              slides off cliffs; Melt clears thin snow first. Outputs the snow-covered \
                              Height and the Snow mask."
                        .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("snow", "Snow", PortType::Mask),
                ],
                params: vec![
                    ParamDef::metres("snow_line_m", "Snow line", 1200.0, -10_000.0, 20_000.0)
                        .describe("Height above which snow settles, in metres."),
                    ParamDef::metres("transition_m", "Transition", 250.0, 0.0, 10_000.0)
                        .describe("Height over which snow thins out around the snow line."),
                    ParamDef::float("max_slope_deg", "Max slope", 45.0, 0.0, 90.0)
                        .unit("°")
                        .describe("Snow slides off ground steeper than this."),
                    crate::common::angle_param(
                        "shade_direction_deg",
                        "Shaded side",
                        270.0,
                        "Direction the shaded slopes face (away from the sun). 270° is up in the 2D view.",
                    ),
                    ParamDef::metres("shade_m", "Shade effect", 250.0, 0.0, 10_000.0).describe(
                        "How much lower the snow line is on slopes facing the shaded side (and higher on \
                         sunny ones), in metres.",
                    ),
                    ParamDef::float("melt", "Melt", 0.2, 0.0, 1.0)
                        .describe("Clears thin snow first. 1 melts everything."),
                    ParamDef::metres("depth_m", "Depth", 2.0, 0.0, 100.0)
                        .describe("Depth of full snow cover, added to the height, in metres."),
                    ParamDef::metres("smoothing_m", "Smoothing", 20.0, 0.0, 1000.0)
                        .describe("Softens the snow cover's edges over this distance, in metres."),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Snow {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        let smoothing = ctx.f64("smoothing_m").max(0.0);
        terrain_core::Reach::Local(crate::common::blur_reach(smoothing) + crate::common::cell_m(ctx))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        let s = snow::Settings {
            snow_line_m: ctx.f32("snow_line_m"),
            transition_m: ctx.f32("transition_m"),
            max_slope_deg: ctx.f32("max_slope_deg"),
            shade_direction_deg: ctx.f64("shade_direction_deg"),
            shade_m: ctx.f32("shade_m"),
            melt: ctx.f32("melt"),
            depth_m: ctx.f32("depth_m"),
            smoothing_m: ctx.f64("smoothing_m"),
        };
        let out = snow::solve(t, &s);
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("snow".into(), mask(out.snow)),
        ]))
    }
}

// ---- Snowfield --------------------------------------------------------------

/// Snow depth at which the Snow mask is full white, metres.
const FULL_COVER_M: f32 = 1.0;

/// Thick snow built up in cascades: `terrain_sim::snowfield`.
pub struct Snowfield {
    schema: NodeSchema,
}

impl Default for Snowfield {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "simulate.snowfield".into(),
                type_version: 1,
                label: "Snowfield".into(),
                category: "Simulate".into(),
                description: "Builds up thick snow over several Cascades (periods of snowfall). Snow steeper \
                              than the Slip-off angle flows downhill for the Duration, stopping in piles with \
                              steep fronts that later cascades stack on; settling smooths it into a blanket \
                              that buries small detail, so only steep rock shows. Outputs the snowy Height, a \
                              Snow mask, a Depth mask and a Rock mask (where no snow covers the ground)."
                    .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("snow", "Snow", PortType::Mask),
                    PortDef::new("depth", "Depth", PortType::Mask),
                    PortDef::new("rock", "Rock", PortType::Mask),
                ],
                params: vec![
                    ParamDef::int("cascades", "Cascades", 4, 1, 16).describe(
                        "Periods of snowfall, each stacking on the last. More cascades build deeper, layered \
                         snow and take longer.",
                    ),
                    ParamDef::metres("intensity_m", "Intensity", 5.0, 0.0, 500.0).describe(
                        "Snow that lands in each cascade, in metres. More covers more of the terrain.",
                    ),
                    ParamDef::float("duration", "Duration", 0.4, 0.0, 1.0).describe(
                        "How long each cascade's snow flows: longer runs further down the slopes and builds \
                         deeper piles.",
                    ),
                    ParamDef::float("taper", "Taper", 0.0, 0.0, 0.9)
                        .describe("Each cascade drops this much less snow than the one before, shortening the flows."),
                    ParamDef::float("settle", "Settle", 0.3, 0.0, 1.0)
                        .describe("How much the snow smooths into a blanket over the detail beneath."),
                    ParamDef::metres("snow_line_m", "Snow line", 200.0, -10_000.0, 20_000.0)
                        .describe("Height above which snow falls, in metres."),
                    ParamDef::metres("transition_m", "Transition", 300.0, 0.0, 10_000.0)
                        .describe("Height over which snowfall fades in around the snow line."),
                    ParamDef::float("slip_angle_deg", "Slip-off angle", 40.0, 5.0, 80.0).unit("°").describe(
                        "Snow flows off slopes steeper than this. High angles keep snow on all but the \
                         steepest rock.",
                    ),
                    ParamDef::metres("adhesion_m", "Adhered snow", 0.5, 0.0, 100.0).describe(
                        "Snow that stays put, in metres, on slopes up to a little steeper than the slip-off \
                         angle. Higher keeps lips of snow on cliff edges; cliff faces still shed theirs.",
                    ),
                    ParamDef::float("sharp", "Sharp buildup", 0.5, 0.0, 1.0).describe(
                        "Deep snow holds steeper than thin snow, so piles end in crisp walls and lips over \
                         cliff edges.",
                    ),
                    ParamDef::float("melt", "Melt", 0.0, 0.0, 1.0).describe(
                        "Share of each cascade's snow that melts, evenly everywhere. Thin snow clears first; \
                         small values already have a large effect.",
                    ),
                    ParamDef::metres("flows_depth_m", "Flows depth", 1.5, 0.0, 50.0).describe(
                        "Depth of the fine furrows cut down the fall line where snow drains off steep slopes, \
                         in metres. 0 for none.",
                    ),
                    ParamDef::float("surface", "Surface details", 0.1, 0.0, 1.0)
                        .describe("Crumpled detail on the snow surface."),
                    ParamDef::float("wind", "Wind", 0.0, 0.0, 1.0)
                        .describe("How much more snow lands on slopes facing away from the wind."),
                    crate::common::angle_param(
                        "wind_direction_deg",
                        "Wind towards",
                        0.0,
                        "Direction the wind blows towards; snow loads the slopes facing it.",
                    ),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Snowfield {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        let s = terrain_sim::snowfield::Settings {
            cascades: ctx.i64("cascades").clamp(1, 64) as u32,
            intensity_m: ctx.f32("intensity_m"),
            duration: ctx.f32("duration"),
            taper: ctx.f32("taper"),
            settle: ctx.f32("settle"),
            snow_line_m: ctx.f32("snow_line_m"),
            transition_m: ctx.f32("transition_m"),
            slip_angle_deg: ctx.f32("slip_angle_deg"),
            adhesion_m: ctx.f32("adhesion_m"),
            sharp: ctx.f32("sharp"),
            melt: ctx.f32("melt"),
            wind: ctx.f32("wind"),
            wind_direction_deg: ctx.f64("wind_direction_deg"),
            flows_depth_m: ctx.f32("flows_depth_m"),
            surface: ctx.f32("surface"),
            seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
        };
        let out = solved(ctx, terrain_sim::snowfield::solve(t, &s, &Progress(ctx)))?;
        let half = (s.intensity_m * s.cascades as f32).max(0.01);
        let snow = out.depth.map(|d| terrain_core::ops::smoothstep(0.0, FULL_COVER_M, d));
        let rock = snow.map(|c| 1.0 - c);
        let depth = out.depth.map(|d| d.max(0.0) / (half + d.max(0.0)));
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("snow".into(), mask(snow)),
            ("depth".into(), mask(depth)),
            ("rock".into(), mask(rock)),
        ]))
    }
}

// ---- Wetness ----------------------------------------------------------------

/// How damp the ground is, from drainage and nearness to water.
pub struct Wetness {
    schema: NodeSchema,
}

impl Default for Wetness {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "data.wetness".into(),
                type_version: 1,
                label: "Wetness".into(),
                category: "Data".into(),
                description: "How damp the ground is, for placing vegetation: white where water collects \
                              (large drained area on gentle ground) and near water. Water is the Water mask \
                              if connected (e.g. a River, Lakes or Sea mask), plus streams. Water distance \
                              is black at the water, white Reach metres away."
                    .into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("water", "Water", PortType::Mask).optional(),
                ],
                outputs: vec![
                    PortDef::new("wetness", "Wetness", PortType::Mask),
                    PortDef::new("water_distance", "Water distance", PortType::Mask),
                ],
                params: vec![
                    ParamDef::metres("reach_m", "Reach", 150.0, 1.0, 100_000.0)
                        .describe("How far from water the ground stays damp, in metres."),
                    ParamDef::float("stream_area_km2", "Stream area", 0.5, 0.001, 100_000.0)
                        .unit("km²")
                        .describe("Drained area at which a stream counts as water."),
                    detail_param(8.0),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Wetness {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(simulation_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        ctx.report_progress(0.0);
        let s = wetness::Settings {
            reach_m: ctx.f64("reach_m"),
            stream_area_km2: ctx.f64("stream_area_km2"),
            detail_m: ctx.f64("detail_m"),
        };
        let water = ctx.input("water").map(|v| v.grid().as_ref());
        let out = solved(ctx, wetness::solve(t, water, &s, &Progress(ctx)))?;
        Ok(Outputs::from([
            ("wetness".into(), mask(out.wetness)),
            ("water_distance".into(), mask(out.water_distance)),
        ]))
    }
}

// ---- Flow -------------------------------------------------------------------

/// Flow accumulation, flow direction and drainage basins.
pub struct Flow {
    schema: NodeSchema,
}

impl Default for Flow {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "data.flow".into(),
                type_version: 1,
                label: "Flow".into(),
                category: "Data".into(),
                description: "Where rain would run: Flow is bright along streams and rivers (the area \
                              draining through each point, on a log scale), Direction is the way water \
                              flows (0..1 = 0..360°, 0° = +X), and Basins gives each drainage basin its own \
                              value. Pits fill until they spill; water leaves at the world's edges."
                    .into(),
                inputs: vec![PortDef::new("in", "Terrain", PortType::Heightfield)],
                outputs: vec![
                    PortDef::new("accumulation", "Flow", PortType::Mask),
                    PortDef::new("direction", "Direction", PortType::Mask),
                    PortDef::new("basins", "Basins", PortType::Mask),
                ],
                params: vec![
                    ParamDef::choice(
                        "method",
                        "Method",
                        "dinf",
                        &[("dinf", "D-infinity (smooth)"), ("d8", "D8 (single path)")],
                    )
                    .describe(
                        "D-infinity splits water between two downhill neighbours, so flow spreads on open \
                         slopes; D8 sends it all one way, giving sharp single-cell streams.",
                    ),
                    detail_param(8.0),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Flow {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(simulation_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }
    fn upsample(&self, output: &PortDef) -> terrain_core::Upsample {
        match output.key.as_str() {
            "direction" | "basins" => terrain_core::Upsample::Nearest,
            _ => terrain_core::Upsample::Bilinear,
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = terrain(ctx)?;
        ctx.report_progress(0.0);
        let s = flow::Settings {
            d_inf: ctx.choice("method") == "dinf",
            detail_m: ctx.f64("detail_m"),
        };
        let out = solved(ctx, flow::solve(t, &s, &Progress(ctx)))?;
        let outputs = Outputs::from([
            ("accumulation".into(), mask(out.accumulation)),
            ("direction".into(), mask(out.direction)),
            ("basins".into(), mask(out.basins)),
        ]);
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}
