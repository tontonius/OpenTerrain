use super::*;
use crate::common::Progress;
use crate::kernels;
use terrain_core::{Gpu, GpuBuffer, GridSpec, NodeKind, Params};
use terrain_sim::erosion::fluvial::{self, Constants, FLOW_PASSES, MaskKind, Settings};
use terrain_sim::hydrology::drainage::resample;

/// Passes per GPU flush (for progress and cancelling).
const PASSES_PER_FLUSH: u32 = 512;

/// Rivers carve valleys through layered rock: the GPU-first stream-power
/// model in `terrain_sim::erosion::fluvial`, kernel `shaders/fluvial.comp`.
pub struct Fluvial {
    schema: NodeSchema,
}

const MASKS: [(&str, &str, MaskKind); 5] = [
    ("flow", "Flow", MaskKind::Flow),
    ("wear", "Wear", MaskKind::Wear),
    ("deposition", "Deposition", MaskKind::Deposition),
    ("strata", "Strata", MaskKind::Strata),
    ("rock", "Rock hardness", MaskKind::Rock),
];

impl Default for Fluvial {
    fn default() -> Self {
        let mut outputs = vec![PortDef::new("height", "Height", PortType::Heightfield)];
        outputs.extend(MASKS.iter().map(|(k, l, _)| PortDef::new(k, l, PortType::Mask)));
        Self {
            schema: NodeSchema {
                type_id: "simulate.fluvial".into(),
                type_version: 1,
                label: "Fluvial Erosion".into(),
                category: "Simulate".into(),
                description: "Rivers carve valleys through layered rock over geological time. Water spreads \
                              over every downhill direction, so valleys follow the land rather than the grid. \
                              Hard layers resist rivers and stand as cliffs; soft layers wear and slump. \
                              Runs on the GPU."
                    .into(),
                gpu: true,
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("mask", "Strength", PortType::Mask).optional(),
                    PortDef::new("hardness", "Rock hardness", PortType::Mask).optional(),
                    PortDef::new("warp", "Strata offset", PortType::Heightfield).optional(),
                    PortDef::new("uplift", "Uplift", PortType::Mask).optional(),
                ],
                outputs,
                params: vec![
                    ParamDef::float("duration_kyr", "Duration", 300.0, 0.0, 5000.0)
                        .unit("kyr")
                        .describe("Time simulated, in thousands of years. Zero leaves the terrain unchanged."),
                    ParamDef::int("time_steps", "Time steps", 600, 10, 20_000)
                        .describe("Steps the duration is split into. More steps are slower but finer."),
                    ParamDef::float("erosion", "Erosion strength", 3.0, 0.0, 20.0)
                        .describe("How fast rivers cut. Multiplies the rock's erodibility."),
                    ParamDef::float("flow_concentration", "Channel focus", 2.0, 0.5, 8.0).describe(
                        "How strongly water gathers into the steepest path. Low values spread it over \
                         slopes; high values make sharp single channels.",
                    ),
                    ParamDef::float("channel_area_m2", "Channel threshold", 2_000.0, 0.0, 10_000_000.0).scrub_curve(1000.0)
                        .unit("m²")
                        .describe(
                            "Drained area where water starts cutting channels. Above it rivers carve valleys; \
                             below it slopes are shaped by creep and slumping. Larger values leave fewer, \
                             bigger valleys.",
                        ),
                    ParamDef::float("uplift_mm_yr", "Uplift", 0.0, 0.0, 20.0)
                        .unit("mm/yr")
                        .describe("Tectonic uplift, raising the land while rivers cut it. Scaled by the Uplift mask."),
                    ParamDef::float("creep_m2_yr", "Hillslope creep", 0.002, 0.0, 1.0).scrub_curve(0.001)
                        .unit("m²/yr")
                        .describe("Soil creep that rounds ridges and fills small rills."),
                    ParamDef::float("talus_soft_deg", "Soft rock angle", 40.0, 5.0, 80.0)
                        .unit("°")
                        .describe("Steepest slope soft rock and debris can hold."),
                    ParamDef::float("talus_hard_deg", "Hard rock angle", 72.0, 5.0, 89.0)
                        .unit("°")
                        .describe("Steepest slope hard rock can hold: the angle of its cliffs."),
                    ParamDef::float("strata", "Strata", 0.7, 0.0, 1.0)
                        .describe("How much the rock layers differ in hardness. Zero is uniform rock."),
                    ParamDef::metres("layer_thickness_m", "Layer thickness", 60.0, 1.0, 2000.0)
                        .describe("Vertical spacing of the rock layers."),
                    ParamDef::float("hard_fraction", "Hard share", 0.4, 0.0, 1.0)
                        .describe("Share of each layer that is hard rock."),
                    ParamDef::float("tilt_deg", "Layer dip", 0.0, 0.0, 60.0)
                        .unit("°")
                        .describe("How steeply the layers are tilted."),
                    ParamDef::float("tilt_azimuth_deg", "Dip direction", 0.0, 0.0, 360.0)
                        .unit("°")
                        .describe("Which way the layers dip."),
                    ParamDef::int("seed", "Seed", 0, 0, 999_999)
                        .describe("Change for different layer thicknesses and colours."),
                    ParamDef::metres("detail_m", "Detail size", 8.0, 1.0, 1000.0).describe(
                        "Cell size the rivers are simulated at, in metres. Smaller is slower. The result \
                         is the same at any preview or build resolution.",
                    ),
                ],
            },
        }
    }
}

fn settings(ctx: &EvalContext) -> Settings {
    Settings {
        duration_kyr: ctx.f64("duration_kyr"),
        time_steps: ctx.i64("time_steps").clamp(1, 100_000) as u32,
        erosion: ctx.f64("erosion"),
        flow_concentration: ctx.f64("flow_concentration"),
        channel_area_m2: ctx.f64("channel_area_m2"),
        uplift_mm_yr: ctx.f64("uplift_mm_yr"),
        creep_m2_yr: ctx.f64("creep_m2_yr"),
        talus_soft_deg: ctx.f64("talus_soft_deg"),
        talus_hard_deg: ctx.f64("talus_hard_deg"),
        strata: ctx.f64("strata"),
        layer_thickness_m: ctx.f64("layer_thickness_m"),
        hard_fraction: ctx.f64("hard_fraction"),
        tilt_deg: ctx.f64("tilt_deg"),
        tilt_azimuth_deg: ctx.f64("tilt_azimuth_deg"),
        seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
        detail_m: ctx.f64("detail_m"),
    }
}

/// The kernel's parameter block for `c` (see `shaders/fluvial.comp`).
fn params(c: &Constants, f: [bool; 4]) -> Params {
    let mut p = Params::default()
        .u(0, c.width)
        .u(1, c.height)
        .u(6, f[0] as u32)
        .u(7, f[1] as u32)
        .u(8, f[2] as u32)
        .u(9, f[3] as u32)
        .u(10, c.seed);
    for (i, v) in [
        c.dx,
        c.dy,
        c.diag,
        c.k_dt,
        c.flow_exp,
        c.tan_soft,
        c.tan_hard,
        c.creep,
        c.uplift_dt,
        c.strata,
        c.thickness,
        c.hard_fraction,
        c.tilt[0],
        c.tilt[1],
        c.uplift_dt * c.steps as f32,
        c.sqrt_channel,
    ]
    .into_iter()
    .enumerate()
    {
        p = p.f(i, v);
    }
    p
}

impl NodeKind for Fluvial {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(fluvial::sim_spec(ctx.spec.whole(), ctx.f64("detail_m")))
    }

    fn finish_tile(&self, ctx: &EvalContext, world: &terrain_core::WorldPass) -> Result<Outputs> {
        let mut outputs = Outputs::new();
        for port in &self.schema.outputs {
            if let Some(v) = world.outputs.get(&port.key) {
                let how = self.upsample(port);
                outputs.insert(port.key.clone(), terrain_core::node::upsample_value(ctx, world, v, &how)?);
            }
        }
        Ok(outputs)
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        check_cancel(ctx)?;
        let grid = |k: &str| ctx.input(k).map(|v| v.grid().as_ref());
        let inputs = fluvial::Inputs {
            terrain: ctx.input_grid("in")?.as_ref(),
            strength: grid("mask"),
            hardness: grid("hardness"),
            warp: grid("warp"),
            uplift: grid("uplift"),
        };
        let out = solved(ctx, fluvial::solve(&inputs, &settings(ctx), &Progress(ctx)))?;
        let mut outputs = Outputs::from([("height".into(), heightfield(out.height))]);
        for (key, grid) in [
            ("flow", out.flow),
            ("wear", out.wear),
            ("deposition", out.deposition),
            ("strata", out.strata),
            ("rock", out.rock),
        ] {
            outputs.insert(key.into(), mask(grid));
        }
        Ok(outputs)
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        check_cancel(ctx)?;
        let spec = ctx.spec;
        let s = settings(ctx);
        let sim = fluvial::sim_spec(spec, s.detail_m);
        let same = sim == spec;
        let c = solved(ctx, Constants::new(&s, sim))?;

        // Inputs on the simulation grid: straight from the GPU when the grids
        // match, else resampled on the CPU like the CPU version does.
        let on_sim = |key: &str| -> Result<Option<Arc<GpuBuffer>>> {
            match ctx.input(key) {
                None => Ok(None),
                Some(v) if same => gpu.buffer_of(v).map(Some),
                Some(v) => gpu.upload(&resample(v.grid(), sim).data).map(Some),
            }
        };
        let terrain = on_sim("in")?.ok_or_else(|| CoreError::MissingInput {
            node: ctx.node_id.into(),
            port: "in".into(),
        })?;
        let (strength, hardness, warp, uplift) = (on_sim("mask")?, on_sim("hardness")?, on_sim("warp")?, on_sim("uplift")?);
        let dummy = gpu.dummy()?;
        let or_dummy = |b: &Option<Arc<GpuBuffer>>| b.clone().unwrap_or_else(|| dummy.clone());
        let (strength_b, hardness_b, warp_b, uplift_b) =
            (or_dummy(&strength), or_dummy(&hardness), or_dummy(&warp), or_dummy(&uplift));
        let p = params(
            &c,
            [strength.is_some(), hardness.is_some(), warp.is_some(), uplift.is_some()],
        );

        let n = sim.len();
        let k = &kernels::FLUVIAL;
        let d = &dummy;
        let wsum = gpu.alloc(n)?;
        let mut area = gpu.upload(&vec![c.dx * c.dy; n])?;
        let mut height = terrain.clone();
        let start: Vec<f32> = {
            let g = ctx.input_grid("in")?;
            if same { g.data.clone() } else { resample(g, sim).data }
        };
        let mut water = gpu.upload(&fluvial::initial_surface(&c, &start))?;
        let mut passes = 0u32;
        let mut tick = |gpu: &Gpu, done: f32| -> Result<()> {
            passes += 1;
            if passes.is_multiple_of(PASSES_PER_FLUSH) {
                gpu.flush()?;
                check_cancel(ctx)?;
                ctx.report_progress(done);
            }
            Ok(())
        };
        // One pass each: lake filling, flow weights, drainage area.
        let fill = |height: &Arc<GpuBuffer>, water: &Arc<GpuBuffer>| -> Result<Arc<GpuBuffer>> {
            let next = gpu.alloc(n)?;
            gpu.dispatch_grid(k, &[height, water, d, d, d, d, d, &next], &p.u(4, 5), sim)?;
            Ok(next)
        };
        let weights = |water: &Arc<GpuBuffer>| -> Result<()> {
            gpu.dispatch_grid(k, &[water, d, d, d, d, d, d, &wsum], &p.u(4, 0), sim)
        };
        let drain = |water: &Arc<GpuBuffer>, area: &Arc<GpuBuffer>| -> Result<Arc<GpuBuffer>> {
            let next = gpu.alloc(n)?;
            gpu.dispatch_grid(k, &[water, &wsum, area, d, d, d, d, &next], &p.u(4, 1), sim)?;
            Ok(next)
        };

        ctx.report_progress(0.0);
        for _ in 0..c.warmup {
            water = fill(&height, &water)?;
            tick(gpu, 0.02)?;
        }
        weights(&water)?;
        for _ in 0..c.warmup {
            area = drain(&water, &area)?;
            tick(gpu, 0.05)?;
        }
        for step in 0..c.steps {
            for _ in 0..fluvial::FILL_PASSES {
                water = fill(&height, &water)?;
            }
            weights(&water)?;
            for _ in 0..FLOW_PASSES {
                area = drain(&water, &area)?;
            }
            let next = gpu.alloc(n)?;
            gpu.dispatch_grid(
                k,
                &[&height, &area, &strength_b, &hardness_b, &warp_b, &uplift_b, &water, &next],
                &p.u(4, 2),
                sim,
            )?;
            let carried = gpu.alloc(n)?;
            gpu.dispatch_grid(k, &[&next, &water, &height, d, d, &uplift_b, d, &carried], &p.u(4, 6), sim)?;
            water = carried;
            height = next;
            tick(gpu, 0.05 + 0.9 * (step + 1) as f32 / c.steps.max(1) as f32)?;
        }
        for _ in 0..fluvial::FILL_PASSES {
            water = fill(&height, &water)?;
        }

        let mut masks = Vec::new();
        for (key, _, kind) in MASKS {
            let out = gpu.alloc(n)?;
            gpu.dispatch_grid(
                k,
                &[&height, &terrain, &area, &hardness_b, &warp_b, &uplift_b, &water, &out],
                &p.u(4, 3).u(5, kind as u32),
                sim,
            )?;
            masks.push((key, out));
        }

        let mut outputs = Outputs::new();
        if same {
            outputs.insert("height".into(), gpu.value(PortType::Heightfield, spec, height));
            for (key, out) in masks {
                outputs.insert(key.into(), gpu.value(PortType::Mask, spec, out));
            }
        } else {
            let full_terrain = gpu.input(ctx, "in")?;
            let up = Params::grid(spec).u(4, 4).u(11, sim.width).u(12, sim.height);
            let full = gpu.alloc(spec.len())?;
            gpu.dispatch_grid(
                &kernels::FLUVIAL,
                &[&height, &terrain, &full_terrain, &dummy, &dummy, &dummy, &dummy, &full],
                &up.u(5, 0),
                spec,
            )?;
            outputs.insert("height".into(), gpu.value(PortType::Heightfield, spec, full));
            for (key, out) in masks {
                let full = gpu.alloc(spec.len())?;
                gpu.dispatch_grid(&kernels::FLUVIAL, &[&out, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &full], &up.u(5, 1), spec)?;
                outputs.insert(key.into(), gpu.value(PortType::Mask, spec, full));
            }
        }
        gpu.flush()?;
        check_cancel(ctx)?;
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}
