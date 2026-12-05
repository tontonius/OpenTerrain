use super::*;
use crate::common::Progress;
use crate::kernels;
use terrain_core::{Gpu, GpuBuffer, GridSpec, NodeKind, Params};
use terrain_sim::erosion::transport::{self, Constants, Output, Settings};
use terrain_sim::hydrology::drainage::resample;

/// Time steps per GPU flush (for progress and cancelling).
const STEPS_PER_FLUSH: u32 = 8;

const OUTPUTS: [(&str, &str, Output); 5] = [
    ("height", "Height", Output::Height),
    ("flow", "Water", Output::Flow),
    ("wear", "Wear", Output::Wear),
    ("deposition", "Deposition", Output::Deposition),
    ("sediment", "Sediment", Output::Sediment),
];

/// Water, momentum and sediment carried by stochastic particles: the
/// transport erosion of McDonald & Cordonnier (2026) in
/// `terrain_sim::erosion::transport`, kernel `shaders/transport.wgsl`.
pub struct Transport {
    schema: NodeSchema,
}

impl Default for Transport {
    fn default() -> Self {
        let outputs = OUTPUTS
            .iter()
            .map(|(k, l, o)| {
                let ty = if *o == Output::Height { PortType::Heightfield } else { PortType::Mask };
                PortDef::new(k, l, ty)
            })
            .collect();
        Self {
            schema: NodeSchema {
                type_id: "simulate.transport".into(),
                type_version: 1,
                label: "Transport Erosion".into(),
                category: "Simulate".into(),
                description: "Rivers with momentum: water, flow velocity and sediment are carried by many \
                              random particles, so rivers keep their inertia, meander and braid, and drop \
                              sediment in fans and deltas where they slow down. Runs on the GPU."
                    .into(),
                gpu: true,
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("mask", "Strength", PortType::Mask).optional(),
                    PortDef::new("hardness", "Rock hardness", PortType::Mask).optional(),
                    PortDef::new("uplift", "Uplift", PortType::Mask).optional(),
                ],
                outputs,
                params: vec![
                    ParamDef::float("duration_kyr", "Duration", 250.0, 0.0, 5000.0)
                        .unit("kyr")
                        .describe("Time simulated, in thousands of years. Zero leaves the terrain unchanged."),
                    ParamDef::int("time_steps", "Time steps", 1000, 10, 20_000)
                        .describe("Steps the duration is split into. Each runs every particle once."),
                    ParamDef::float("rainfall_m_yr", "Rainfall", 1.0, 0.0, 10.0).unit("m/yr"),
                    ParamDef::float("erosion", "Erosion strength", 30.0, 0.0, 10_000.0).scrub_curve(15.0).describe(
                        "Multiplies the paper's suspension coefficient. Erosion grows with velocity⁴ and \
                         finer detail sizes run deeper, faster water, so lower it at small detail sizes.",
                    ),
                    ParamDef::float("deposition", "Deposition", 0.001, 0.0, 1.0).scrub_curve(0.0005)
                        .unit("m/s")
                        .describe("How quickly slowing water drops its sediment. Higher values build fans and \
                                   braided channels closer to the source."),
                    ParamDef::float("friction", "Bed friction", 0.06, 0.001, 1.0).describe(
                        "Friction of the river bed. Lower values let rivers keep their momentum longer, \
                         so they meander more.",
                    ),
                    ParamDef::float("evaporation", "Evaporation", 0.0005, 0.0, 0.1).scrub_curve(0.00025)
                        .unit("1/s")
                        .describe("How quickly water is lost as it flows."),
                    ParamDef::float("uplift_mm_yr", "Uplift", 0.0, 0.0, 20.0)
                        .unit("mm/yr")
                        .describe("Tectonic uplift. Scaled by the Uplift mask."),
                    ParamDef::float("repose_deg", "Angle of repose", 37.0, 5.0, 89.0)
                        .unit("°")
                        .describe("Steepest slope loose material holds before sliding."),
                    ParamDef::float("landslide", "Landslides", 0.0, 0.0, 1.0)
                        .unit("m/yr")
                        .describe("Experimental. How fast slopes steeper than the angle of repose collapse, \
                                   per unit of extra slope; the paper uses 0.0025. The collapsed rock becomes \
                                   debris that slides downhill. Zero (with debris erosion zero) turns debris \
                                   flows off and slumping on."),
                    ParamDef::float("debris_erosion", "Debris erosion", 0.0, 0.0, 1.0).describe(
                        "Experimental. How strongly moving debris scours the slope beneath it, cutting \
                         the scars and chutes seen on steep mountain faces; the paper uses 0.01.",
                    ),
                    ParamDef::float("debris_deposition", "Debris deposition", 0.05, 0.0, 1.0).describe(
                        "How quickly slowing debris comes to rest. Higher values build shorter, steeper \
                         debris fans.",
                    ),
                    ParamDef::float("yield_kpa", "Debris yield stress", 20.0, 0.0, 5000.0)
                        .unit("kPa")
                        .describe("Stress debris must exceed to keep flowing and scouring. Lower values give \
                                   longer runouts and narrower scars lower down."),
                    ParamDef::float("samples_per_cell", "Particles per cell", 0.125, 0.01, 2.0)
                        .describe("Particles per cell and time step. More are smoother and slower."),
                    ParamDef::float("filter", "Smoothing in time", 0.1, 0.01, 1.0)
                        .describe("Blend of each step's estimate into the running fields. Lower is calmer."),
                    ParamDef::int("seed", "Seed", 0, 0, 999_999).describe("Change for a different variation."),
                    ParamDef::metres("detail_m", "Detail size", 8.0, 1.0, 1000.0).describe(
                        "Cell size the simulation runs at, in metres. Smaller is slower.",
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
        rainfall_m_yr: ctx.f64("rainfall_m_yr"),
        erosion: ctx.f64("erosion"),
        deposition: ctx.f64("deposition"),
        friction: ctx.f64("friction"),
        evaporation: ctx.f64("evaporation"),
        uplift_mm_yr: ctx.f64("uplift_mm_yr"),
        repose_deg: ctx.f64("repose_deg"),
        samples_per_cell: ctx.f64("samples_per_cell"),
        landslide: ctx.f64("landslide"),
        debris_erosion: ctx.f64("debris_erosion"),
        debris_deposition: ctx.f64("debris_deposition"),
        yield_kpa: ctx.f64("yield_kpa"),
        filter: ctx.f64("filter"),
        seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
        detail_m: ctx.f64("detail_m"),
    }
}

/// The kernel's parameter block (see `shaders/transport.wgsl`).
fn params(c: &Constants, flags: [bool; 3]) -> Params {
    let mut p = Params::default()
        .u(0, c.width)
        .u(1, c.height)
        .u(2, c.particles)
        .u(6, flags[0] as u32)
        .u(7, flags[1] as u32)
        .u(8, flags[2] as u32)
        .u(9, c.max_walk)
        .u(10, c.seed)
        .u(13, c.viscosity.to_bits())
        .u(14, c.inv_debris_t.to_bits())
        .u(15, c.debris as u32);
    for (i, v) in [
        c.dx,
        c.dy,
        c.friction,
        c.evaporation,
        c.deposition,
        c.k_step,
        c.dt_s,
        c.rain_ms,
        c.filter,
        c.uplift_step,
        c.tan_repose,
        c.particle_area,
        c.landslide_step,
        c.debris_erosion_t,
        c.debris_deposition_t,
        c.yield_stress,
    ]
    .into_iter()
    .enumerate()
    {
        p = p.f(i, v);
    }
    p
}

impl NodeKind for Transport {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(transport::sim_spec(ctx.spec.whole(), ctx.f64("detail_m")))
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
        let inputs = transport::Inputs {
            terrain: ctx.input_grid("in")?.as_ref(),
            strength: grid("mask"),
            hardness: grid("hardness"),
            uplift: grid("uplift"),
        };
        let out = solved(ctx, transport::solve(&inputs, &settings(ctx), &Progress(ctx)))?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("flow".into(), mask(out.flow)),
            ("wear".into(), mask(out.wear)),
            ("deposition".into(), mask(out.deposition)),
            ("sediment".into(), mask(out.sediment)),
        ]))
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        check_cancel(ctx)?;
        let spec = ctx.spec;
        let s = settings(ctx);
        let sim = transport::sim_spec(spec, s.detail_m);
        let same = sim == spec;
        let c = solved(ctx, Constants::new(&s, sim))?;
        let n = sim.len();

        let terrain = ctx.input_grid("in")?;
        let start = if same { terrain.data.clone() } else { resample(terrain, sim).data };
        let state = gpu.upload(&transport::initial_state(&c, &start))?;
        let sums = gpu.upload(&vec![0.0; transport::SUMS * n])?;
        let on_sim = |key: &str| -> Result<Option<Arc<GpuBuffer>>> {
            match ctx.input(key) {
                None => Ok(None),
                Some(v) if same => gpu.buffer_of(v).map(Some),
                Some(v) => gpu.upload(&resample(v.grid(), sim).data).map(Some),
            }
        };
        let (strength, hardness, uplift) = (on_sim("mask")?, on_sim("hardness")?, on_sim("uplift")?);
        let dummy = gpu.dummy()?;
        let scratch = gpu.dummy()?;
        let or_dummy = |b: &Option<Arc<GpuBuffer>>| b.clone().unwrap_or_else(|| dummy.clone());
        let (strength_b, hardness_b, uplift_b) = (or_dummy(&strength), or_dummy(&hardness), or_dummy(&uplift));
        let p = params(&c, [strength.is_some(), hardness.is_some(), uplift.is_some()]);
        let k = &kernels::TRANSPORT;
        let run = |pass: u32, step: u32, count: u32| -> Result<()> {
            gpu.dispatch_lines(
                k,
                &[&state, &sums, &strength_b, &hardness_b, &uplift_b, &dummy, &scratch],
                &p.u(4, pass).u(3, step),
                count,
            )
        };

        ctx.report_progress(0.0);
        let cells = n as u32;
        for step in 0..c.steps {
            run(0, step, cells)?;
            run(1, step, c.particles)?;
            if c.debris {
                run(6, step, c.particles)?;
            }
            run(2, step, cells)?;
            run(3, step, cells)?;
            run(4, step, cells)?;
            if (step + 1) % STEPS_PER_FLUSH == 0 {
                gpu.flush()?;
                check_cancel(ctx)?;
                ctx.report_progress((step + 1) as f32 / c.steps.max(1) as f32 * 0.98);
            }
        }

        let full = gpu.input(ctx, "in")?;
        let mut outputs = Outputs::new();
        for (key, _, which) in OUTPUTS {
            let out = gpu.alloc(spec.len())?;
            gpu.dispatch_lines(
                k,
                &[&state, &sums, &strength_b, &hardness_b, &uplift_b, &full, &out],
                &p.u(4, 5).u(5, which as u32).u(11, spec.width).u(12, spec.height),
                spec.len() as u32,
            )?;
            let ty = if which == Output::Height { PortType::Heightfield } else { PortType::Mask };
            outputs.insert(key.into(), gpu.value(ty, spec, out));
        }
        gpu.flush()?;
        check_cancel(ctx)?;
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}
