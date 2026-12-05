use super::*;
use crate::common::Progress;
use crate::kernels;
use terrain_core::{Gpu, GpuBuffer, GridSpec, NodeKind, Params};
use terrain_sim::erosion::multiscale::{self, Constants, Output, Settings};
use terrain_sim::hydrology::drainage::resample;

/// Passes per GPU flush (for progress and cancelling).
const PASSES_PER_FLUSH: u32 = 256;

const OUTPUTS: [(&str, &str, Output); 4] = [
    ("height", "Height", Output::Height),
    ("flow", "Flow", Output::Flow),
    ("wear", "Wear", Output::Wear),
    ("deposition", "Deposition", Output::Deposition),
];

/// Coarse-to-fine erosion after Schott et al. 2024:
/// `terrain_sim::erosion::multiscale`, kernel `shaders/multiscale.comp`.
pub struct Multiscale {
    schema: NodeSchema,
}

impl Default for Multiscale {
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
                type_id: "simulate.multiscale".into(),
                type_version: 1,
                label: "Multiscale Erosion".into(),
                category: "Simulate".into(),
                description: "Fast, clean erosion from coarse to fine: large valleys form first and smaller \
                              gullies branch off them at every finer scale, with talus slopes and sediment \
                              filling the valley floors. Deterministic; runs on the GPU."
                    .into(),
                gpu: true,
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("mask", "Strength", PortType::Mask).optional(),
                ],
                outputs,
                params: vec![
                    ParamDef::float("duration", "Duration", 0.3, 0.0, 10.0).scrub_curve(0.1).describe(
                        "How long erosion runs. Longer reshapes the terrain more; shorter keeps the \
                         original forms.",
                    ),
                    ParamDef::float("downcutting", "Downcutting", 0.25, 0.0, 20.0).scrub_curve(0.1)
                        .describe("How deeply water cuts into the terrain: deeper valleys and gullies."),
                    ParamDef::float("gully_depth", "Gully depth", 0.2, 0.0, 2.0).describe(
                        "How deeply the finest gullies cut compared with the big valleys: 1 cuts every \
                         scale alike; lower keeps the valleys and makes fine gullies shallower, \
                         higher deepens them. Scales in between are blended.",
                    ),
                    ParamDef::metres("erosion_scale_m", "Erosion scale", 1000.0, 20.0, 20_000.0).scrub_logarithmic().describe(
                        "Size of the largest erosion features, from fine gullies to wide ravines. Larger \
                         scales add coarser levels.",
                    ),
                    ParamDef::metres("detail_m", "Detail size", 4.0, 1.0, 1000.0).scrub_logarithmic().describe(
                        "Finest scale simulated (cell size in metres). Larger is faster and leaves fine \
                         detail to later nodes.",
                    ),
                    ParamDef::float("shape", "Shape", 0.7, 0.0, 20.0).scrub_curve(0.3).describe(
                        "How much slopes collapse to their angle of repose: low keeps sharp, original \
                         shapes, high rounds and reshapes peaks into talus.",
                    ),
                    ParamDef::float("repose_deg", "Angle of repose", 33.0, 5.0, 80.0)
                        .unit("°")
                        .describe("Steepest slope loose material holds."),
                    ParamDef::float("repose_variation", "Angle variation", 0.22, 0.0, 0.9).describe(
                        "How much the angle of repose varies with position and height. Breaks up uniform \
                         slopes and bands steep faces with altitude.",
                    ),
                    ParamDef::float("deposition", "Deposition", 0.05, 0.0, 10.0).scrub_curve(0.02).describe(
                        "How readily sediment settles in hollows and valley floors. Higher values fill \
                         closed hollows into flat-floored basins. Zero disables it.",
                    ),
                    ParamDef::int("seed", "Seed", 0, 0, 999_999).describe("Change for a different variation."),
                ],
            },
        }
    }
}

fn settings(ctx: &EvalContext) -> Settings {
    Settings {
        duration: ctx.f64("duration"),
        downcutting: ctx.f64("downcutting"),
        gully_depth: ctx.f64("gully_depth"),
        erosion_scale_m: ctx.f64("erosion_scale_m"),
        detail_m: ctx.f64("detail_m"),
        shape: ctx.f64("shape"),
        repose_deg: ctx.f64("repose_deg"),
        repose_variation: ctx.f64("repose_variation"),
        deposition: ctx.f64("deposition"),
        seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
    }
}

/// The kernel's parameter block for one level (see `shaders/multiscale.comp`).
fn params(c: &Constants, strength: bool) -> Params {
    let mut p = Params::default().u(0, c.width).u(1, c.height).u(6, c.seed).u(7, strength as u32);
    for (i, v) in [
        c.dx,
        c.dy,
        c.diag,
        c.k,
        c.matter,
        c.tan_repose,
        c.variation,
        c.deposition,
        c.rain,
        c.origin[0],
        c.origin[1],
    ]
    .into_iter()
    .enumerate()
    {
        p = p.f(i, v);
    }
    p
}

impl NodeKind for Multiscale {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        Some(multiscale::sim_spec(ctx.spec.whole(), &settings(ctx)))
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
        let terrain = ctx.input_grid("in")?;
        let strength = ctx.input("mask").map(|v| v.grid().clone());
        let out = solved(
            ctx,
            multiscale::solve(terrain.as_ref(), strength.as_deref(), &settings(ctx), &Progress(ctx)),
        )?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("flow".into(), mask(out.flow)),
            ("wear".into(), mask(out.wear)),
            ("deposition".into(), mask(out.deposition)),
        ]))
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        check_cancel(ctx)?;
        let terrain = ctx.input_grid("in")?;
        let full = gpu.input(ctx, "in")?;
        let strength = ctx.input("mask").map(|v| v.grid().clone());
        run_gpu(ctx, gpu, &settings(ctx), terrain.as_ref(), &full, strength.as_deref())
    }
}

/// Multiscale erosion of `terrain` on the GPU, with its outputs on
/// `ctx.spec`: `height`, `flow`, `wear` and `deposition`. `full` is
/// `terrain` on `ctx.spec`, already on the GPU: the fine detail the eroded
/// height is added back onto. Shared with the Mountain node's built-in
/// erosion.
pub(crate) fn run_gpu(
    ctx: &EvalContext,
    gpu: &Gpu,
    s: &Settings,
    terrain: &Grid,
    full: &Arc<GpuBuffer>,
    strength: Option<&Grid>,
) -> Result<Outputs> {
    {
        let spec = ctx.spec;
        let s = s.clone();
        let sim = multiscale::sim_spec(spec, &s);
        let levels = solved(ctx, multiscale::levels(&s, sim))?;
        let inputs = multiscale::level_inputs(terrain, &levels);
        let k = &kernels::MULTISCALE;
        let d = gpu.dummy()?;
        let total: u64 = levels.iter().map(|l| (l.erosion + l.thermal + l.deposition) as u64).sum::<u64>().max(1);
        let mut done = 0u64;
        let mut tick = |passes: &mut u32| -> Result<()> {
            *passes += 1;
            if (*passes).is_multiple_of(PASSES_PER_FLUSH) {
                gpu.flush()?;
                check_cancel(ctx)?;
                done += PASSES_PER_FLUSH as u64;
                ctx.report_progress((done as f32 / total as f32 * 0.98).min(0.98));
            }
            Ok(())
        };
        let mut passes = 0u32;

        ctx.report_progress(0.0);
        let mut prev: Option<(Constants, Arc<GpuBuffer>, Arc<GpuBuffer>)> = None;
        let mut flow = d.clone();
        let mut height = d.clone();
        let mut input_b = d.clone();
        for (l, level) in levels.iter().enumerate() {
            let c = Constants::for_level(&s, level);
            let n = level.spec.len();
            let input = gpu.upload(&inputs[l])?;
            let mask = match &strength {
                None => None,
                Some(m) if m.spec == level.spec => Some(gpu.upload(&m.data)?),
                Some(m) => Some(gpu.upload(&resample(m, level.spec).data)?),
            };
            let mask_b = mask.clone().unwrap_or_else(|| d.clone());
            let p = params(&c, mask.is_some());
            let mut z = match &prev {
                // Its own copy: the passes write to `z`, and `input` stays the
                // reference for this level's change.
                None => gpu.upload(&inputs[l])?,
                Some((pc, cz, cin)) => {
                    let next = gpu.alloc(n)?;
                    gpu.dispatch_grid(
                        k,
                        &[cz, cin, &input, d.as_ref(), d.as_ref(), d.as_ref(), d.as_ref(), &next],
                        &p.u(4, 6).u(11, pc.width).u(12, pc.height),
                        level.spec,
                    )?;
                    next
                }
            };
            let mut z2 = gpu.alloc(n)?;
            // Each cell's eight flow shares, computed once per pass and read by
            // its neighbours (the same values the CPU computes inline).
            let wts = gpu.alloc(8 * n)?;
            let zeros = vec![0.0f32; n];
            let (mut st, mut st2) = (gpu.upload(&zeros)?, gpu.alloc(n)?);
            for _ in 0..level.erosion {
                gpu.dispatch_grid(k, &[&z, &d, &d, &d, &d, &d, &d, &wts], &p.u(4, 9), level.spec)?;
                gpu.dispatch_grid(k, &[&z, &st, &d, &d, &wts, &d, &d, &st2], &p.u(4, 0), level.spec)?;
                gpu.dispatch_grid(k, &[&z, &st2, &d, &mask_b, &d, &d, &d, &z2], &p.u(4, 1), level.spec)?;
                std::mem::swap(&mut z, &mut z2);
                std::mem::swap(&mut st, &mut st2);
                tick(&mut passes)?;
            }
            flow = st.clone();
            let repose = gpu.alloc(n)?;
            if level.thermal > 0 {
                gpu.dispatch_grid(k, &[&z, &d, &d, &d, &d, &d, &d, &repose], &p.u(4, 10), level.spec)?;
            }
            for _ in 0..level.thermal {
                gpu.dispatch_grid(k, &[&z, &d, &d, &mask_b, &d, &repose, &d, &z2], &p.u(4, 2), level.spec)?;
                std::mem::swap(&mut z, &mut z2);
                tick(&mut passes)?;
            }
            let (mut st, mut st2) = (gpu.upload(&zeros)?, gpu.alloc(n)?);
            let (mut sed, mut sed2) = (gpu.upload(&zeros)?, gpu.alloc(n)?);
            for _ in 0..level.deposition {
                gpu.dispatch_grid(k, &[&z, &d, &d, &d, &d, &d, &d, &wts], &p.u(4, 9), level.spec)?;
                gpu.dispatch_grid(k, &[&z, &st, &d, &d, &wts, &d, &d, &st2], &p.u(4, 3), level.spec)?;
                gpu.dispatch_grid(k, &[&z, &st2, &sed, &d, &wts, &d, &d, &sed2], &p.u(4, 4), level.spec)?;
                gpu.dispatch_grid(k, &[&z, &st2, &sed, &mask_b, &wts, &d, &d, &z2], &p.u(4, 5), level.spec)?;
                std::mem::swap(&mut z, &mut z2);
                std::mem::swap(&mut st, &mut st2);
                std::mem::swap(&mut sed, &mut sed2);
                tick(&mut passes)?;
            }
            height = z.clone();
            input_b = input.clone();
            prev = Some((c, z, input));
        }

        let c = Constants::new(&s, sim);
        let p = params(&c, false);
        let to_full = Params { u: { let mut u = p.u; u[0] = spec.width; u[1] = spec.height; u }, ..p }
            .u(4, 8)
            .u(11, sim.width)
            .u(12, sim.height);
        let mut outputs = Outputs::new();
        for (key, _, which) in OUTPUTS {
            let out = gpu.alloc(spec.len())?;
            if which == Output::Height {
                gpu.dispatch_grid(k, &[&height, &input_b, full, &d, &d, &d, &d, &out], &to_full.u(5, 0), spec)?;
            } else {
                let m = gpu.alloc(sim.len())?;
                gpu.dispatch_grid(
                    k,
                    &[&height, &input_b, &flow, &d, &d, &d, &d, &m],
                    &p.u(4, 7).u(5, which as u32),
                    sim,
                )?;
                gpu.dispatch_grid(k, &[&m, &d, &d, &d, &d, &d, &d, &out], &to_full.u(5, 1), spec)?;
            }
            let ty = if which == Output::Height { PortType::Heightfield } else { PortType::Mask };
            outputs.insert(key.into(), gpu.value(ty, spec, out));
        }
        gpu.flush()?;
        check_cancel(ctx)?;
        ctx.report_progress(1.0);
        Ok(outputs)
    }
}
