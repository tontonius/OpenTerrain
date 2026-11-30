use super::*;
use crate::common::Progress;
use crate::kernels;
use terrain_core::{Gpu, NodeKind, Params};
use terrain_core::{GpuBuffer, GridSpec};
use terrain_sim::erosion::sediments::{self, FINE_CREEP_SLOPE, Grain, Plan, Pyramid, RATE};
use terrain_sim::erosion::thermal::{DIAGONAL_WEIGHT, EDGE_WEIGHT};

/// Iterations per GPU submission (two dispatches each).
const ITERATIONS_PER_SUBMIT: u32 = 64;

/// Pours a layer of loose material over the terrain and lets it settle at its
/// resting angle: `terrain_sim::erosion::sediments`, with a GPU kernel
/// (`shaders/sediments.comp`).
pub struct Sediments {
    schema: NodeSchema,
}

impl Default for Sediments {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "simulate.sediments".into(),
                type_version: 1,
                label: "Sediments".into(),
                category: "Simulate".into(),
                description: "Pours a thick layer of loose material (sand, scree, snow) over the terrain and \
                              lets it settle: it runs off slopes steeper than its resting angle and banks up \
                              in aprons at their feet and in hollows. Only the new material moves; the terrain \
                              under it is unchanged. Outputs the Height with the sediment and a Sediment mask \
                              of its thickness."
                    .into(),
                gpu: true,
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    // How much of the material falls at each point (white: all of it).
                    PortDef::new("mask", "Where it falls", PortType::Mask).optional(),
                ],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("sediment", "Sediment", PortType::Mask),
                ],
                params: vec![
                    ParamDef::choice(
                        "grain",
                        "Grain",
                        "fine",
                        &[("fine", "Fine"), ("bulky", "Bulky"), ("classic", "Classic")],
                    )
                    .describe(
                        "Fine also creeps slowly down slopes a little below its resting angle, giving smooth, rounded aprons. \
                         Bulky is coarser: steeper on average, with a resting angle that varies in clumps, \
                         so it heaps up. Classic settles plainly at the resting angle.",
                    ),
                    ParamDef::float("amount_m", "Amount", 20.0, 0.0, 500.0)
                        .unit("m")
                        .describe("Thickness of material poured in all, as an even layer before it settles."),
                    ParamDef::int("passes", "Passes", 4, 1, 16).describe(
                        "Rounds of pouring and settling. More rounds build fuller, layered aprons; one \
                         round lets everything slide at once.",
                    ),
                    ParamDef::float("angle_deg", "Resting angle", 33.0, 5.0, 60.0)
                        .unit("°")
                        .describe("The steepest slope the loose material holds (dry sand about 33°)."),
                    ParamDef::bool("grainy", "Grainy", false)
                        .describe("Vary the resting angle from sample to sample, for a granular surface."),
                    ParamDef::int("seed", "Seed", 0, 0, 999_999)
                        .describe("Change for a different variation of Bulky clumps and Grainy texture."),
                ],
            },
        }
    }
}

fn settings(ctx: &EvalContext) -> sediments::Settings {
    sediments::Settings {
        amount_m: ctx.f32("amount_m"),
        passes: ctx.i64("passes").clamp(1, 64) as u32,
        angle_deg: ctx.f32("angle_deg"),
        grain: match ctx.choice("grain").as_str() {
            "bulky" => Grain::Bulky,
            "classic" => Grain::Classic,
            _ => Grain::Fine,
        },
        grainy: ctx.bool("grainy"),
        seed: terrain_core::seed::derive(ctx.seed, ctx.i64("seed") as u64),
    }
}

/// The Sediment mask is half bright where the layer is as thick as the
/// amount poured.
fn half_mask(amount_m: f32) -> f32 {
    amount_m.max(0.01)
}

fn sediment_mask(thickness: Grid, amount_m: f32) -> Grid {
    let half = half_mask(amount_m);
    thickness.map(|v| v.max(0.0) / (half + v.max(0.0)))
}

impl NodeKind for Sediments {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        check_cancel(ctx)?;
        let terrain = ctx.input_grid("in")?.as_ref();
        let pour = ctx.input("mask").map(|v| v.grid().as_ref());
        let inputs = solved(ctx, Inputs::new(ctx.spec, terrain, pour, None))?;
        let s = settings(ctx);
        let out = solved(ctx, sediments::solve(&inputs, &s, &Progress(ctx)))?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("sediment".into(), mask(sediment_mask(out.thickness, s.amount_m))),
        ]))
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        let spec = ctx.spec;
        let [dx, dy] = spec.cell_size_m().map(|v| v as f32);
        // Unusual grids: let the CPU version report the problem.
        if !(0.01..=1.0e8).contains(&dx) || !(0.01..=1.0e8).contains(&dy) {
            return Err(CoreError::GpuUnsupported);
        }
        let s = settings(ctx);
        let bed = gpu.input(ctx, "in")?;
        let pour = gpu.optional_input(ctx, "mask")?;
        let dummy = gpu.dummy()?;
        let fine = Level::new(ctx, gpu, spec, &s, bed, pour.clone())?;
        ctx.report_progress(0.0);
        let loose = match Pyramid::new(spec) {
            None => {
                let loose = gpu.upload(&vec![0.0; spec.len()])?;
                fine.pour_and_settle(ctx, gpu, loose, (0.0, 0.99))?
            }
            Some(p) => {
                let resample = |src: &GpuBuffer, from: GridSpec, to: GridSpec, pass: u32| -> Result<Arc<GpuBuffer>> {
                    let out = gpu.alloc(to.len())?;
                    let params = Params::grid(to).u(4, pass).u(6, from.width).u(7, from.height).u(8, p.half);
                    gpu.dispatch_grid(&kernels::SEDIMENTS, &[src, &out, &dummy, &dummy, &dummy], &params, to)?;
                    Ok(out)
                };
                let bed = resample(&fine.bed, spec, p.coarse, 5)?;
                let pour = pour.as_ref().map(|m| resample(m, spec, p.coarse, 5)).transpose()?;
                let coarse = Level::new(ctx, gpu, p.coarse, &s, bed, pour)?;
                let loose = gpu.upload(&vec![0.0; p.coarse.len()])?;
                let loose = coarse.pour_and_settle(ctx, gpu, loose, (0.0, 0.8))?;
                let loose = resample(&loose, p.coarse, spec, 6)?;
                fine.settle(ctx, gpu, loose, p.refine_iterations, (0.8, 0.99))?
            }
        };
        let height = fine.finish(gpu, &loose, 3)?;
        let sediment = fine.finish(gpu, &loose, 4)?;
        gpu.flush()?;
        check_cancel(ctx)?;
        ctx.report_progress(1.0);
        Ok(Outputs::from([
            ("height".into(), gpu.value(PortType::Heightfield, spec, height)),
            ("sediment".into(), gpu.value(PortType::Mask, spec, sediment)),
        ]))
    }
}

/// One grid's buffers and kernel parameters on the GPU.
struct Level {
    spec: GridSpec,
    plan: Plan,
    params: Params,
    bed: Arc<GpuBuffer>,
    pour: Arc<GpuBuffer>,
    repose: Arc<GpuBuffer>,
    scale: Arc<GpuBuffer>,
    spare: Arc<GpuBuffer>,
    dummy: Arc<GpuBuffer>,
}

impl Level {
    fn new(
        ctx: &EvalContext,
        gpu: &Gpu,
        spec: GridSpec,
        s: &sediments::Settings,
        bed: Arc<GpuBuffer>,
        pour: Option<Arc<GpuBuffer>>,
    ) -> Result<Self> {
        let [dx, dy] = spec.cell_size_m().map(|v| v as f32);
        let plan = solved(ctx, Plan::new(spec, s))?;
        let params = Params::grid(spec)
            .u(5, pour.is_some() as u32)
            .f(0, dx)
            .f(1, dy)
            .f(2, (dx * dx + dy * dy).sqrt())
            .f(3, RATE)
            .f(4, plan.creep)
            .f(5, plan.per_pass_m)
            .f(6, EDGE_WEIGHT)
            .f(7, DIAGONAL_WEIGHT)
            .f(8, half_mask(s.amount_m))
            .f(9, FINE_CREEP_SLOPE);
        let dummy = gpu.dummy()?;
        Ok(Self {
            spec,
            repose: gpu.upload(&plan.repose)?,
            plan,
            params,
            bed,
            pour: pour.unwrap_or_else(|| dummy.clone()),
            scale: gpu.alloc(spec.len())?,
            spare: gpu.alloc(spec.len())?,
            dummy,
        })
    }

    /// Run `pass` reading `loose` into a new buffer.
    fn dispatch(&self, gpu: &Gpu, loose: &GpuBuffer, out: &GpuBuffer, aux: &GpuBuffer, pass: u32) -> Result<()> {
        gpu.dispatch_grid(
            &kernels::SEDIMENTS,
            &[loose, out, &self.bed, &self.repose, aux],
            &self.params.u(4, pass),
            self.spec,
        )
    }

    /// Every pass of the plan: pour, then settle.
    fn pour_and_settle(
        &self,
        ctx: &EvalContext,
        gpu: &Gpu,
        mut loose: Arc<GpuBuffer>,
        (from, to): (f32, f32),
    ) -> Result<Arc<GpuBuffer>> {
        let n = self.plan.passes as f32;
        for pass in 0..self.plan.passes {
            let poured = gpu.alloc(self.spec.len())?;
            self.dispatch(gpu, &loose, &poured, &self.pour, 2)?;
            let range = (from + (to - from) * pass as f32 / n, from + (to - from) * (pass + 1) as f32 / n);
            loose = self.settle(ctx, gpu, poured, self.plan.iterations_per_pass, range)?;
        }
        Ok(loose)
    }

    /// Settle `loose` for `iterations`, ping-ponging with a spare buffer.
    fn settle(
        &self,
        ctx: &EvalContext,
        gpu: &Gpu,
        loose: Arc<GpuBuffer>,
        iterations: u32,
        (from, to): (f32, f32),
    ) -> Result<Arc<GpuBuffer>> {
        let (mut a, mut b) = (loose, self.spare.clone());
        for done in 1..=iterations {
            self.dispatch(gpu, &a, &self.scale, &self.dummy, 0)?;
            self.dispatch(gpu, &a, &b, &self.scale, 1)?;
            std::mem::swap(&mut a, &mut b);
            if done.is_multiple_of(ITERATIONS_PER_SUBMIT) {
                gpu.flush()?;
                check_cancel(ctx)?;
                ctx.report_progress(from + (to - from) * done as f32 / iterations as f32);
            }
        }
        Ok(a)
    }

    /// Height (pass 3) or the Sediment mask (pass 4) from `loose`.
    fn finish(&self, gpu: &Gpu, loose: &GpuBuffer, pass: u32) -> Result<Arc<GpuBuffer>> {
        let out = gpu.alloc(self.spec.len())?;
        self.dispatch(gpu, loose, &out, &self.dummy, pass)?;
        Ok(out)
    }
}
