use super::*;
use crate::common::Progress;
use crate::kernels;
use terrain_core::{Gpu, NodeKind, Params};
use terrain_sim::erosion::thermal::{self, DIAGONAL_WEIGHT, EDGE_WEIGHT, Steps};

/// Time steps per GPU submission: short enough that no submission runs long
/// enough for the OS to reset the driver, long enough to keep the GPU busy.
const STEPS_PER_SUBMIT: usize = 64;

/// Material above the talus angle slides to its neighbours: the simulation in
/// `terrain_sim::erosion::thermal`, with a GPU kernel (`shaders/thermal.comp`).
pub struct Thermal {
    schema: NodeSchema,
}
impl Default for Thermal {
    fn default() -> Self {
        let mut schema = schema(
            "simulate.thermal",
            "Thermal Erosion",
            "Moves loose material down slopes steeper than the talus angle. Strength blocks transfer; hardness resists shedding.",
            &[("debris", "Debris / Talus")],
            vec![
                duration(),
                ParamDef::float("talus_angle_deg", "Talus angle", 35.0, 0.0, 89.0).unit("°"),
                ParamDef::float("diffusivity_m2_s", "Transport rate", 10.0, 0.0, 100.0)
                    .unit("m²/s")
                    .describe("Diffusivity of loose material above the talus angle."),
            ],
        );
        schema.gpu = true;
        Self { schema }
    }
}

fn settings(ctx: &EvalContext) -> thermal::Settings {
    thermal::Settings {
        duration_s: ctx.f64("duration_s"),
        talus_angle_deg: ctx.f32("talus_angle_deg"),
        diffusivity_m2_s: ctx.f32("diffusivity_m2_s"),
    }
}

impl NodeKind for Thermal {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let inputs = inputs(ctx)?;
        let out = solved(ctx, thermal::solve(&inputs, &settings(ctx), &Progress(ctx)))?;
        Ok(Outputs::from([
            ("height".into(), heightfield(out.height)),
            ("debris".into(), mask(out.debris)),
        ]))
    }

    fn evaluate_gpu(&self, ctx: &EvalContext, gpu: &Gpu) -> Result<Outputs> {
        let s = ctx.spec;
        let [dx, dy] = s.cell_size_m().map(|v| v as f32);
        // Unusual grids: let the CPU version report the problem.
        if !(0.01..=1.0e8).contains(&dx) || !(0.01..=1.0e8).contains(&dy) {
            return Err(CoreError::GpuUnsupported);
        }
        let Steps {
            talus,
            diffusivity,
            steps,
            dt,
        } = solved(ctx, Steps::new(&settings(ctx), dx, dy))?;
        let terrain = gpu.input(ctx, "in")?;
        let mask = gpu.optional_input(ctx, "mask")?;
        let hardness = gpu.optional_input(ctx, "hardness")?;
        let dummy = gpu.dummy()?;
        let buffers = [gpu.alloc(s.len())?, gpu.alloc(s.len())?];
        let p = Params::grid(s)
            .u(5, mask.is_some() as u32)
            .u(6, hardness.is_some() as u32)
            .f(0, dx)
            .f(1, dy)
            .f(2, talus)
            .f(3, diffusivity)
            .f(4, dt)
            .f(5, (dx * dx + dy * dy).sqrt())
            .f(6, EDGE_WEIGHT)
            .f(7, DIAGONAL_WEIGHT);
        let (mask, hardness) = (
            mask.as_ref().unwrap_or(&dummy),
            hardness.as_ref().unwrap_or(&dummy),
        );
        ctx.report_progress(0.0);
        let mut height = terrain.clone();
        for step in 0..steps {
            let next = &buffers[step % 2];
            gpu.dispatch_grid(
                &kernels::THERMAL,
                &[&height, next, mask, hardness, &dummy],
                &p.u(4, 0),
                s,
            )?;
            height = next.clone();
            if (step + 1) % STEPS_PER_SUBMIT == 0 {
                gpu.flush()?;
                check_cancel(ctx)?;
                ctx.report_progress((step + 1) as f32 / steps as f32 * 0.99);
            }
        }
        let debris = gpu.alloc(s.len())?;
        gpu.dispatch_grid(
            &kernels::THERMAL,
            &[&height, &debris, mask, hardness, &terrain],
            &p.u(4, 1),
            s,
        )?;
        gpu.flush()?;
        check_cancel(ctx)?;
        ctx.report_progress(1.0);
        Ok(Outputs::from([
            ("height".into(), gpu.value(PortType::Heightfield, s, height)),
            ("debris".into(), gpu.value(PortType::Mask, s, debris)),
        ]))
    }
}
