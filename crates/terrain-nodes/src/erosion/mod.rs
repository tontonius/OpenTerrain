//! Erosion nodes: Hydraulic Erosion, Thermal Erosion and Rock Hardness. The
//! simulations are in `terrain_sim::erosion`.
mod fluvial;
mod hardness;
mod hydraulic;
mod multiscale;
mod sediments;
mod stream;
mod thermal;
mod transport;

pub use fluvial::Fluvial;
pub use hardness::RockHardness;
pub use hydraulic::Hydraulic;
pub use multiscale::Multiscale;
pub(crate) use multiscale::run_gpu as multiscale_gpu;
pub use sediments::Sediments;
pub use stream::Stream;
pub use thermal::Thermal;
pub use transport::Transport;

use std::sync::Arc;
use terrain_core::error::{CoreError, Result};
use terrain_core::{EvalContext, Grid, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};
use terrain_sim::erosion::Inputs;

use crate::common::solved;

fn schema(
    id: &str,
    label: &str,
    description: &str,
    masks: &[(&str, &str)],
    params: Vec<ParamDef>,
) -> NodeSchema {
    let mut outputs = vec![PortDef::new("height", "Height", PortType::Heightfield)];
    outputs.extend(
        masks
            .iter()
            .map(|(key, label)| PortDef::new(key, label, PortType::Mask)),
    );
    NodeSchema {
        type_id: id.into(),
        type_version: 1,
        label: label.into(),
        category: "Simulate".into(),
        description: description.into(),
        gpu: false,
        inputs: vec![
            PortDef::new("in", "Terrain", PortType::Heightfield),
            PortDef::new("mask", "Strength", PortType::Mask).optional(),
            PortDef::new("hardness", "Rock hardness", PortType::Mask).optional(),
        ],
        outputs,
        params,
    }
}

fn duration() -> ParamDef {
    ParamDef::float("duration_s", "Duration", 60.0, 0.0, 600.0)
        .unit("s")
        .describe("Simulation time. Zero leaves the terrain unchanged.")
}

fn check_cancel(ctx: &EvalContext) -> Result<()> {
    if ctx.is_cancelled() {
        Err(CoreError::Cancelled)
    } else {
        Ok(())
    }
}

/// The node's terrain, Strength and Rock hardness inputs, checked.
fn inputs<'a>(ctx: &'a EvalContext) -> Result<Inputs<'a>> {
    check_cancel(ctx)?;
    let terrain = ctx.input_grid("in")?.as_ref();
    let strength = ctx.input("mask").map(|v| v.grid().as_ref());
    let hardness = ctx.input("hardness").map(|v| v.grid().as_ref());
    solved(ctx, Inputs::new(ctx.spec, terrain, strength, hardness))
}

fn heightfield(grid: Grid) -> Value {
    Value::Heightfield(Arc::new(grid))
}

fn mask(grid: Grid) -> Value {
    Value::Mask(Arc::new(grid))
}
