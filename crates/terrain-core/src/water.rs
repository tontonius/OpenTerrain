//! Water to draw over a terrain: the highest water level of the Lakes, Rivers
//! and Sea nodes upstream of the node shown, where it stands above the
//! terrain. Shared by `openterrain shot` and the editor.

use crate::error::Result;
use crate::eval::{EvalOptions, evaluate_node};
use crate::graph::{Graph, NodeId};
use crate::grid::GridSpec;
use crate::node::{NodeRegistry, Value};
use crate::world::World;

/// Water shallower than this (metres) counts as dry.
const WET_M: f32 = 0.02;

/// Water over a terrain, sample for sample.
#[derive(Clone, Debug)]
pub struct Water {
    /// The terrain with the water on top: draw this as the heightfield.
    pub surface: Vec<f32>,
    /// Metres of water above the terrain (0 = dry).
    pub depth: Vec<f32>,
    /// Share of the samples under water, 0..1.
    pub wet: f64,
    /// The nodes the water came from.
    pub sources: Vec<NodeId>,
}

/// The water over `shown`, the heightfield node `node` produced at `spec`, or
/// `None` when no water node upstream leaves any of it under water.
///
/// Each source is evaluated with `options`, so pass the cache the shown node
/// was evaluated with: the sources are upstream of it and come back from the
/// cache nearly free.
pub fn water_over(
    graph: &Graph,
    registry: &NodeRegistry,
    world: &World,
    spec: GridSpec,
    node: &str,
    shown: &Value,
    options: &EvalOptions,
) -> Result<Option<Water>> {
    let sources = graph.water_sources(registry, node);
    if sources.is_empty() {
        return Ok(None);
    }
    // Only now: reading a GPU result back costs a copy.
    let shown = shown.grid();
    let mut level = vec![f32::NEG_INFINITY; shown.data.len()];
    let mut used = Vec::new();
    for source in &sources {
        let out = evaluate_node(graph, registry, world, spec, source, options)?;
        let (Some(bed), Some(surface)) = (out.get("height"), out.get("water_surface")) else { continue };
        let (bed, surface) = (bed.grid(), surface.grid());
        if bed.data.len() != level.len() || surface.data.len() != level.len() {
            continue;
        }
        for ((l, &s), &b) in level.iter_mut().zip(&surface.data).zip(&bed.data) {
            if s > b + WET_M {
                *l = l.max(s);
            }
        }
        used.push(source.clone());
    }
    let depth: Vec<f32> = level.iter().zip(&shown.data).map(|(l, h)| (l - h).max(0.0)).collect();
    let wet = depth.iter().filter(|&&d| d > WET_M).count();
    if wet == 0 {
        return Ok(None);
    }
    let surface = shown.data.iter().zip(&depth).map(|(h, d)| h + d).collect();
    Ok(Some(Water { surface, depth, wet: wet as f64 / shown.data.len() as f64, sources: used }))
}
