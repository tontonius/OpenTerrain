//! Snow to draw on a terrain: the Snow masks of the snow nodes (Snow,
//! Snowfield) upstream of the node shown, combined. Shared by
//! `openterrain shot` and the editor.

use crate::error::Result;
use crate::eval::{EvalOptions, evaluate_node};
use crate::graph::{Graph, NodeId};
use crate::grid::GridSpec;
use crate::node::NodeRegistry;
use crate::world::World;

/// Snow on a terrain, sample for sample.
#[derive(Clone, Debug)]
pub struct Snow {
    /// How fully snow covers each sample, 0..1.
    pub cover: Vec<f32>,
    /// The nodes the snow came from.
    pub sources: Vec<NodeId>,
}

/// The snow on the terrain `node` produces at `spec` (`len` samples), or
/// `None` when no snow node upstream covers any of it.
///
/// Pass the cache the shown node was evaluated with: the sources are
/// upstream of it and come back from the cache nearly free.
pub fn snow_over(
    graph: &Graph,
    registry: &NodeRegistry,
    world: &World,
    spec: GridSpec,
    node: &str,
    len: usize,
    options: &EvalOptions,
) -> Result<Option<Snow>> {
    let sources = graph.snow_sources(registry, node);
    if sources.is_empty() {
        return Ok(None);
    }
    let mut cover = vec![0.0f32; len];
    let mut used = Vec::new();
    for source in &sources {
        let out = evaluate_node(graph, registry, world, spec, source, options)?;
        let Some(snow) = out.get("snow") else { continue };
        let snow = snow.grid();
        if snow.data.len() != len {
            continue;
        }
        for (c, &s) in cover.iter_mut().zip(&snow.data) {
            *c = c.max(s.clamp(0.0, 1.0));
        }
        used.push(source.clone());
    }
    if cover.iter().all(|&c| c <= 0.0) {
        return Ok(None);
    }
    Ok(Some(Snow { cover, sources: used }))
}
