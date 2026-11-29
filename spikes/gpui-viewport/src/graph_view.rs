//! The engine's graph shown in the vendored node-graph view.
//!
//! The engine's [`terrain_core::Graph`] is the source of truth. This module
//! builds the view's snapshot from it (nodes, typed ports, links) and parses
//! the view's port and connection ids back into engine terms. The view applies
//! moves and deletions itself and reports them; connections and new nodes come
//! as requests that the editor applies to the engine graph and then re-syncs.

use std::collections::HashMap;

use gpui_node_graph::core::{
    Connection, GraphSnapshot, Node, Point, Port, PortDirection, PortType as ViewPortType, Size,
};
use gpui_node_graph::{CatalogPort, NodeCatalogItem};
use terrain_core::node::PortType;
use terrain_core::{Graph, NodeRegistry};

/// An engine port type, as the view sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind(pub PortType);

impl ViewPortType for Kind {
    fn compatible(source: &Self, target: &Self) -> bool {
        source.0.can_feed(target.0)
    }

    fn type_label(&self) -> String {
        match self.0 {
            PortType::Heightfield => "Heightfield",
            PortType::Mask => "Mask",
            PortType::ScalarField => "Scalar field",
            PortType::ColorMap => "Colour map",
            PortType::PointSet => "Points",
        }
        .into()
    }
}

pub type Snapshot = GraphSnapshot<String, String, String, Kind>;

/// Node width in graph units.
const NODE_WIDTH: f32 = 180.0;
/// Header height and port row height, matching the view's default chrome
/// closely enough for the first frame (the view measures the real layout).
const HEADER: f32 = 39.0;
const ROW: f32 = 20.0;

pub fn port_id(node: &str, direction: PortDirection, key: &str) -> String {
    let dir = if direction == PortDirection::Input { "in" } else { "out" };
    format!("{node}/{dir}/{key}")
}

/// `(node, direction, key)` from a port id made by [`port_id`].
pub fn parse_port(id: &str) -> Option<(String, PortDirection, String)> {
    let mut parts = id.splitn(3, '/');
    let node = parts.next()?.to_string();
    let direction = match parts.next()? {
        "in" => PortDirection::Input,
        "out" => PortDirection::Output,
        _ => return None,
    };
    Some((node, direction, parts.next()?.to_string()))
}

fn connection_id(source: &str, target: &str) -> String {
    format!("{source}=>{target}")
}

/// The input port a connection id ends at.
pub fn parse_connection_target(id: &str) -> Option<(String, String)> {
    let (_, target) = id.split_once("=>")?;
    let (node, _, key) = parse_port(target)?;
    Some((node, key))
}

/// The view snapshot of `graph`.
pub fn snapshot(graph: &Graph, registry: &NodeRegistry) -> Snapshot {
    let mut nodes = HashMap::new();
    let mut ports = HashMap::new();
    let mut connections = HashMap::new();
    for n in graph.nodes() {
        let schema = registry.schema(&n.type_id);
        let title = schema.map_or_else(|| n.type_id.clone(), |s| s.label.clone());
        let inputs = graph.input_ports(registry, &n.id).unwrap_or_default();
        let outputs = schema.map(|s| s.outputs.clone()).unwrap_or_default();
        let rows = inputs.len().max(outputs.len()) as f32;
        let position = Point::new(n.pos[0], n.pos[1]);
        let size = Size { width: NODE_WIDTH, height: HEADER + 6.0 + rows * ROW + 8.0 };
        nodes.insert(
            n.id.clone(),
            Node { id: n.id.clone(), node_type: n.type_id.clone(), title, position, size },
        );
        for (direction, defs) in [(PortDirection::Input, &inputs), (PortDirection::Output, &outputs)] {
            for (row, def) in defs.iter().enumerate() {
                let id = port_id(&n.id, direction, &def.key);
                let x = if direction == PortDirection::Input { 14.0 } else { NODE_WIDTH - 14.0 };
                ports.insert(
                    id.clone(),
                    Port {
                        id,
                        node: n.id.clone(),
                        label: def.label.clone(),
                        direction,
                        kind: Kind(def.ty),
                        position: Point::new(position.x + x, position.y + HEADER + 6.0 + row as f32 * ROW),
                    },
                );
            }
        }
    }
    for link in graph.links() {
        let source = port_id(&link.from.0, PortDirection::Output, &link.from.1);
        let target = port_id(&link.to.0, PortDirection::Input, &link.to.1);
        // Skip links to ports the view doesn't show (it would reject them).
        if ports.contains_key(&source) && ports.contains_key(&target) {
            let id = connection_id(&source, &target);
            connections.insert(id.clone(), Connection { id, source, target });
        }
    }
    GraphSnapshot { nodes, ports, connections }
}

/// Category accents, roughly by family.
fn category_color(category: &str) -> u32 {
    match category {
        "Primitive" | "Terrain" => 0x22d3ee,
        "Noise" => 0xa78bfa,
        "Combine" | "Adjust" => 0xf59e0b,
        "Simulate" | "Erosion" => 0xf97316,
        "Data" => 0x34d399,
        "Colour" | "Output" => 0xf472b6,
        "Vegetation" => 0x84cc16,
        _ => 0x94a3b8,
    }
}

/// The create-node menu: every registered node type.
pub fn catalog(registry: &NodeRegistry) -> Vec<NodeCatalogItem<Kind>> {
    registry
        .schemas()
        .filter(|s| !s.type_id.starts_with("test.") && !s.type_id.starts_with("portal."))
        .map(|s| {
            let port = |key: &str, label: &str, direction, ty| CatalogPort {
                id: key.into(),
                label: label.into(),
                direction,
                kind: Kind(ty),
            };
            let mut ports: Vec<_> =
                s.inputs.iter().map(|p| port(&p.key, &p.label, PortDirection::Input, p.ty)).collect();
            ports.extend(s.outputs.iter().map(|p| port(&p.key, &p.label, PortDirection::Output, p.ty)));
            NodeCatalogItem {
                id: s.type_id.clone(),
                label: s.label.clone(),
                category: s.category.clone(),
                category_color: Some(gpui_node_graph::style::Color::rgb(category_color(&s.category))),
                description: s.description.clone(),
                keywords: vec![s.type_id.clone()],
                ports,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        let id = port_id("n_0004", PortDirection::Input, "in");
        assert_eq!(parse_port(&id), Some(("n_0004".into(), PortDirection::Input, "in".into())));
        let c = connection_id(&port_id("n_0001", PortDirection::Output, "out"), &id);
        assert_eq!(parse_connection_target(&c), Some(("n_0004".into(), "in".into())));
    }

    #[test]
    fn sample_snapshot_is_valid() {
        let registry = terrain_nodes::registry();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/samples/mesa.jlterrain");
        let (project, _) = terrain_core::Project::load(&root, &registry).unwrap();
        let snap = snapshot(&project.graph, &registry);
        assert_eq!(snap.nodes.len(), project.graph.nodes().count());
        assert_eq!(snap.connections.len(), project.graph.links().len());
        gpui_node_graph::core::GraphState::from_snapshot(snap).unwrap();
    }
}
