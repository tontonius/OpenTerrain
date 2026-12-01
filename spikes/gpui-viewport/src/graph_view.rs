//! The engine's graph shown in the vendored node-graph view.
//!
//! The engine's [`terrain_core::Graph`] is the source of truth. This module
//! builds the view's snapshot from it (nodes, typed ports, links) and parses
//! the view's port and connection ids back into engine terms. The view applies
//! moves and deletions itself and reports them; connections and new nodes come
//! as requests that the editor applies to the engine graph and then re-syncs.

use std::collections::{HashMap, HashSet};

use gpui_kit::assets::IconName;
use gpui_node_graph::core::{
    Connection, GraphSnapshot, GraphState, Node, Point, Port, PortDirection, PortType as ViewPortType, Size,
};
use gpui_node_graph::style::{Color, DotShape, NodeGraphTheme};
use gpui_node_graph::{AnchorMenuItem, CatalogPort, NodeCatalogItem, NodeGraph, PortTypeStyle, RoutingMode};
use terrain_core::node::PortDef;
use terrain_core::node::PortType;
use terrain_core::{FieldUnit, Graph, NodeRegistry};

use crate::preferences::{GraphPreferences, WireStyle};

impl WireStyle {
    pub fn routing(self) -> RoutingMode {
        match self {
            Self::Curved => RoutingMode::Bezier,
            Self::AutoRoute => RoutingMode::Subway(Default::default()),
            Self::RightAngle => RoutingMode::SimpleOrthogonal,
        }
    }
}

impl From<RoutingMode> for WireStyle {
    fn from(routing: RoutingMode) -> Self {
        match routing {
            RoutingMode::Bezier => Self::Curved,
            RoutingMode::Subway(_) => Self::AutoRoute,
            RoutingMode::SimpleOrthogonal => Self::RightAngle,
        }
    }
}

pub fn configure(view: &mut NodeGraph<Kind>, preferences: GraphPreferences) {
    view.config.routing = preferences.wire_style.routing();
    view.config.tint_port_types = preferences.tint_port_types;
    view.config.catalog_width = Some(preferences.picker_width.pixels());
    view.config.catalog_descriptions = preferences.picker_descriptions;
    view.config.catalog_on_port_drop = preferences.picker_on_port_drop;
    view.config.wire_drop_insertion = preferences.insert_on_wire;
    view.config.shake_to_disconnect = preferences.shake_to_disconnect;
}

/// An engine port type, as the view sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind(PortType, Option<FieldUnit>);

pub fn port_style(kind: &Kind, theme: &NodeGraphTheme) -> PortTypeStyle {
    let (shape, dark, light) = match kind.0 {
        PortType::Heightfield => (DotShape::Circle, 0x5ac8fa, 0x036590),
        PortType::Mask => (DotShape::Diamond, 0xfbbf60, 0x955000),
        PortType::ScalarField => (DotShape::Square, 0xbea5fa, 0x6741a5),
        PortType::ColorMap => (DotShape::Hexagon, 0xf69ac2, 0xa32863),
        PortType::PointSet => (DotShape::Triangle, 0x91d978, 0x3e6e1c),
    };
    let light_surface = theme.node.background.rgb >= 0x808080;
    PortTypeStyle { shape, color: Color::rgb(if light_surface { light } else { dark }) }
}

impl From<&PortDef> for Kind {
    fn from(port: &PortDef) -> Self {
        Self(port.ty, port.unit)
    }
}

impl ViewPortType for Kind {
    fn compatible(source: &Self, target: &Self) -> bool {
        source.0.can_feed(target.0)
            && (source.0 != PortType::ScalarField || source.1.is_some() && source.1 == target.1)
    }

    fn type_label(&self) -> String {
        match self.0 {
            PortType::Heightfield => "Heightfield",
            PortType::Mask => "Mask",
            PortType::ScalarField => {
                return self.1.map_or_else(
                    || "Scalar field".into(),
                    |unit| format!("Scalar field ({})", unit.label()),
                );
            }
            PortType::ColorMap => "Colour map",
            PortType::PointSet => "Point set",
        }
        .into()
    }
}

pub type Snapshot = GraphSnapshot<String, String, String, Kind>;

/// Node width in graph units.
pub const NODE_WIDTH: f32 = 180.0;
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
        let pill = is_junction(&n.type_id);
        let size = if pill { PILL } else { Size { width: NODE_WIDTH, height: HEADER + 6.0 + rows * ROW + 8.0 } };
        nodes.insert(
            n.id.clone(),
            Node { id: n.id.clone(), node_type: n.type_id.clone(), title, position, size },
        );
        for (direction, defs) in [(PortDirection::Input, &inputs), (PortDirection::Output, &outputs)] {
            for (row, def) in defs.iter().enumerate() {
                let id = port_id(&n.id, direction, &def.key);
                let x = match (pill, direction) {
                    (true, PortDirection::Input) => 0.0,
                    (true, PortDirection::Output) => PILL.width,
                    (false, PortDirection::Input) => 14.0,
                    (false, PortDirection::Output) => NODE_WIDTH - 14.0,
                };
                let y = if pill { PILL.height * 0.5 } else { HEADER + 6.0 + row as f32 * ROW };
                ports.insert(
                    id.clone(),
                    Port {
                        id,
                        node: n.id.clone(),
                        label: def.label.clone(),
                        direction,
                        kind: def.into(),
                        position: Point::new(position.x + x, position.y + y),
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

/// Junctions are drawn as small pills.
pub const PILL: Size = Size { width: 96.0, height: 28.0 };

pub fn is_junction(type_id: &str) -> bool {
    type_id.starts_with("junction.")
}

/// Node types the view draws as pills.
pub fn compact_types(registry: &NodeRegistry) -> HashSet<String> {
    registry.schemas().map(|s| s.type_id.clone()).filter(|id| is_junction(id)).collect()
}

pub const GATHER_INTO_JUNCTION: &str = "gather-into-junction";
pub const INSERT_JUNCTION: &str = "insert-junction";

/// Which ports offer the junction commands in their right-click menu,
/// refreshed whenever the graph is synced.
#[derive(Default)]
pub struct JunctionMenu {
    gather: HashSet<String>,
    insert: HashSet<String>,
}

impl JunctionMenu {
    pub fn update(&mut self, graph: &Graph, registry: &NodeRegistry) {
        self.gather.clear();
        self.insert.clear();
        for n in graph.nodes().filter(|n| !is_junction(&n.type_id)) {
            let Some(schema) = registry.schema(&n.type_id) else { continue };
            for port in &schema.outputs {
                if terrain_core::graph::junction_type(port.ty, port.unit).is_some() {
                    self.gather.insert(port_id(&n.id, PortDirection::Output, &port.key));
                }
            }
        }
        for link in graph.links() {
            let into_junction = graph.node(&link.to.0).is_some_and(|n| is_junction(&n.type_id));
            let from_junction = graph.node(&link.from.0).is_some_and(|n| is_junction(&n.type_id));
            if !into_junction && !from_junction {
                self.insert.insert(port_id(&link.to.0, PortDirection::Input, &link.to.1));
            }
        }
    }

    pub fn items(&self, port: &String, direction: PortDirection) -> Vec<AnchorMenuItem> {
        match direction {
            PortDirection::Output if self.gather.contains(port) => {
                vec![AnchorMenuItem::command("Gather into junction", GATHER_INTO_JUNCTION)]
            }
            PortDirection::Input if self.insert.contains(port) => {
                vec![AnchorMenuItem::command("Insert junction", INSERT_JUNCTION)]
            }
            _ => Vec::new(),
        }
    }
}

/// Category accents, roughly by family.
pub fn category_color(category: &str) -> u32 {
    match category {
        "Primitive" | "Terrain" => 0x22d3ee,
        "Noise" => 0xa78bfa,
        "Combine" | "Adjust" | "Surface" => 0xf59e0b,
        "Simulate" | "Erosion" => 0xf97316,
        "Data" => 0x34d399,
        "Colour" | "Output" => 0xf472b6,
        "Vegetation" => 0x84cc16,
        _ => 0x94a3b8,
    }
}

pub const BROWSE_NODES_ICON: IconName = IconName::List;

pub fn category_icon(category: &str) -> IconName {
    match category {
        "Adjust" => IconName::SlidersHorizontal,
        "Colour" => IconName::Palette,
        "Combine" => IconName::Layers,
        "Data" => IconName::ChartNoAxesColumn,
        "Noise" => IconName::AudioWaveform,
        "Output" => IconName::Download,
        "Primitive" | "Primitives" => IconName::Shapes,
        "Simulate" | "Erosion" => IconName::FlaskConical,
        "Surface" => IconName::LandPlot,
        "Terrain" => IconName::Mountain,
        "Vegetation" => IconName::Sprout,
        _ => IconName::CircleDot,
    }
}

/// The create-node menu: every registered node type.
pub fn catalog(registry: &NodeRegistry) -> Vec<NodeCatalogItem<Kind>> {
    registry
        .schemas()
        .filter(|s| !s.type_id.starts_with("test.") && !s.type_id.starts_with("portal."))
        .map(|s| {
            let port = |def: &PortDef, direction| CatalogPort {
                id: def.key.clone(),
                label: def.label.clone(),
                direction,
                kind: def.into(),
            };
            let mut ports: Vec<_> = s.inputs.iter().map(|p| port(p, PortDirection::Input)).collect();
            ports.extend(s.outputs.iter().map(|p| port(p, PortDirection::Output)));
            NodeCatalogItem {
                id: s.type_id.clone(),
                label: s.label.clone(),
                category: s.category.clone(),
                category_color: Some(gpui_node_graph::style::Color::rgb(category_color(&s.category))),
                description: s.description.clone(),
                keywords: std::iter::once(s.type_id.clone())
                    .chain(terrain_core::search::keywords(s))
                    .collect(),
                ports,
            }
        })
        .collect()
}

/// Ranks the add-node search with the engine's node search, the same as
/// `openterrain nodes`: names before descriptions, typos and stems tolerated.
pub fn catalog_score(query: &str, item: &NodeCatalogItem<Kind>) -> Option<u32> {
    terrain_core::search::score(
        query,
        &terrain_core::search::Fields {
            label: &item.label,
            id: &item.id,
            category: &item.category,
            keywords: &item.keywords,
            description: &item.description,
        },
    )
}

type ViewGraph = GraphState<String, String, String, Kind>;

pub fn can_insert_on_wire(graph: &ViewGraph, node: &String, wire: &String) -> bool {
    wire_insertion(graph, node, wire).is_some()
}

fn wire_insertion<'a>(
    graph: &'a ViewGraph,
    node: &str,
    wire: &str,
) -> Option<(&'a Connection<String, String>, &'a str, &'a str)> {
    let wire = graph.connections.get(wire)?;
    let source = graph.ports.get(&wire.source)?;
    let target = graph.ports.get(&wire.target)?;
    if node == source.node || node == target.node {
        return None;
    }
    let pick_port = |direction, compatible: &dyn Fn(&Kind) -> bool| {
        graph
            .ports
            .values()
            .filter(|port| {
                port.node == node
                    && port.direction == direction
                    && compatible(&port.kind)
                    && (direction != PortDirection::Input
                        || !graph.connections.values().any(|wire| wire.target == port.id))
            })
            .min_by(|a, b| a.position.y.total_cmp(&b.position.y).then(a.id.cmp(&b.id)))
            .map(|port| port.id.as_str())
    };
    let input = pick_port(PortDirection::Input, &|kind| Kind::compatible(&source.kind, kind))?;
    let output = pick_port(PortDirection::Output, &|kind| Kind::compatible(kind, &target.kind))?;
    // Adding source → node and node → target must preserve the DAG.
    let mut downstream: HashMap<&str, Vec<&str>> = HashMap::new();
    for (id, edge) in &graph.connections {
        if id == &wire.id {
            continue;
        }
        if let (Some(from), Some(to)) = (graph.ports.get(&edge.source), graph.ports.get(&edge.target)) {
            downstream.entry(&from.node).or_default().push(&to.node);
        }
    }
    let reaches = |from: &str, to: &str| {
        let mut remaining = vec![from];
        let mut visited = HashSet::new();
        while let Some(node) = remaining.pop() {
            if node == to {
                return true;
            }
            if visited.insert(node)
                && let Some(children) = downstream.get(node)
            {
                remaining.extend(children);
            }
        }
        false
    };
    if reaches(node, &source.node) || reaches(&target.node, node) {
        return None;
    }
    Some((wire, input, output))
}

/// Apply both links to a scratch graph before replacing the original.
pub fn insert_on_wire(
    graph: &Graph,
    registry: &NodeRegistry,
    node: &str,
    wire: &str,
    position: [f32; 2],
) -> Option<Graph> {
    let view = GraphState::from_snapshot(snapshot(graph, registry)).ok()?;
    let (wire, input, output) = wire_insertion(&view, node, wire)?;
    let (from, _, from_port) = parse_port(&wire.source)?;
    let (to, _, to_port) = parse_port(&wire.target)?;
    let (_, _, input) = parse_port(input)?;
    let (_, _, output) = parse_port(output)?;
    let mut draft = graph.clone();
    let position = clear_drop_position(&view, node, Point::new(position[0], position[1]))?;
    draft.set_position(node, [position.x, position.y]).ok()?;
    draft.connect(registry, &from, &from_port, node, &input).ok()?;
    draft.connect(registry, node, &output, &to, &to_port).ok()?;
    Some(draft)
}

/// Move `node` to the nearest spot near where it is that overlaps no other node.
pub fn move_to_clear_spot(graph: &mut Graph, registry: &NodeRegistry, node: &str) {
    let Some(view) = GraphState::from_snapshot(snapshot(graph, registry)).ok() else { return };
    let Some([x, y]) = graph.node(node).map(|n| n.pos) else { return };
    if let Some(at) = clear_drop_position(&view, node, Point::new(x, y)) {
        let _ = graph.set_position(node, [at.x, at.y]);
    }
}

fn clear_drop_position(graph: &ViewGraph, node: &str, drop: Point) -> Option<Point> {
    const GAP: f32 = 12.0;
    let size = graph.nodes.get(node)?.size;
    let others: Vec<_> = graph.nodes.values().filter(|other| other.id != node).collect();
    let fits = |at: Point| {
        others.iter().all(|other| {
            at.x <= other.position.x - size.width - GAP
                || at.x >= other.position.x + other.size.width + GAP
                || at.y <= other.position.y - size.height - GAP
                || at.y >= other.position.y + other.size.height + GAP
        })
    };
    if fits(drop) {
        return Some(drop);
    }
    // Slide along either axis to the nearest open slot, keeping all other nodes in place.
    others
        .iter()
        .flat_map(|other| {
            [
                Point::new(drop.x, other.position.y - size.height - GAP),
                Point::new(drop.x, other.position.y + other.size.height + GAP),
                Point::new(other.position.x - size.width - GAP, drop.y),
                Point::new(other.position.x + other.size.width + GAP, drop.y),
            ]
        })
        .filter(|position| fits(*position))
        .min_by(|a, b| {
            a.distance(drop)
                .total_cmp(&b.distance(drop))
                .then((a.x - drop.x).abs().total_cmp(&(b.x - drop.x).abs()))
                .then(a.x.total_cmp(&b.x))
                .then(a.y.total_cmp(&b.y))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui_kit::AssetSource as _;

    #[test]
    fn browse_nodes_can_load_every_icon_from_app_assets() {
        let registry = terrain_nodes::registry();
        let mut icons = HashSet::from([BROWSE_NODES_ICON, category_icon("")]);
        icons.extend(catalog(&registry).iter().map(|item| category_icon(&item.category)));
        for icon in icons {
            let path = icon.path();
            let asset = crate::AppAssets.load(path.as_str());
            assert!(matches!(asset, Ok(Some(data)) if !data.is_empty()), "missing icon {path}");
        }
    }

    #[test]
    fn scalar_port_labels_expose_the_units_used_for_compatibility() {
        let temperature = Kind(PortType::ScalarField, Some(FieldUnit::Celsius));
        let rainfall = Kind(PortType::ScalarField, Some(FieldUnit::MillimetresPerYear));
        assert_eq!(temperature.type_label(), "Scalar field (°C)");
        assert_eq!(rainfall.type_label(), "Scalar field (mm/yr)");
        assert!(Kind::compatible(&temperature, &temperature));
        assert!(!Kind::compatible(&temperature, &rainfall));
    }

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
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/samples/mesa.jlterrain");
        let (project, _) = terrain_core::Project::load(&root, &registry).unwrap();
        let snap = snapshot(&project.graph, &registry);
        assert_eq!(snap.nodes.len(), project.graph.nodes().count());
        assert_eq!(snap.connections.len(), project.graph.links().len());
        gpui_node_graph::core::GraphState::from_snapshot(snap).unwrap();
    }

    #[test]
    fn wire_insertion_replaces_only_the_target_link() {
        let registry = terrain_nodes::registry();
        let mut graph = Graph::default();
        let source = graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
        let target = graph.add_node(&registry, "adjust.levels", [400.0, 0.0]).unwrap();
        let middle = graph.add_node(&registry, "adjust.blur", [200.0, 180.0]).unwrap();
        let other = graph.add_node(&registry, "adjust.blur", [400.0, 180.0]).unwrap();
        graph.connect(&registry, &source, "out", &target, "in").unwrap();
        graph.connect(&registry, &source, "out", &other, "in").unwrap();
        let wire = connection_id(
            &port_id(&source, PortDirection::Output, "out"),
            &port_id(&target, PortDirection::Input, "in"),
        );

        let inserted = insert_on_wire(&graph, &registry, &middle, &wire, [200.0, 0.0]).unwrap();
        assert_eq!(inserted.node(&middle).unwrap().pos, [200.0, 0.0]);
        assert_eq!(inserted.link_into(&middle, "in").unwrap().from.0, source);
        assert_eq!(inserted.link_into(&target, "in").unwrap().from.0, middle);
        assert_eq!(inserted.link_into(&other, "in").unwrap().from.0, source);
        assert!(graph.link_into(&middle, "in").is_none());
        assert_eq!(graph.link_into(&target, "in").unwrap().from.0, source);
        assert!(insert_on_wire(&graph, &registry, &source, &wire, [200.0, 0.0]).is_none());
        let inserted_near_target = insert_on_wire(&graph, &registry, &middle, &wire, [350.0, 0.0]).unwrap();
        let displaced = inserted_near_target.node(&middle).unwrap().pos;
        assert_eq!(displaced[0], 350.0);
        assert_ne!(displaced[1], 0.0);
        assert_eq!(inserted_near_target.node(&target).unwrap().pos, [400.0, 0.0]);
    }

    #[test]
    fn junctions_are_pills_with_menus_only_where_they_apply() {
        let registry = terrain_nodes::registry();
        let mut graph = Graph::default();
        let source = graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
        let target = graph.add_node(&registry, "adjust.levels", [400.0, 0.0]).unwrap();
        let loose = graph.add_node(&registry, "adjust.blur", [400.0, 200.0]).unwrap();
        graph.connect(&registry, &source, "out", &target, "in").unwrap();
        let junction = graph.gather_into_junction(&registry, &source, "out", [200.0, 0.0]).unwrap();

        let snap = snapshot(&graph, &registry);
        assert_eq!(snap.nodes[&junction].size, PILL);
        let input = &snap.ports[&port_id(&junction, PortDirection::Input, "in")];
        let output = &snap.ports[&port_id(&junction, PortDirection::Output, "out")];
        assert_eq!((input.position.x, output.position.x), (200.0, 200.0 + PILL.width));
        assert_eq!(input.position.y, PILL.height * 0.5);

        let mut menu = JunctionMenu::default();
        menu.update(&graph, &registry);
        let has = |node: &str, direction, key: &str| !menu.items(&port_id(node, direction, key), direction).is_empty();
        assert!(has(&source, PortDirection::Output, "out"));
        assert!(!has(&junction, PortDirection::Output, "out"), "no junction on a junction");
        assert!(!has(&target, PortDirection::Input, "in"), "already fed by a junction");
        assert!(!has(&loose, PortDirection::Input, "in"), "nothing to insert on");
    }
}
