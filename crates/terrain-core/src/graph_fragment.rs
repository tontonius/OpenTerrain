//! Portable graph selections for the clipboard and duplication.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::custom::{CustomNodeDef, registry_with};
use crate::error::{CoreError, Result};
use crate::graph::{Graph, Link, NodeId, NodeInstance};
use crate::node::NodeRegistry;
use crate::project::{Project, prepare_loaded_node};

const VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize)]
pub struct GraphFragment {
    openterrain_graph_fragment: u32,
    nodes: Vec<NodeInstance>,
    links: Vec<Link>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    custom_nodes: Vec<CustomNodeDef>,
}

impl GraphFragment {
    /// Capture selected nodes and links whose two endpoints were selected.
    pub fn capture(project: &Project, ids: impl IntoIterator<Item = impl AsRef<str>>) -> Option<Self> {
        let ids: BTreeSet<_> = ids
            .into_iter()
            .filter_map(|id| project.graph.node(id.as_ref()).map(|node| &node.id))
            .collect();
        if ids.is_empty() {
            return None;
        }
        let nodes: Vec<_> = ids.iter().map(|id| project.graph.nodes[*id].clone()).collect();
        let types: BTreeSet<_> = nodes.iter().map(|node| node.type_id.as_str()).collect();
        let custom_nodes = project
            .custom_nodes
            .values()
            .filter(|def| types.contains(def.type_id().as_str()))
            .map(|def| CustomNodeDef {
                origin: None,
                ..def.clone()
            })
            .collect();
        let links = project
            .graph
            .links()
            .iter()
            .filter(|link| ids.contains(&link.from.0) && ids.contains(&link.to.0))
            .cloned()
            .collect();
        Some(Self {
            openterrain_graph_fragment: VERSION,
            nodes,
            links,
            custom_nodes,
        })
    }

    /// Compact plain text also pastes directly into chat and other text fields.
    pub fn to_text(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn from_text(text: &str) -> Result<Self> {
        let fragment: Self = serde_json::from_str(text).map_err(|_| {
            CoreError::Project("clipboard does not contain a valid OpenTerrain graph selection".into())
        })?;
        if fragment.openterrain_graph_fragment != VERSION {
            return Err(CoreError::Project(format!(
                "unsupported graph selection version {}",
                fragment.openterrain_graph_fragment
            )));
        }
        if fragment.nodes.is_empty() {
            return Err(CoreError::Project("graph selection is empty".into()));
        }
        Ok(fragment)
    }

    /// An actual node position near the top-left of the selection.
    pub fn anchor(&self) -> [f32; 2] {
        self.nodes
            .iter()
            .map(|node| node.pos)
            .min_by(|a, b| a[1].total_cmp(&b[1]).then_with(|| a[0].total_cmp(&b[0])))
            .expect("graph selections contain at least one node")
    }

    /// Insert all nodes and their internal links together, with fresh IDs.
    /// The destination is only updated after the fragment has been validated.
    pub fn insert(self, project: &mut Project, base: &NodeRegistry, offset: [f32; 2]) -> Result<Vec<NodeId>> {
        let mut definitions = project.custom_nodes.clone();
        for mut def in self.custom_nodes {
            def.origin = None;
            if let Some(existing) = definitions.get(&def.key) {
                let mut existing = existing.clone();
                existing.origin = None;
                if existing != def {
                    return Err(CoreError::Project(format!(
                        "different custom node already uses '{}'",
                        def.key
                    )));
                }
            } else {
                definitions.insert(def.key.clone(), def);
            }
        }
        let registry = registry_with(base, &definitions);
        let mut fragment = Graph::new();
        let mut warnings = Vec::new();
        for mut node in self.nodes {
            node.pos = [node.pos[0] + offset[0], node.pos[1] + offset[1]];
            if !node.pos.iter().all(|coordinate| coordinate.is_finite()) {
                return Err(CoreError::Project(
                    "graph selection contains an invalid node position".into(),
                ));
            }
            prepare_loaded_node(&mut node, &registry, &mut warnings)?;
            let id = node.id.clone();
            if fragment.nodes.insert(id.clone(), node).is_some() {
                return Err(CoreError::Project(format!("duplicate node ID '{id}'")));
            }
        }
        validate_links(&fragment, &registry, &self.links)?;

        let mut remap = BTreeMap::new();
        for (old_id, mut node) in fragment.nodes {
            node.id = project.graph.allocate_id();
            remap.insert(old_id, node.id.clone());
            project.graph.nodes.insert(node.id.clone(), node);
        }
        project.graph.links.extend(self.links.into_iter().map(|mut link| {
            link.from.0 = remap[&link.from.0].clone();
            link.to.0 = remap[&link.to.0].clone();
            link
        }));
        project.graph.links.sort();
        project.custom_nodes = definitions;
        Ok(remap.into_values().collect())
    }
}

/// Check port compatibility and check the whole selection for cycles in one pass
/// through its adjacency lists, including links on placeholder nodes.
fn validate_links(graph: &Graph, registry: &NodeRegistry, links: &[Link]) -> Result<()> {
    let mut occupied_inputs = BTreeSet::new();
    let mut incoming: BTreeMap<&str, usize> = graph.nodes.keys().map(|id| (id.as_str(), 0)).collect();
    let mut outgoing: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for link in links {
        let from = graph
            .node(&link.from.0)
            .ok_or_else(|| CoreError::NodeNotFound(link.from.0.clone()))?;
        let to = graph
            .node(&link.to.0)
            .ok_or_else(|| CoreError::NodeNotFound(link.to.0.clone()))?;
        if !occupied_inputs.insert(&link.to) {
            return Err(CoreError::Project(
                "graph selection has multiple links to one input".into(),
            ));
        }
        if registry.get(&from.type_id).is_some() && registry.get(&to.type_id).is_some() {
            graph.validate_link_ports(registry, &from.id, &link.from.1, &to.id, &link.to.1)?;
        }
        outgoing.entry(&from.id).or_default().push(&to.id);
        *incoming.get_mut(to.id.as_str()).expect("validated node") += 1;
    }

    let mut ready: Vec<_> = incoming
        .iter()
        .filter_map(|(&id, &count)| (count == 0).then_some(id))
        .collect();
    let mut visited = 0;
    while let Some(id) = ready.pop() {
        visited += 1;
        for target in outgoing.remove(id).unwrap_or_default() {
            let count = incoming.get_mut(target).expect("validated node");
            *count -= 1;
            if *count == 0 {
                ready.push(target);
            }
        }
    }
    if visited != graph.nodes.len() {
        return Err(CoreError::Cycle);
    }
    Ok(())
}
