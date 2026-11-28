//! Custom nodes: a group of nodes saved as one reusable node, e.g. Polygons
//! then Warp. A project keeps the definition of each custom node it uses
//! ([`Project::custom_nodes`]); the graph holds one node per use, whose type
//! is `custom.<key>` and whose parameters are the settings chosen when it was
//! made, keyed `<inner node>.<parameter>`.
//!
//! Custom nodes are never evaluated as such: [`Flattened::of`] replaces each
//! use with its own copy of the nodes inside before anything is computed, so
//! results, caching, GPU kernels and tiled builds work exactly as they do for
//! the same nodes placed by hand. Inner nodes get ids like `n_0005~n_0002`
//! (the use, then the node inside), so every use has its own seeds.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::graph::{Graph, Link, NodeId, NodeInstance, Tab};
use crate::node::{EvalContext, NodeKind, NodeRegistry, NodeSchema, Outputs, PortDef};
use crate::params::ParamValue;
use crate::project::Project;

/// Type ids of custom nodes start with this.
pub const TYPE_PREFIX: &str = "custom.";
/// Category custom nodes are listed under.
pub const CATEGORY: &str = "Custom";
/// Separates a use's id from an inner node's id in the evaluated graph.
pub const ID_SEPARATOR: char = '~';

/// Whether a node type is a custom node.
pub fn is_custom(type_id: &str) -> bool {
    type_id.starts_with(TYPE_PREFIX)
}

/// A node inside a custom node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InnerNode {
    pub id: NodeId,
    #[serde(rename = "type")]
    pub type_id: String,
    pub type_version: u32,
    pub pos: [f32; 2],
    #[serde(default)]
    pub params: BTreeMap<String, ParamValue>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub exposed: BTreeSet<String>,
}

/// An input of a custom node, feeding one or more inputs inside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomInput {
    pub key: String,
    pub label: String,
    /// Inner `[node, input port]` it feeds.
    pub targets: Vec<[String; 2]>,
}

/// An output of a custom node: an output of a node inside.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomOutput {
    pub key: String,
    pub label: String,
    pub node: NodeId,
    pub port: String,
}

/// A setting of a node inside, shown on the custom node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomParam {
    pub node: NodeId,
    pub param: String,
}

/// A custom node's definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomNodeDef {
    /// The node type is `custom.<key>`. Never changes once made.
    pub key: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub description: String,
    /// Bumped by every change to the definition.
    pub version: u32,
    pub nodes: Vec<InnerNode>,
    /// Links inside: `[from node, from port, to node, to port]`.
    #[serde(default)]
    pub links: Vec<[String; 4]>,
    #[serde(default)]
    pub inputs: Vec<CustomInput>,
    #[serde(default)]
    pub outputs: Vec<CustomOutput>,
    #[serde(default)]
    pub params: Vec<CustomParam>,
    /// The use made from the original nodes. It keeps their ids inside, and
    /// so their random seeds: making a custom node never changes the terrain.
    /// Other uses get ids of their own, and so different random patterns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<NodeId>,
}

impl CustomNodeDef {
    pub fn type_id(&self) -> String {
        format!("{TYPE_PREFIX}{}", self.key)
    }

    /// Key of an inner setting on the custom node: `<node>.<param>`.
    pub fn param_key(node: &str, param: &str) -> String {
        format!("{node}.{param}")
    }

    fn inner(&self, id: &str) -> Option<&InnerNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Names of the nodes inside for grouping settings, e.g. "Warp", or
    /// "Warp 2" when two nodes share a name.
    fn inner_labels(&self, base: &NodeRegistry) -> BTreeMap<NodeId, String> {
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        self.nodes
            .iter()
            .map(|n| {
                let label = base
                    .schema(&n.type_id)
                    .map_or_else(|| n.type_id.clone(), |s| s.label.clone());
                let count = seen.entry(label.clone()).or_default();
                *count += 1;
                let label = if *count > 1 {
                    format!("{label} {count}")
                } else {
                    label
                };
                (n.id.clone(), label)
            })
            .collect()
    }

    /// The node schema of this custom node, from the nodes inside it.
    pub fn schema(&self, base: &NodeRegistry) -> NodeSchema {
        let labels = self.inner_labels(base);
        let inner_input = |node: &str, port: &str| -> Option<PortDef> {
            let n = self.inner(node)?;
            base.schema(&n.type_id)?
                .input_ports(&n.exposed)
                .into_iter()
                .find(|p| p.key == port)
        };
        let inputs = self
            .inputs
            .iter()
            .filter_map(|i| {
                let first = i.targets.first()?;
                let mut port = inner_input(&first[0], &first[1])?;
                port.key = i.key.clone();
                port.label = i.label.clone();
                port.param = String::new();
                port.optional = i
                    .targets
                    .iter()
                    .all(|t| inner_input(&t[0], &t[1]).is_some_and(|p| p.optional));
                Some(port)
            })
            .collect();
        let outputs = self
            .outputs
            .iter()
            .filter_map(|o| {
                let n = self.inner(&o.node)?;
                let mut port = base.schema(&n.type_id)?.output(&o.port)?.clone();
                port.key = o.key.clone();
                port.label = o.label.clone();
                Some(port)
            })
            .collect();
        let params = self
            .params
            .iter()
            .filter_map(|p| {
                let n = self.inner(&p.node)?;
                let mut def = base.schema(&n.type_id)?.param(&p.param)?.clone();
                if let Some(v) = n.params.get(&p.param).and_then(|v| def.validate(v).ok()) {
                    def.default = v;
                }
                def.key = Self::param_key(&p.node, &p.param);
                def.group = labels.get(&p.node).cloned().unwrap_or_default();
                def.drivable = false;
                Some(def)
            })
            .collect();
        NodeSchema {
            type_id: self.type_id(),
            type_version: self.version,
            label: self.name.clone(),
            category: CATEGORY.into(),
            description: self.description.clone(),
            inputs,
            outputs,
            params,
            gpu: false,
        }
    }

    /// As a JSON file for the user's library of custom nodes.
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)? + "\n")
    }

    pub fn from_json(json: &str) -> Result<Self> {
        let def: Self = serde_json::from_str(json)?;
        if def.key.is_empty() || def.nodes.is_empty() {
            return Err(CoreError::Project("not a custom node".into()));
        }
        Ok(def)
    }
}

/// The node type of a custom node, so the editor can list, connect and
/// validate it. Never evaluated: see [`Flattened`].
struct CustomKind(NodeSchema);

impl NodeKind for CustomKind {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn evaluate(&self, _ctx: &EvalContext) -> Result<Outputs> {
        Err(CoreError::Project(format!(
            "custom node '{}' must be expanded before it is computed",
            self.0.label
        )))
    }
}

/// `base` plus the node types of these custom nodes.
pub fn registry_with<'a>(
    base: &'a NodeRegistry,
    defs: &BTreeMap<String, CustomNodeDef>,
) -> Cow<'a, NodeRegistry> {
    if defs.is_empty() {
        return Cow::Borrowed(base);
    }
    let kinds: Vec<Arc<dyn NodeKind>> = defs
        .values()
        .map(|d| Arc::new(CustomKind(d.schema(base))) as Arc<dyn NodeKind>)
        .collect();
    Cow::Owned(base.with_kinds(kinds))
}

/// A graph with every custom node replaced by the nodes inside it, ready to
/// evaluate, and where each custom node's outputs now come from.
pub struct Flattened {
    pub graph: Graph,
    /// `(use, output)` -> `(inner node, port)` in [`Flattened::graph`].
    outputs: BTreeMap<(NodeId, String), (NodeId, String)>,
}

impl Flattened {
    pub fn of(graph: &Graph, defs: &BTreeMap<String, CustomNodeDef>) -> Result<Self> {
        let uses: Vec<&NodeInstance> = graph.nodes().filter(|n| is_custom(&n.type_id)).collect();
        if uses.is_empty() {
            return Ok(Self {
                graph: graph.clone(),
                outputs: BTreeMap::new(),
            });
        }
        let mut flat = graph.clone();
        let mut outputs = BTreeMap::new();
        // Inputs of each use: (use, input) -> inner (node, port) targets.
        let mut inputs: BTreeMap<(NodeId, String), Vec<(NodeId, String)>> = BTreeMap::new();
        let mut links: Vec<Link> = Vec::new();
        for u in &uses {
            let key = &u.type_id[TYPE_PREFIX.len()..];
            let def = defs
                .get(key)
                .ok_or_else(|| CoreError::UnknownNodeType(u.type_id.clone()))?;
            flat.nodes.remove(&u.id);
            // The original use keeps the inner ids (unless they are taken).
            let original = def.origin.as_deref() == Some(u.id.as_str())
                && def.nodes.iter().all(|n| graph.node(&n.id).is_none());
            let flat_id = |use_id: &str, inner: &str| {
                if original {
                    inner.to_string()
                } else {
                    format!("{use_id}{ID_SEPARATOR}{inner}")
                }
            };
            for inner in &def.nodes {
                let mut params = inner.params.clone();
                for p in &def.params {
                    if p.node == inner.id
                        && let Some(v) = u.params.get(&CustomNodeDef::param_key(&p.node, &p.param))
                    {
                        params.insert(p.param.clone(), v.clone());
                    }
                }
                let id = flat_id(&u.id, &inner.id);
                flat.nodes.insert(
                    id.clone(),
                    NodeInstance {
                        id,
                        type_id: inner.type_id.clone(),
                        type_version: inner.type_version,
                        pos: inner.pos,
                        params,
                        species_traits: Default::default(),
                        exposed: inner.exposed.clone(),
                        tab: u.tab,
                    },
                );
            }
            for [a, ap, b, bp] in &def.links {
                links.push(Link {
                    from: (flat_id(&u.id, a), ap.clone()),
                    to: (flat_id(&u.id, b), bp.clone()),
                });
            }
            for i in &def.inputs {
                inputs.insert(
                    (u.id.clone(), i.key.clone()),
                    i.targets
                        .iter()
                        .map(|[n, p]| (flat_id(&u.id, n), p.clone()))
                        .collect(),
                );
            }
            for o in &def.outputs {
                outputs.insert(
                    (u.id.clone(), o.key.clone()),
                    (flat_id(&u.id, &o.node), o.port.clone()),
                );
            }
        }
        for l in graph.links() {
            let from = outputs.get(&l.from).cloned().unwrap_or_else(|| l.from.clone());
            match inputs.get(&l.to) {
                Some(targets) => links.extend(targets.iter().map(|t| Link {
                    from: from.clone(),
                    to: t.clone(),
                })),
                None if flat.nodes.contains_key(&l.to.0) => links.push(Link {
                    from,
                    to: l.to.clone(),
                }),
                // An input the custom node no longer has.
                None => {}
            }
        }
        links.retain(|l| flat.nodes.contains_key(&l.from.0));
        links.sort();
        flat.links = links;
        Ok(Self { graph: flat, outputs })
    }

    /// Where `(node, port)` of the edited graph is computed in the flattened
    /// one: itself, or the output inside a custom node.
    pub fn resolve(&self, node: &str, port: &str) -> (NodeId, String) {
        self.outputs
            .get(&(node.to_string(), port.to_string()))
            .cloned()
            .unwrap_or_else(|| (node.to_string(), port.to_string()))
    }
}

/// Lower-case letters, digits and `_`, for a custom node's key.
fn slug(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let s = s
        .split('_')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    if s.is_empty() { "custom".into() } else { s }
}

impl Project {
    /// The node types this project can use: `base` plus its custom nodes.
    pub fn registry<'a>(&self, base: &'a NodeRegistry) -> Cow<'a, NodeRegistry> {
        registry_with(base, &self.custom_nodes)
    }

    /// The graph ready to evaluate (see [`Flattened`]).
    pub fn flattened(&self) -> Result<Flattened> {
        Flattened::of(&self.graph, &self.custom_nodes)
    }

    /// A key for a new custom node called `name`, not used by this project.
    pub fn free_custom_key(&self, name: &str) -> String {
        let base = slug(name);
        let mut key = base.clone();
        let mut n = 2;
        while self.custom_nodes.contains_key(&key) {
            key = format!("{base}_{n}");
            n += 1;
        }
        key
    }

    /// Turn `nodes` into a custom node called `name` and put one use of it in
    /// their place, wired as they were. `params` are the inner settings
    /// (`[node, param]`) the custom node shows. With `key`, the custom node
    /// of that key is replaced by this one (and every use of it updated);
    /// otherwise a new key is chosen. `rename` gives nodes their id inside the
    /// custom node (when saving an edit of one, so settings keep their keys and
    /// every use keeps its values). Returns the key and the new use's id.
    #[allow(clippy::too_many_arguments)]
    pub fn make_custom_node(
        &mut self,
        base: &NodeRegistry,
        nodes: &[&str],
        name: &str,
        description: &str,
        params: &[[String; 2]],
        key: Option<&str>,
        rename: &BTreeMap<String, String>,
    ) -> Result<(String, NodeId)> {
        let set: BTreeSet<String> = nodes.iter().map(|n| n.to_string()).collect();
        if set.is_empty() {
            return Err(CoreError::Project(
                "select the nodes to make a custom node from".into(),
            ));
        }
        let mut members = Vec::new();
        for id in &set {
            let n = self
                .graph
                .node(id)
                .ok_or_else(|| CoreError::NodeNotFound(id.clone()))?;
            if is_custom(&n.type_id) {
                return Err(CoreError::Project(
                    "custom nodes can't contain other custom nodes yet: ungroup it first".into(),
                ));
            }
            if base.get(&n.type_id).is_none() {
                return Err(CoreError::UnknownNodeType(n.type_id.clone()));
            }
            members.push(n.clone());
        }
        let tab = members[0].tab;
        if members.iter().any(|n| n.tab != tab) {
            return Err(CoreError::Project(
                "a custom node's nodes must all be in one tab".into(),
            ));
        }
        let name = name.trim();
        if name.is_empty() {
            return Err(CoreError::Project("give the custom node a name".into()));
        }
        let label_of = |id: &str| {
            self.graph
                .node(id)
                .and_then(|n| base.schema(&n.type_id))
                .map_or_else(|| id.to_string(), |s| s.label.clone())
        };

        // Links inside, and links crossing in and out.
        let inside: Vec<&Link> = self
            .graph
            .links()
            .iter()
            .filter(|l| set.contains(&l.from.0) && set.contains(&l.to.0))
            .collect();
        let incoming: Vec<Link> = self
            .graph
            .links()
            .iter()
            .filter(|l| !set.contains(&l.from.0) && set.contains(&l.to.0))
            .cloned()
            .collect();
        let outgoing: Vec<Link> = self
            .graph
            .links()
            .iter()
            .filter(|l| set.contains(&l.from.0) && !set.contains(&l.to.0))
            .cloned()
            .collect();

        let unique = |taken: &mut BTreeSet<String>, want: &str| {
            let mut k = want.to_string();
            let mut n = 2;
            while !taken.insert(k.clone()) {
                k = format!("{want}{n}");
                n += 1;
            }
            k
        };
        let unique_label = |taken: &mut BTreeSet<String>, want: String| {
            let mut l = want.clone();
            let mut n = 2;
            while !taken.insert(l.clone()) {
                l = format!("{want} {n}");
                n += 1;
            }
            l
        };

        // Inputs: one per outside source feeding the nodes, then one per
        // inner input left unconnected.
        let mut inputs: Vec<CustomInput> = Vec::new();
        let mut in_keys = BTreeSet::new();
        let mut in_labels = BTreeSet::new();
        let mut source_input: BTreeMap<(NodeId, String), usize> = BTreeMap::new();
        for l in &incoming {
            let i = *source_input.entry(l.from.clone()).or_insert_with(|| {
                let port_label = base
                    .schema(
                        &self
                            .graph
                            .node(&l.to.0)
                            .map(|n| n.type_id.clone())
                            .unwrap_or_default(),
                    )
                    .and_then(|s| {
                        s.input_ports(&self.graph.node(&l.to.0).unwrap().exposed)
                            .into_iter()
                            .find(|p| p.key == l.to.1)
                    })
                    .map_or_else(|| l.to.1.clone(), |p| p.label);
                inputs.push(CustomInput {
                    key: unique(&mut in_keys, "in"),
                    label: unique_label(&mut in_labels, port_label),
                    targets: Vec::new(),
                });
                inputs.len() - 1
            });
            inputs[i].targets.push([l.to.0.clone(), l.to.1.clone()]);
        }
        for n in &members {
            let Some(schema) = base.schema(&n.type_id) else {
                continue;
            };
            for port in schema.input_ports(&n.exposed) {
                let linked = self.graph.link_into(&n.id, &port.key).is_some();
                if !linked {
                    inputs.push(CustomInput {
                        key: unique(&mut in_keys, "in"),
                        label: unique_label(&mut in_labels, port.label.clone()),
                        targets: vec![[n.id.clone(), port.key.clone()]],
                    });
                }
            }
        }

        // Outputs: those used outside; if none are, those of the last nodes
        // (nothing inside reads them).
        let mut wanted: Vec<(NodeId, String)> = Vec::new();
        for l in &outgoing {
            if !wanted.contains(&l.from) {
                wanted.push(l.from.clone());
            }
        }
        for e in &self.exports {
            let out = (e.node.clone(), e.port.clone());
            if set.contains(&e.node) && !wanted.contains(&out) {
                wanted.push(out);
            }
        }
        if wanted.is_empty() {
            for n in &members {
                if !inside.iter().any(|l| l.from.0 == n.id)
                    && let Some(schema) = base.schema(&n.type_id)
                {
                    wanted.extend(schema.outputs.iter().map(|o| (n.id.clone(), o.key.clone())));
                }
            }
        }
        let many_nodes = wanted.iter().map(|w| &w.0).collect::<BTreeSet<_>>().len() > 1;
        let mut out_keys = BTreeSet::new();
        let mut out_labels = BTreeSet::new();
        let outputs: Vec<CustomOutput> = wanted
            .iter()
            .map(|(node, port)| {
                let port_label = self
                    .graph
                    .node(node)
                    .and_then(|n| base.schema(&n.type_id))
                    .and_then(|s| s.output(port))
                    .map_or_else(|| port.clone(), |o| o.label.clone());
                let label = if many_nodes {
                    format!("{} {port_label}", label_of(node))
                } else {
                    port_label
                };
                CustomOutput {
                    key: unique(&mut out_keys, "out"),
                    label: unique_label(&mut out_labels, label),
                    node: node.clone(),
                    port: port.clone(),
                }
            })
            .collect();
        if outputs.is_empty() {
            return Err(CoreError::Project(
                "these nodes have no outputs to give the custom node".into(),
            ));
        }

        let params: Vec<CustomParam> = params
            .iter()
            .filter(|[node, param]| {
                set.contains(node)
                    && self
                        .graph
                        .node(node)
                        .and_then(|n| base.schema(&n.type_id))
                        .is_some_and(|s| s.param(param).is_some())
            })
            .map(|[node, param]| CustomParam {
                node: node.clone(),
                param: param.clone(),
            })
            .collect();

        let (key, version) = match key {
            Some(k) => (
                k.to_string(),
                self.custom_nodes.get(k).map_or(1, |d| d.version + 1),
            ),
            None => (self.free_custom_key(name), 1),
        };
        let rn = |id: &str| rename.get(id).cloned().unwrap_or_else(|| id.to_string());
        let def = CustomNodeDef {
            key: key.clone(),
            name: name.to_string(),
            description: description.trim().to_string(),
            version,
            nodes: members
                .iter()
                .map(|n| InnerNode {
                    id: rn(&n.id),
                    type_id: n.type_id.clone(),
                    type_version: n.type_version,
                    pos: n.pos,
                    params: n.params.clone(),
                    exposed: n.exposed.clone(),
                })
                .collect(),
            links: inside
                .iter()
                .map(|l| [rn(&l.from.0), l.from.1.clone(), rn(&l.to.0), l.to.1.clone()])
                .collect(),
            origin: None,
            inputs: inputs
                .into_iter()
                .map(|i| CustomInput {
                    targets: i.targets.iter().map(|[n, p]| [rn(n), p.clone()]).collect(),
                    ..i
                })
                .collect(),
            outputs: outputs
                .into_iter()
                .map(|o| CustomOutput {
                    node: rn(&o.node),
                    ..o
                })
                .collect(),
            params: params
                .into_iter()
                .map(|p| CustomParam {
                    node: rn(&p.node),
                    ..p
                })
                .collect(),
        };

        // Place the new use at the top-left of the nodes it replaces.
        let pos = members.iter().fold([f32::MAX, f32::MAX], |p, n| {
            [p[0].min(n.pos[0]), p[1].min(n.pos[1])]
        });
        self.custom_nodes.insert(key.clone(), def.clone());
        let types = registry_with(base, &self.custom_nodes).into_owned();
        let use_id = self.graph.add_node(&types, &def.type_id(), pos)?;
        self.graph.set_tab(&use_id, tab)?;
        if let Some(d) = self.custom_nodes.get_mut(&key) {
            d.origin = Some(use_id.clone());
        }

        // Marks for export move to the matching output of the new node.
        let mut exports = Vec::new();
        for e in &self.exports {
            if set.contains(&e.node)
                && let Some(o) = def
                    .outputs
                    .iter()
                    .find(|o| o.node == rn(&e.node) && o.port == e.port)
            {
                exports.push((o.key.clone(), e.format.clone()));
            }
        }
        for id in &set {
            self.remove_node(id)?;
        }
        for (port, format) in exports {
            self.set_export(&use_id, &port, &format, true)?;
        }
        for l in &incoming {
            if let Some(i) = def
                .inputs
                .iter()
                .find(|i| i.targets.iter().any(|t| t[0] == rn(&l.to.0) && t[1] == l.to.1))
            {
                let _ = self.graph.connect(&types, &l.from.0, &l.from.1, &use_id, &i.key);
            }
        }
        for l in &outgoing {
            if let Some(o) = def
                .outputs
                .iter()
                .find(|o| o.node == rn(&l.from.0) && o.port == l.from.1)
            {
                let _ = self.graph.connect(&types, &use_id, &o.key, &l.to.0, &l.to.1);
            }
        }
        self.refresh_custom_uses(base, &key);
        Ok((key, use_id))
    }

    /// After a custom node's definition changed: bring every use of it up to
    /// date (settings it no longer has are dropped, links to ports it no
    /// longer has are removed).
    pub fn refresh_custom_uses(&mut self, base: &NodeRegistry, key: &str) {
        let Some(def) = self.custom_nodes.get(key) else {
            return;
        };
        let schema = def.schema(base);
        let type_id = def.type_id();
        let ids: Vec<NodeId> = self
            .graph
            .nodes()
            .filter(|n| n.type_id == type_id)
            .map(|n| n.id.clone())
            .collect();
        for id in &ids {
            if let Some(n) = self.graph.nodes.get_mut(id) {
                n.type_version = schema.type_version;
                n.params.retain(|k, v| match schema.param(k) {
                    Some(def) => match def.validate(v) {
                        Ok(valid) => {
                            *v = valid;
                            true
                        }
                        Err(_) => false,
                    },
                    None => false,
                });
                n.exposed.clear();
            }
        }
        let ids: BTreeSet<&NodeId> = ids.iter().collect();
        self.graph.links.retain(|l| {
            (!ids.contains(&l.to.0) || schema.input(&l.to.1).is_some())
                && (!ids.contains(&l.from.0) || schema.output(&l.from.1).is_some())
        });
        self.exports
            .retain(|e| !ids.contains(&e.node) || schema.output(&e.port).is_some());
    }

    /// Replace a use of a custom node with the nodes inside it (with that use's
    /// settings), wired as the use was. Returns the new nodes' ids.
    pub fn expand_custom_node(&mut self, base: &NodeRegistry, id: &str) -> Result<Vec<NodeId>> {
        let node = self
            .graph
            .node(id)
            .ok_or_else(|| CoreError::NodeNotFound(id.into()))?
            .clone();
        if !is_custom(&node.type_id) {
            return Err(CoreError::Project(format!("node {id} is not a custom node")));
        }
        let key = &node.type_id[TYPE_PREFIX.len()..];
        let def = self
            .custom_nodes
            .get(key)
            .cloned()
            .ok_or_else(|| CoreError::UnknownNodeType(node.type_id.clone()))?;
        let links: Vec<Link> = self
            .graph
            .links()
            .iter()
            .filter(|l| l.from.0 == id || l.to.0 == id)
            .cloned()
            .collect();
        let exports: Vec<(String, String)> = self
            .exports
            .iter()
            .filter(|e| e.node == id)
            .map(|e| (e.port.clone(), e.format.clone()))
            .collect();
        // New nodes keep their layout inside, placed where the use was.
        let origin = def.nodes.iter().fold([f32::MAX, f32::MAX], |p, n| {
            [p[0].min(n.pos[0]), p[1].min(n.pos[1])]
        });
        // The original use gets its nodes back with their own ids (and seeds).
        let original =
            def.origin.as_deref() == Some(id) && def.nodes.iter().all(|n| self.graph.node(&n.id).is_none());
        let mut ids: BTreeMap<String, NodeId> = BTreeMap::new();
        for inner in &def.nodes {
            let pos = [
                node.pos[0] + inner.pos[0] - origin[0],
                node.pos[1] + inner.pos[1] - origin[1],
            ];
            let new_id = if original {
                if base.get(&inner.type_id).is_none() {
                    return Err(CoreError::UnknownNodeType(inner.type_id.clone()));
                }
                self.graph.insert_raw(NodeInstance {
                    id: inner.id.clone(),
                    type_id: inner.type_id.clone(),
                    type_version: inner.type_version,
                    pos,
                    params: BTreeMap::new(),
                    species_traits: Default::default(),
                    exposed: BTreeSet::new(),
                    tab: node.tab,
                });
                inner.id.clone()
            } else {
                self.graph.add_node(base, &inner.type_id, pos)?
            };
            let n = self.graph.nodes.get_mut(&new_id).expect("just added");
            n.params = inner.params.clone();
            n.exposed = inner.exposed.clone();
            n.tab = node.tab;
            for p in def.params.iter().filter(|p| p.node == inner.id) {
                if let Some(v) = node.params.get(&CustomNodeDef::param_key(&p.node, &p.param)) {
                    n.params.insert(p.param.clone(), v.clone());
                }
            }
            ids.insert(inner.id.clone(), new_id);
        }
        self.remove_node(id)?;
        if original && let Some(d) = self.custom_nodes.get_mut(key) {
            d.origin = None;
        }
        for [a, ap, b, bp] in &def.links {
            self.graph.connect(base, &ids[a], ap, &ids[b], bp)?;
        }
        for l in &links {
            if l.to.0 == id {
                if let Some(i) = def.inputs.iter().find(|i| i.key == l.to.1) {
                    for [n, p] in &i.targets {
                        let _ = self.graph.connect(base, &l.from.0, &l.from.1, &ids[n], p);
                    }
                }
            } else if let Some(o) = def.outputs.iter().find(|o| o.key == l.from.1) {
                let _ = self.graph.connect(base, &ids[&o.node], &o.port, &l.to.0, &l.to.1);
            }
        }
        for (port, format) in exports {
            if let Some(o) = def.outputs.iter().find(|o| o.key == port) {
                self.set_export(&ids[&o.node], &o.port, &format, true)?;
            }
        }
        Ok(def.nodes.iter().map(|n| ids[&n.id].clone()).collect())
    }

    /// Add (or update) a custom node from the user's library. A newer version
    /// replaces this project's copy and updates every use of it.
    pub fn add_custom_def(&mut self, base: &NodeRegistry, def: CustomNodeDef) -> Result<String> {
        if def.nodes.iter().any(|n| base.get(&n.type_id).is_none()) {
            return Err(CoreError::Project(format!(
                "the custom node '{}' uses node types this version doesn't have",
                def.name
            )));
        }
        let key = def.key.clone();
        let newer = self
            .custom_nodes
            .get(&key)
            .is_none_or(|d| def.version > d.version);
        if newer {
            self.custom_nodes.insert(key.clone(), def);
            self.refresh_custom_uses(base, &key);
        }
        Ok(key)
    }

    /// Delete a custom node's definition; refused while it is used.
    pub fn remove_custom_def(&mut self, key: &str) -> Result<()> {
        let type_id = format!("{TYPE_PREFIX}{key}");
        if self.graph.nodes().any(|n| n.type_id == type_id) {
            return Err(CoreError::Project(
                "this custom node is still used in the graph".into(),
            ));
        }
        self.custom_nodes.remove(key);
        Ok(())
    }
}

// ---- editing a custom node's insides ------------------------------------------

impl CustomNodeDef {
    /// The nodes inside as a graph, to check links and settings with the
    /// graph's own rules.
    fn inner_graph(&self) -> Graph {
        let mut g = Graph::new();
        for n in &self.nodes {
            g.insert_raw(NodeInstance {
                id: n.id.clone(),
                type_id: n.type_id.clone(),
                type_version: n.type_version,
                pos: n.pos,
                params: n.params.clone(),
                species_traits: Default::default(),
                exposed: n.exposed.clone(),
                tab: Tab::Terrain,
            });
        }
        g.links = self
            .links
            .iter()
            .map(|[a, ap, b, bp]| Link {
                from: (a.clone(), ap.clone()),
                to: (b.clone(), bp.clone()),
            })
            .collect();
        g.links.sort();
        g
    }

    /// Take the nodes and links from `g`, and drop inputs, outputs and shown
    /// settings that no longer lead anywhere.
    fn set_inner_graph(&mut self, g: &Graph) {
        self.nodes = g
            .nodes()
            .map(|n| InnerNode {
                id: n.id.clone(),
                type_id: n.type_id.clone(),
                type_version: n.type_version,
                pos: n.pos,
                params: n.params.clone(),
                exposed: n.exposed.clone(),
            })
            .collect();
        self.links = g
            .links()
            .iter()
            .map(|l| [l.from.0.clone(), l.from.1.clone(), l.to.0.clone(), l.to.1.clone()])
            .collect();
        let has = |id: &str| g.node(id).is_some();
        for i in &mut self.inputs {
            // An input linked inside is no longer fed from outside.
            i.targets.retain(|[n, p]| has(n) && g.link_into(n, p).is_none());
        }
        self.inputs.retain(|i| !i.targets.is_empty());
        self.outputs.retain(|o| has(&o.node));
        self.params.retain(|p| has(&p.node));
    }

    /// The input and output port definitions of an inner node.
    fn inner_ports(&self, base: &NodeRegistry, node: &str) -> Result<(Vec<PortDef>, Vec<PortDef>)> {
        let n = self
            .inner(node)
            .ok_or_else(|| CoreError::NodeNotFound(node.into()))?;
        let schema = base
            .schema(&n.type_id)
            .ok_or_else(|| CoreError::UnknownNodeType(n.type_id.clone()))?;
        Ok((schema.input_ports(&n.exposed), schema.outputs.clone()))
    }
}

/// `want`, or `want2`, `want3`… (`want 2`… when `spaced`) if taken.
fn free_name<'a>(taken: impl Iterator<Item = &'a String>, want: &str, spaced: bool) -> String {
    let taken: BTreeSet<&String> = taken.collect();
    let mut name = want.to_string();
    let mut n = 2;
    while taken.contains(&name) {
        name = if spaced {
            format!("{want} {n}")
        } else {
            format!("{want}{n}")
        };
        n += 1;
    }
    name
}

impl Project {
    /// Change custom node `key` with `f`; then it is a new version and every
    /// use of it is brought up to date.
    fn edit_custom<R>(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        f: impl FnOnce(&mut CustomNodeDef, &mut Graph) -> Result<R>,
    ) -> Result<R> {
        let mut def = self
            .custom_nodes
            .get(key)
            .cloned()
            .ok_or_else(|| CoreError::UnknownNodeType(format!("{TYPE_PREFIX}{key}")))?;
        let r = f(&mut def, &mut self.graph)?;
        def.version += 1;
        self.custom_nodes.insert(key.to_string(), def);
        self.refresh_custom_uses(base, key);
        Ok(r)
    }

    /// The id a node inside a use of a custom node is computed under, e.g. to
    /// preview it: see [`Flattened`].
    pub fn custom_inner_eval_id(&self, use_id: &str, inner: &str) -> Option<String> {
        let node = self.graph.node(use_id)?;
        let def = self.custom_nodes.get(node.type_id.strip_prefix(TYPE_PREFIX)?)?;
        def.inner(inner)?;
        let original = def.origin.as_deref() == Some(use_id)
            && def.nodes.iter().all(|n| self.graph.node(&n.id).is_none());
        Some(if original {
            inner.to_string()
        } else {
            format!("{use_id}{ID_SEPARATOR}{inner}")
        })
    }

    /// Add a node inside a custom node. Returns its id, unique in the project
    /// (so the use made from the original nodes keeps plain ids).
    pub fn custom_add_node(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        type_id: &str,
        pos: [f32; 2],
    ) -> Result<NodeId> {
        if is_custom(type_id) {
            return Err(CoreError::Project(
                "custom nodes can't contain other custom nodes yet".into(),
            ));
        }
        let version = base
            .schema(type_id)
            .ok_or_else(|| CoreError::UnknownNodeType(type_id.into()))?
            .type_version;
        self.edit_custom(base, key, |def, graph| {
            let id = graph.allocate_id();
            def.nodes.push(InnerNode {
                id: id.clone(),
                type_id: type_id.into(),
                type_version: version,
                pos,
                params: BTreeMap::new(),
                exposed: BTreeSet::new(),
            });
            Ok(id)
        })
    }

    /// Delete nodes inside a custom node, with their links, and the inputs,
    /// outputs and shown settings that led to them.
    pub fn custom_remove_nodes(&mut self, base: &NodeRegistry, key: &str, ids: &[&str]) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            let mut g = def.inner_graph();
            for id in ids {
                g.remove_node(id)?;
            }
            def.set_inner_graph(&g);
            Ok(())
        })
    }

    pub fn custom_move_node(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        id: &str,
        pos: [f32; 2],
    ) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            let n = def
                .nodes
                .iter_mut()
                .find(|n| n.id == id)
                .ok_or_else(|| CoreError::NodeNotFound(id.into()))?;
            n.pos = pos;
            Ok(())
        })
    }

    /// Set a setting of a node inside, checked like any node's. Returns the
    /// value stored.
    pub fn custom_set_param(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        id: &str,
        param: &str,
        value: ParamValue,
    ) -> Result<ParamValue> {
        self.edit_custom(base, key, |def, _| {
            let mut g = def.inner_graph();
            let stored = g.set_param(base, id, param, value)?;
            def.set_inner_graph(&g);
            Ok(stored)
        })
    }

    /// Link two nodes inside a custom node.
    pub fn custom_connect(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        from: (&str, &str),
        to: (&str, &str),
    ) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            let mut g = def.inner_graph();
            g.connect(base, from.0, from.1, to.0, to.1)?;
            def.set_inner_graph(&g);
            Ok(())
        })
    }

    /// Remove the link into an input inside a custom node, from another node
    /// inside or from one of the custom node's inputs.
    pub fn custom_disconnect(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        to: &str,
        to_port: &str,
    ) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            let mut g = def.inner_graph();
            g.disconnect(to, to_port);
            def.set_inner_graph(&g);
            for i in &mut def.inputs {
                i.targets.retain(|[n, p]| !(n == to && p == to_port));
            }
            def.inputs.retain(|i| !i.targets.is_empty());
            Ok(())
        })
    }

    /// Feed an input inside from the custom node's input `input` (a new input
    /// when `None`). Returns the input's key.
    pub fn custom_link_input(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        input: Option<&str>,
        node: &str,
        port: &str,
    ) -> Result<String> {
        self.edit_custom(base, key, |def, _| {
            let (inputs, _) = def.inner_ports(base, node)?;
            let target = inputs
                .iter()
                .find(|p| p.key == port)
                .ok_or_else(|| CoreError::PortNotFound {
                    node: node.into(),
                    port: port.into(),
                })?
                .clone();
            // One source per input: drop a link inside and other inputs.
            let mut g = def.inner_graph();
            g.disconnect(node, port);
            def.set_inner_graph(&g);
            for i in &mut def.inputs {
                i.targets.retain(|[n, p]| !(n == node && p == port));
            }
            let found = input.and_then(|k| def.inputs.iter().position(|i| i.key == k));
            let k = match found {
                Some(i) => {
                    def.inputs[i].targets.push([node.into(), port.into()]);
                    def.inputs[i].key.clone()
                }
                None => {
                    let k = free_name(def.inputs.iter().map(|i| &i.key), "in", false);
                    let label = free_name(def.inputs.iter().map(|i| &i.label), &target.label, true);
                    def.inputs.push(CustomInput {
                        key: k.clone(),
                        label,
                        targets: vec![[node.into(), port.into()]],
                    });
                    k
                }
            };
            def.inputs.retain(|i| !i.targets.is_empty());
            Ok(k)
        })
    }

    /// Make an output inside one of the custom node's outputs: `output`
    /// (pointed at it instead) or a new one when `None`. Returns its key.
    pub fn custom_link_output(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        output: Option<&str>,
        node: &str,
        port: &str,
    ) -> Result<String> {
        self.edit_custom(base, key, |def, _| {
            let (_, outputs) = def.inner_ports(base, node)?;
            let source = outputs
                .iter()
                .find(|p| p.key == port)
                .ok_or_else(|| CoreError::PortNotFound {
                    node: node.into(),
                    port: port.into(),
                })?
                .clone();
            match output.and_then(|k| def.outputs.iter().position(|o| o.key == k)) {
                Some(i) => {
                    def.outputs[i].node = node.into();
                    def.outputs[i].port = port.into();
                    Ok(def.outputs[i].key.clone())
                }
                None => {
                    let k = free_name(def.outputs.iter().map(|o| &o.key), "out", false);
                    let label = free_name(def.outputs.iter().map(|o| &o.label), &source.label, true);
                    def.outputs.push(CustomOutput {
                        key: k.clone(),
                        label,
                        node: node.into(),
                        port: port.into(),
                    });
                    Ok(k)
                }
            }
        })
    }

    pub fn custom_remove_output(&mut self, base: &NodeRegistry, key: &str, output: &str) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            def.outputs.retain(|o| o.key != output);
            Ok(())
        })
    }

    /// Show or hide a setting of a node inside on the custom node.
    pub fn custom_show_param(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        node: &str,
        param: &str,
        shown: bool,
    ) -> Result<()> {
        self.edit_custom(base, key, |def, _| {
            let n = def
                .inner(node)
                .ok_or_else(|| CoreError::NodeNotFound(node.into()))?;
            if base.schema(&n.type_id).and_then(|s| s.param(param)).is_none() {
                return Err(CoreError::InvalidParam {
                    param: param.into(),
                    reason: "no such setting".into(),
                });
            }
            def.params.retain(|p| !(p.node == node && p.param == param));
            if shown {
                def.params.push(CustomParam {
                    node: node.into(),
                    param: param.into(),
                });
            }
            Ok(())
        })
    }

    pub fn custom_rename(
        &mut self,
        base: &NodeRegistry,
        key: &str,
        name: &str,
        description: &str,
    ) -> Result<()> {
        if name.trim().is_empty() {
            return Err(CoreError::Project("give the custom node a name".into()));
        }
        self.edit_custom(base, key, |def, _| {
            def.name = name.trim().into();
            def.description = description.trim().into();
            Ok(())
        })
    }
}
