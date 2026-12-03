//! Project files, versioned from day one, with no computed data inside them
//! except an optional small preview of the terrain ([`ProjectPreview`]).
//!
//! - `.lterrain` (the default): binary. An 8-byte magic, a little-endian `u32`
//!   container version, then the project as deflated MessagePack.
//! - `.jlterrain`: the same project as human-readable JSON, for diffs, reviews
//!   and bug reports.
//!
//! Both hold exactly the same data and either can be opened whatever its
//! extension: loading looks at the file's first bytes, so `.lterrain` files
//! saved as JSON by earlier versions still open.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::custom::{CustomNodeDef, is_custom, registry_with};
use crate::error::{CoreError, Result};
use crate::graph::{Frame, Graph, Link, NodeInstance};
use crate::node::NodeRegistry;
use crate::preview::ProjectPreview;
use crate::water::WaterAppearance;
use crate::world::World;

/// Current project file format version.
pub const FORMAT_VERSION: u32 = 2;

/// File extension for binary projects, the default (without the dot).
pub const EXTENSION: &str = "lterrain";

/// File extension for JSON projects (without the dot).
pub const JSON_EXTENSION: &str = "jlterrain";

/// First bytes of a binary project file.
pub const BINARY_MAGIC: &[u8; 8] = b"LTERRAIN";

/// Version of the binary container (magic, version, deflated MessagePack).
/// The project inside carries its own `format_version`.
pub const BINARY_VERSION: u32 = 1;

/// How a project file is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectFormat {
    /// `.lterrain`: deflated MessagePack.
    Binary,
    /// `.jlterrain`: pretty JSON.
    Json,
}

impl ProjectFormat {
    /// The format a file is saved in, from its extension: `.jlterrain` is
    /// JSON, anything else binary.
    pub fn for_path(path: &Path) -> Self {
        match path.extension() {
            Some(e) if e.eq_ignore_ascii_case(JSON_EXTENSION) => Self::Json,
            _ => Self::Binary,
        }
    }

    /// The format of file contents, from their first bytes.
    pub fn detect(bytes: &[u8]) -> Self {
        if bytes.starts_with(BINARY_MAGIC) {
            Self::Binary
        } else {
            Self::Json
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Binary => EXTENSION,
            Self::Json => JSON_EXTENSION,
        }
    }
}

/// An output marked for export in one format. An output exported in two
/// formats has two entries.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExportSpec {
    pub node: String,
    pub port: String,
    pub format: String,
    /// File name to write, without the extension; `None` names the file
    /// after the node and output (see `export::output_basename`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The engine the export was set up for (an
    /// [`ExportPreset`](crate::export::ExportPreset) key such as "unreal"),
    /// which chose its format and checks the build size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
}

impl ExportSpec {
    /// `node.port` written as `format`, named automatically.
    pub fn new(node: &str, port: &str, format: &str) -> Self {
        Self {
            node: node.into(),
            port: port.into(),
            format: format.into(),
            name: None,
            preset: None,
        }
    }
}

/// Build settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildSettings {
    pub resolution: u32,
    pub folder: String,
    /// Builds above [`crate::tiled::TILED_ABOVE`] are computed in tiles of
    /// this many samples per side: smaller uses less memory.
    #[serde(default = "default_tile_size")]
    pub tile_size: u32,
    /// Write each image as a grid of tile files instead of one file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_tiles: Option<FileTiles>,
}

fn default_tile_size() -> u32 {
    crate::tiled::DEFAULT_TILE_SIZE
}

/// Images written as tiles, e.g. for Unreal World Partition. Neighbouring
/// tiles share their edge row or column of samples, like landscape
/// components, so a build of `n × (size - 1) + 1` samples splits evenly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FileTiles {
    /// Samples per tile side, shared edge included (e.g. 1009, 2017, 4033).
    pub size: u32,
    /// File name pattern: `{name}` is the usual file name, `{x}` and `{y}`
    /// the tile's column and row, counted from 0.
    #[serde(default = "default_tile_pattern")]
    pub pattern: String,
}

pub fn default_tile_pattern() -> String {
    "{name}_x{x}_y{y}".into()
}

impl Default for BuildSettings {
    fn default() -> Self {
        Self {
            resolution: 2048,
            folder: "output/".into(),
            tile_size: default_tile_size(),
            file_tiles: None,
        }
    }
}

/// A whole project: world, graph, export marks, build settings and UI state.
#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    pub world: World,
    pub graph: Graph,
    pub exports: Vec<ExportSpec>,
    /// The node marked as the finished terrain, whose heightfield exports
    /// follow it; `None` lets [`Project::terrain_node`] pick one.
    pub terrain: Option<String>,
    pub build: BuildSettings,
    pub water_appearance: WaterAppearance,
    /// Editor state (viewed node, camera, ...). Opaque to the engine.
    pub ui: serde_json::Value,
    /// Definitions of the custom nodes this project uses, by key (see
    /// [`crate::custom`]).
    pub custom_nodes: BTreeMap<String, CustomNodeDef>,
    /// The terrain last shown, for a first look while the project opens.
    pub preview: Option<ProjectPreview>,
}

impl Project {
    /// Remove a node, its links and its export marks.
    pub fn remove_node(&mut self, id: &str) -> Result<()> {
        self.graph.remove_node(id)?;
        self.exports.retain(|e| e.node != id);
        if self.terrain.as_deref() == Some(id) {
            self.terrain = None;
        }
        Ok(())
    }

    /// The first heightfield output of `node`, if it has one.
    pub fn heightfield_output(&self, registry: &NodeRegistry, node: &str) -> Option<String> {
        let registry = self.registry(registry);
        let schema = registry.schema(&self.graph.node(node)?.type_id)?;
        schema
            .outputs
            .iter()
            .find(|o| o.ty == crate::node::PortType::Heightfield)
            .map(|o| o.key.clone())
    }

    /// The finished terrain: the marked node if it still exists, otherwise
    /// the end of the chain, a node whose heightfield no other heightfield
    /// node is made from (masks and colours built on it don't count).
    /// When several qualify, one already exported wins, then the one with
    /// the most nodes upstream (the main chain rather than a side branch).
    pub fn terrain_node(&self, registry: &NodeRegistry) -> Option<String> {
        if let Some(node) = &self.terrain
            && self.graph.node(node).is_some()
        {
            return Some(node.clone());
        }
        let mut best: Option<(bool, usize, String)> = None;
        for node in self.graph.nodes() {
            let Some(port) = self.heightfield_output(registry, &node.id) else { continue };
            // Masks, colours and other analysis can read it; a node that
            // makes a heightfield from it carries the terrain on.
            let carried_on = self.graph.links().iter().any(|l| {
                l.from.0 == node.id
                    && l.from.1 == port
                    && self.heightfield_output(registry, &l.to.0).is_some()
            });
            if carried_on {
                continue;
            }
            let exported = self.exports.iter().any(|e| e.node == node.id);
            let rank = (exported, self.upstream_count(&node.id), node.id.clone());
            if best.as_ref().is_none_or(|b| (rank.0, rank.1) > (b.0, b.1)) {
                best = Some(rank);
            }
        }
        best.map(|(_, _, id)| id)
    }

    fn upstream_count(&self, node: &str) -> usize {
        let mut seen = BTreeSet::new();
        let mut stack = vec![node.to_string()];
        while let Some(id) = stack.pop() {
            for link in self.graph.links().iter().filter(|l| l.to.0 == id) {
                if seen.insert(link.from.0.clone()) {
                    stack.push(link.from.0.clone());
                }
            }
        }
        seen.len()
    }

    /// Mark `node` as the finished terrain (`None` goes back to picking it
    /// automatically). Exports of the previous terrain's heightfield move to
    /// the new one's, so they keep following the terrain.
    pub fn set_terrain(&mut self, registry: &NodeRegistry, node: Option<&str>) -> Result<()> {
        let new_port = match node {
            Some(id) => Some(
                self.heightfield_output(registry, id)
                    .ok_or_else(|| CoreError::Project(format!("{id} has no heightfield output")))?,
            ),
            None => None,
        };
        let old = self.terrain_node(registry);
        let old_port = old.as_deref().and_then(|id| self.heightfield_output(registry, id));
        if let (Some(old), Some(old_port), Some(new), Some(new_port)) = (&old, &old_port, node, &new_port)
            && old != new
        {
            for e in self.exports.iter_mut().filter(|e| &e.node == old && &e.port == old_port) {
                e.node = new.into();
                e.port = new_port.clone();
            }
            self.exports.sort();
            self.exports.dedup();
        }
        self.terrain = node.map(str::to_string);
        Ok(())
    }

    /// Mark or unmark `node.port` for export in `format` (e.g. "exr32").
    pub fn set_export(&mut self, node: &str, port: &str, format: &str, on: bool) -> Result<()> {
        if crate::export::ExportFormat::parse(format).is_none() {
            return Err(CoreError::Project(format!("unknown export format '{format}'")));
        }
        if self.graph.node(node).is_none() {
            return Err(CoreError::NodeNotFound(node.into()));
        }
        let spec = ExportSpec::new(node, port, format);
        self.exports
            .retain(|e| (&e.node, &e.port, &e.format) != (&spec.node, &spec.port, &spec.format));
        if on {
            self.exports.push(spec);
            self.exports.sort();
        }
        Ok(())
    }

    /// Formats `node.port` is marked for.
    pub fn export_formats(&self, node: &str, port: &str) -> Vec<String> {
        self.exports
            .iter()
            .filter(|e| e.node == node && e.port == port)
            .map(|e| e.format.clone())
            .collect()
    }
}

impl Default for Project {
    fn default() -> Self {
        Self {
            world: World::default(),
            graph: Graph::new(),
            exports: Vec::new(),
            terrain: None,
            build: BuildSettings::default(),
            water_appearance: WaterAppearance::default(),
            ui: serde_json::json!({}),
            custom_nodes: BTreeMap::new(),
            preview: None,
        }
    }
}

// ---- on-disk representation ------------------------------------------------

#[derive(Serialize, Deserialize)]
struct ProjectFile {
    format_version: u32,
    app_version: String,
    world: World,
    #[serde(default)]
    next_node_id: u64,
    #[serde(default)]
    nodes: Vec<NodeInstance>,
    #[serde(default)]
    links: Vec<LinkFile>,
    /// Comment frames; omitted when there are none, so projects without
    /// comments save exactly as 2026.1 did (and 2026.1 opens files with them,
    /// ignoring the comments).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frames: Vec<Frame>,
    /// Custom nodes used by the project; omitted when there are none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    custom_nodes: Vec<CustomNodeDef>,
    #[serde(default)]
    exports: Vec<ExportSpec>,
    /// The node marked as the finished terrain; omitted when unmarked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    terrain: Option<String>,
    #[serde(default)]
    build: BuildSettings,
    #[serde(default, skip_serializing_if = "WaterAppearance::is_default")]
    water_appearance: WaterAppearance,
    #[serde(default)]
    ui: serde_json::Value,
    /// Last so the rest of a JSON project reads first; omitted when there
    /// is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    preview: Option<ProjectPreview>,
}

#[derive(Serialize, Deserialize)]
struct LinkFile {
    from: [String; 2],
    to: [String; 2],
}

/// Apply the same node migrations and parameter checks to projects and pasted nodes.
pub(crate) fn prepare_loaded_node(
    node: &mut NodeInstance,
    registry: &NodeRegistry,
    warnings: &mut Vec<String>,
) -> Result<()> {
    node.species_traits.validate()?;
    match registry.get(&node.type_id) {
        None => warnings.push(format!(
            "node {} has unknown type '{}' and was kept as a placeholder",
            node.id, node.type_id
        )),
        Some(kind) => {
            let current = kind.schema().type_version;
            if is_custom(&node.type_id) {
                // A custom node follows its definition in this file.
                node.type_version = current;
            } else if node.type_version < current {
                kind.migrate(node.type_version, &mut node.params)?;
                if kind.report_migration(node.type_version) {
                    warnings.push(format!(
                        "node {} upgraded from version {} to {current}",
                        node.id, node.type_version
                    ));
                }
                node.type_version = current;
            } else if node.type_version > current {
                warnings.push(format!(
                    "node {} was saved by a newer version of '{}'; results may differ",
                    node.id, node.type_id
                ));
            }
            // Drop parameters this version doesn't know (keep the rest).
            let schema = kind.schema();
            node.params.retain(|k, v| match schema.param(k) {
                Some(def) => {
                    if let Ok(valid) = def.validate(v) {
                        *v = valid;
                        true
                    } else {
                        false
                    }
                }
                None => false,
            });
            node.exposed
                .retain(|k| schema.param(k).is_some_and(|d| d.drivable));
        }
    }
    Ok(())
}

impl Project {
    /// Serialise to pretty JSON (the `.jlterrain` format).
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(&self.to_file())? + "\n")
    }

    /// Serialise to the binary `.lterrain` format.
    pub fn to_binary(&self) -> Result<Vec<u8>> {
        use std::io::Write as _;
        let packed = rmp_serde::to_vec_named(&self.to_file())
            .map_err(|e| CoreError::Project(format!("can't encode project: {e}")))?;
        let mut out = Vec::with_capacity(packed.len() / 2 + 16);
        out.extend_from_slice(BINARY_MAGIC);
        out.extend_from_slice(&BINARY_VERSION.to_le_bytes());
        let mut encoder = flate2::write::DeflateEncoder::new(out, flate2::Compression::default());
        encoder.write_all(&packed)?;
        Ok(encoder.finish()?)
    }

    /// Serialise in `format`.
    pub fn to_bytes(&self, format: ProjectFormat) -> Result<Vec<u8>> {
        match format {
            ProjectFormat::Binary => self.to_binary(),
            ProjectFormat::Json => Ok(self.to_json()?.into_bytes()),
        }
    }

    fn to_file(&self) -> ProjectFile {
        ProjectFile {
            format_version: FORMAT_VERSION,
            app_version: crate::APP_VERSION.into(),
            world: self.world.clone(),
            next_node_id: self.graph.next_id(),
            nodes: self.graph.nodes().cloned().collect(),
            links: self
                .graph
                .links()
                .iter()
                .map(|l| LinkFile {
                    from: [l.from.0.clone(), l.from.1.clone()],
                    to: [l.to.0.clone(), l.to.1.clone()],
                })
                .collect(),
            frames: self.graph.frames().cloned().collect(),
            custom_nodes: self.custom_nodes.values().cloned().collect(),
            exports: self.exports.clone(),
            terrain: self.terrain.clone(),
            build: self.build.clone(),
            water_appearance: self.water_appearance,
            ui: self.ui.clone(),
            preview: self.preview.clone(),
        }
    }

    /// Parse a project. Returns the project plus human-readable warnings
    /// (unknown node types, dropped links, migrated nodes).
    ///
    /// Unknown node types are **kept** (so saving again loses nothing); they just
    /// can't be evaluated until a version that knows them opens the file.
    pub fn from_json(json: &str, registry: &NodeRegistry) -> Result<(Project, Vec<String>)> {
        Self::from_file(serde_json::from_str(json)?, registry)
    }

    /// Parse a binary `.lterrain` project. See [`Project::from_json`].
    pub fn from_binary(bytes: &[u8], registry: &NodeRegistry) -> Result<(Project, Vec<String>)> {
        use std::io::Read as _;
        let rest = bytes
            .strip_prefix(BINARY_MAGIC)
            .ok_or_else(|| CoreError::Project("not a binary LibreTerrain project".into()))?;
        let (version, packed) = rest
            .split_first_chunk::<4>()
            .ok_or_else(|| CoreError::Project("binary project is truncated".into()))?;
        let version = u32::from_le_bytes(*version);
        if version > BINARY_VERSION {
            return Err(CoreError::Project(format!(
                "this project was saved by a newer LibreTerrain (binary container {version}, this version reads up to {BINARY_VERSION})"
            )));
        }
        let mut raw = Vec::new();
        flate2::read::DeflateDecoder::new(packed)
            .read_to_end(&mut raw)
            .map_err(|e| CoreError::Project(format!("binary project is damaged: {e}")))?;
        let file = rmp_serde::from_slice(&raw)
            .map_err(|e| CoreError::Project(format!("binary project is damaged: {e}")))?;
        Self::from_file(file, registry)
    }

    /// Parse a project in either format, whatever the file was called.
    pub fn from_bytes(bytes: &[u8], registry: &NodeRegistry) -> Result<(Project, Vec<String>)> {
        match ProjectFormat::detect(bytes) {
            ProjectFormat::Binary => Self::from_binary(bytes, registry),
            ProjectFormat::Json => {
                let json = std::str::from_utf8(bytes)
                    .map_err(|_| CoreError::Project("not a LibreTerrain project".into()))?;
                Self::from_json(json, registry)
            }
        }
    }

    fn from_file(file: ProjectFile, registry: &NodeRegistry) -> Result<(Project, Vec<String>)> {
        if file.format_version > FORMAT_VERSION {
            return Err(CoreError::Project(format!(
                "this project was saved by a newer LibreTerrain (format {}, this version reads up to {FORMAT_VERSION})",
                file.format_version
            )));
        }
        file.world.validate().map_err(CoreError::Project)?;

        let mut warnings = Vec::new();
        let custom_nodes: BTreeMap<String, CustomNodeDef> = file
            .custom_nodes
            .into_iter()
            .map(|d| (d.key.clone(), d))
            .collect();
        let types = registry_with(registry, &custom_nodes);
        let registry: &NodeRegistry = &types;
        let mut graph = Graph::new();
        for mut node in file.nodes {
            prepare_loaded_node(&mut node, registry, &mut warnings)?;
            graph.insert_raw(node);
        }
        graph.next_id = graph.next_id.max(file.next_node_id);

        for l in file.links {
            let link = Link {
                from: (l.from[0].clone(), l.from[1].clone()),
                to: (l.to[0].clone(), l.to[1].clone()),
            };
            let both_known = [&link.from.0, &link.to.0]
                .iter()
                .all(|id| graph.node(id).is_some_and(|n| registry.get(&n.type_id).is_some()));
            if both_known {
                if let Err(e) = graph.connect(registry, &link.from.0, &link.from.1, &link.to.0, &link.to.1) {
                    warnings.push(format!(
                        "dropped link {}.{} -> {}.{}: {e}",
                        link.from.0, link.from.1, link.to.0, link.to.1
                    ));
                }
            } else if graph.node(&link.from.0).is_some() && graph.node(&link.to.0).is_some() {
                // Keep links to placeholder nodes untouched.
                graph.links.push(link);
                graph.links.sort();
            } else {
                warnings.push(format!(
                    "dropped link to missing node {} or {}",
                    link.from.0, link.to.0
                ));
            }
        }

        for f in file.frames {
            graph.insert_frame_raw(f);
        }

        let mut exports = file.exports;
        exports.retain(|e| {
            let keep = graph.node(&e.node).is_some();
            if !keep {
                warnings.push(format!("dropped export of missing node {}", e.node));
            }
            keep
        });
        exports.sort();
        exports.dedup();

        // Older projects kept vegetation in the Terrain tab; it has its own tab now.
        graph.move_vegetation_to_tab(registry);

        Ok((
            Project {
                world: file.world,
                terrain: file.terrain.filter(|id| graph.node(id).is_some()),
                graph,
                exports,
                build: file.build,
                water_appearance: file.water_appearance.clamped(),
                ui: if file.ui.is_null() {
                    serde_json::json!({})
                } else {
                    file.ui
                },
                custom_nodes,
                preview: file.preview,
            },
            warnings,
        ))
    }

    /// Save to `path`: JSON for `.jlterrain`, otherwise binary.
    pub fn save(&self, path: &Path) -> Result<()> {
        let format = ProjectFormat::for_path(path);
        let bytes = self.to_bytes(format)?;
        // Write to a temporary file first so a crash never leaves a half-written project.
        let tmp = path.with_extension(format!("{}.tmp", format.extension()));
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load a project in either format.
    pub fn load(path: &Path, registry: &NodeRegistry) -> Result<(Project, Vec<String>)> {
        Self::from_bytes(&std::fs::read(path)?, registry)
    }
}
