//! `openterrain validate`: everything wrong with a project, before rendering.
//!
//! Loading is forgiving: it clamps values, drops unknown parameters and bad
//! links, and keeps unknown node types as placeholders, mostly with no more
//! than a warning. That suits opening old files in the editor, but hides
//! mistakes in a file someone just wrote. This reads the raw JSON as well and
//! reports each such repair, then checks what loading doesn't: missing inputs,
//! missing files, exports and unused nodes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

use serde_json::{Value as Json, json};
use terrain_core::{ParamKind, ParamValue, Project};

use crate::{registry_for, show_value};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Error,
    Warning,
    Note,
}

impl Level {
    fn key(self) -> &'static str {
        match self {
            Level::Error => "error",
            Level::Warning => "warning",
            Level::Note => "note",
        }
    }
}

struct Issue {
    level: Level,
    at: String,
    message: String,
}

#[derive(Default)]
struct Report(Vec<Issue>);

impl Report {
    fn add(&mut self, level: Level, at: impl Into<String>, message: impl Into<String>) {
        self.0.push(Issue {
            level,
            at: at.into(),
            message: message.into(),
        });
    }
}

pub fn run(path: &str, flags: &[String]) -> ExitCode {
    let json_out = match flags {
        [] => false,
        [f] if f == "--json" => true,
        _ => {
            eprintln!("error: usage: openterrain validate <project> [--json]");
            return ExitCode::FAILURE;
        }
    };
    let mut report = Report::default();
    check(path, &mut report);
    report.0.sort_by(|a, b| (a.level, &a.at).cmp(&(b.level, &b.at)));

    let errors = report.0.iter().filter(|i| i.level == Level::Error).count();
    let warnings = report.0.iter().filter(|i| i.level == Level::Warning).count();
    if json_out {
        let issues: Vec<Json> = report
            .0
            .iter()
            .map(|i| json!({"level": i.level.key(), "at": i.at, "message": i.message}))
            .collect();
        let out = json!({"ok": errors == 0, "errors": errors, "warnings": warnings, "issues": issues});
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    } else {
        for i in &report.0 {
            let at = if i.at.is_empty() { String::new() } else { format!("{}: ", i.at) };
            println!("{:<8}{at}{}", i.level.key(), i.message);
        }
        println!(
            "{}: {errors} error{}, {warnings} warning{}",
            if errors == 0 { "ok" } else { "invalid" },
            if errors == 1 { "" } else { "s" },
            if warnings == 1 { "" } else { "s" },
        );
    }
    if errors == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn check(path: &str, r: &mut Report) {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return r.add(Level::Error, "", format!("{path}: {e}")),
    };
    // The raw JSON, for what loading would repair silently. (Binary projects
    // are written by the app, so only the loaded checks apply to them.)
    let raw: Option<Json> = match terrain_core::project::ProjectFormat::detect(&bytes) {
        terrain_core::project::ProjectFormat::Json => match serde_json::from_slice(&bytes) {
            Ok(v) => Some(v),
            Err(e) => {
                return r.add(
                    Level::Error,
                    "",
                    format!("not valid JSON at line {}, column {}: {e}", e.line(), e.column()),
                );
            }
        },
        _ => None,
    };

    let base = terrain_nodes::registry();
    let (project, load_warnings) = match Project::from_bytes(&bytes, &base) {
        Ok(p) => p,
        Err(e) => return r.add(Level::Error, "", format!("cannot load: {e}")),
    };
    let registry = registry_for(&base, &project);

    if let Some(raw) = &raw {
        check_raw(raw, &project, &registry, r);
    }
    for w in load_warnings {
        // Unknown types and dropped parameters are reported from the raw file.
        if w.contains("unknown type") {
            continue;
        }
        let level = if w.starts_with("dropped") { Level::Error } else { Level::Warning };
        r.add(level, "", w);
    }
    check_loaded(path, &project, &registry, r);
}

fn check_raw(raw: &Json, project: &Project, registry: &terrain_core::NodeRegistry, r: &mut Report) {
    let Some(nodes) = raw.get("nodes").and_then(Json::as_array) else {
        return r.add(Level::Warning, "", "no \"nodes\" array");
    };
    let mut seen = BTreeSet::new();
    for n in nodes {
        let id = n.get("id").and_then(Json::as_str).unwrap_or("?");
        if !seen.insert(id.to_string()) {
            r.add(Level::Error, id, "duplicate node id; only the last one is kept");
        }
        let Some(type_id) = n.get("type").and_then(Json::as_str) else {
            r.add(Level::Error, id, "node has no \"type\"");
            continue;
        };
        let Some(schema) = registry.schema(type_id) else {
            let close = crate::nodes::suggest(type_id, registry.schemas().map(|s| s.type_id.as_str()));
            r.add(
                Level::Error,
                id,
                format!("unknown node type {type_id:?}, kept as an empty placeholder{close}"),
            );
            continue;
        };
        let params: BTreeMap<String, ParamValue> = n
            .get("params")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();
        for (key, value) in &params {
            let at = format!("{id}.{key}");
            let Some(def) = schema.param(key) else {
                let known: Vec<&str> = schema.params.iter().map(|p| p.key.as_str()).collect();
                r.add(
                    Level::Error,
                    at,
                    format!("{type_id} has no parameter {key:?} (it is dropped on load); parameters: {}", known.join(", ")),
                );
                continue;
            };
            match def.validate(value) {
                Err(e) => r.add(Level::Error, at, format!("{e}; it is dropped on load (default {} used)", show_value(&def.default))),
                Ok(v) => {
                    let changed = match (&def.kind, value.as_f64(), v.as_f64()) {
                        (ParamKind::Float { .. } | ParamKind::Int { .. }, Some(a), Some(b)) => a != b,
                        _ => false,
                    };
                    if changed {
                        let range = match &def.kind {
                            ParamKind::Float { min, max, .. } => format!("{min}..{max}"),
                            ParamKind::Int { min, max } => format!("{min}..{max}"),
                            _ => String::new(),
                        };
                        r.add(
                            Level::Warning,
                            at,
                            format!("{} is outside {range}; it is clamped to {}", show_value(value), show_value(&v)),
                        );
                    }
                }
            }
        }
        if let Some(exposed) = n.get("exposed").and_then(Json::as_array) {
            for k in exposed.iter().filter_map(Json::as_str) {
                if !schema.param(k).is_some_and(|d| d.drivable) {
                    r.add(Level::Warning, format!("{id}.{k}"), "exposed, but not a drivable parameter; ignored");
                }
            }
        }
    }
    // Ids the graph will allocate must not collide with hand-written ones.
    let declared = raw.get("next_node_id").and_then(Json::as_u64).unwrap_or(0);
    if declared < project.graph.next_id() && !nodes.is_empty() {
        r.add(
            Level::Note,
            "next_node_id",
            format!("is {declared}, below the highest node id; the loader raises it to {}", project.graph.next_id()),
        );
    }
}

fn check_loaded(path: &str, p: &Project, registry: &terrain_core::NodeRegistry, r: &mut Report) {
    let base_dir = Path::new(path).parent().unwrap_or(Path::new("."));
    for n in p.graph.nodes() {
        let Some(schema) = registry.schema(&n.type_id) else { continue };
        for port in schema.input_ports(&n.exposed) {
            if !port.optional && p.graph.link_into(&n.id, &port.key).is_none() {
                r.add(
                    Level::Error,
                    format!("{}.{}", n.id, port.key),
                    format!("required {} input is not connected; evaluating {} fails", port.ty.key(), n.id),
                );
            }
        }
        for def in &schema.params {
            let ParamKind::File { .. } = def.kind else { continue };
            let Some(file) = n.params.get(&def.key).and_then(ParamValue::as_str) else { continue };
            if !file.is_empty() && !base_dir.join(file).exists() {
                r.add(Level::Error, format!("{}.{}", n.id, def.key), format!("file {file:?} not found"));
            }
        }
    }

    if p.exports.is_empty() {
        r.add(
            Level::Warning,
            "exports",
            "nothing is marked for export; `render` and `stats` need --node (mark one with `openterrain export`)",
        );
    }
    for e in &p.exports {
        let at = format!("export {}.{}", e.node, e.port);
        match p.graph.node(&e.node).and_then(|n| registry.schema(&n.type_id)) {
            Some(s) if s.output(&e.port).is_none() => r.add(Level::Error, at, "the node has no such output"),
            _ => {}
        }
    }

    // Nodes no export depends on do nothing for the result.
    if !p.exports.is_empty() {
        let mut used: BTreeSet<String> = BTreeSet::new();
        for e in &p.exports {
            used.insert(e.node.clone());
            used.extend(p.graph.upstream(&e.node));
        }
        let unused: Vec<&str> = p
            .graph
            .nodes()
            .filter(|n| n.tab.is_terrain() && !used.contains(&n.id))
            .map(|n| n.id.as_str())
            .collect();
        if !unused.is_empty() {
            r.add(Level::Note, "", format!("not used by any export: {}", unused.join(", ")));
        }
    }
}
