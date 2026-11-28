//! Project format 1 is frozen: the projects in `tests/format/v1/` were saved
//! by LibreTerrain 2026.1 and must open, unchanged and without warnings, in
//! every later version. Never regenerate them; see `tests/format/README.md`.

mod support;

use std::path::{Path, PathBuf};

use terrain_core::project::FORMAT_VERSION;
use terrain_core::{EvalOptions, GridSpec, Project, Tab, evaluate_node};

use support::registry;

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/format/v1");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("lterrain" | "jlterrain")
            )
        })
        .collect();
    files.sort();
    assert!(
        files.len() >= 6,
        "format 1 fixtures missing from {}",
        dir.display()
    );
    files
}

/// The project as JSON, without `app_version` (which changes every release).
fn comparable(json: &str) -> serde_json::Value {
    let mut v: serde_json::Value = serde_json::from_str(json).unwrap();
    v.as_object_mut().unwrap().remove("app_version");
    v
}

#[test]
fn format_1_projects_open_without_warnings() {
    let reg = registry();
    for path in fixtures() {
        let (p, warnings) = Project::load(&path, &reg).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(warnings.is_empty(), "{}: {warnings:?}", path.display());
        assert!(!p.exports.is_empty(), "{}: exports lost", path.display());
        // Every exported output still evaluates.
        let spec = GridSpec::full_world(&p.world, 65).unwrap();
        let mut nodes: Vec<&str> = p.exports.iter().map(|e| e.node.as_str()).collect();
        nodes.dedup();
        for node in nodes {
            let out = evaluate_node(&p.graph, &reg, &p.world, spec, node, &EvalOptions::default())
                .unwrap_or_else(|e| panic!("{}: node {node}: {e}", path.display()));
            for e in p.exports.iter().filter(|e| e.node == node) {
                assert!(
                    out.contains_key(&e.port),
                    "{}: {node} has no output {}",
                    path.display(),
                    e.port
                );
            }
        }
    }
}

#[test]
fn binary_and_json_fixtures_hold_the_same_project() {
    let reg = registry();
    for json in fixtures()
        .into_iter()
        .filter(|p| p.extension().unwrap() == "jlterrain")
    {
        let binary = json.with_extension("lterrain");
        let (a, _) = Project::load(&json, &reg).unwrap();
        let (b, _) = Project::load(&binary, &reg).unwrap();
        assert_eq!(a, b, "{} and its .lterrain differ", json.display());
    }
}

/// Saving a format 1 project writes it back exactly as it was. If this fails,
/// the format has changed: new fields must be optional (`#[serde(default)]`)
/// and left out when unset, so files saved by 2026.1 keep their meaning.
/// Anything else needs a new `FORMAT_VERSION` with a migration from 1, and
/// the v1 fixtures stay as they are.
#[test]
fn saving_reproduces_format_1() {
    let reg = registry();
    for path in fixtures()
        .into_iter()
        .filter(|p| p.extension().unwrap() == "jlterrain")
    {
        let original = std::fs::read_to_string(&path).unwrap();
        let (p, _) = Project::from_json(&original, &reg).unwrap();
        let saved = p.to_json().unwrap();
        if FORMAT_VERSION == 1 {
            assert_eq!(
                comparable(&saved),
                comparable(&original),
                "{}: saving changed the project file (see this test's comment)",
                path.display()
            );
        }
        // Whatever the current format, the project survives a save and reload.
        let (again, warnings) = Project::from_json(&saved, &reg).unwrap();
        assert!(warnings.is_empty(), "{}: {warnings:?}", path.display());
        assert_eq!(again, p, "{}: changed by a save and reload", path.display());
    }
}

/// Comment frames are saved in both formats and come back exactly, and a
/// 2026.1 file (which has none) doesn't gain a `frames` entry by being saved.
#[test]
fn comment_frames_survive_save_and_reload() {
    let reg = registry();
    let path = fixtures()
        .into_iter()
        .find(|p| p.extension().unwrap() == "jlterrain")
        .unwrap();
    let (mut p, _) = Project::load(&path, &reg).unwrap();
    assert!(!p.to_json().unwrap().contains("\"frames\""));
    let nodes: Vec<String> = p.graph.nodes().take(2).map(|n| n.id.clone()).collect();
    let ids: Vec<&str> = nodes.iter().map(String::as_str).collect();
    let id = p
        .graph
        .add_frame(Tab::Terrain, "Mountains", [10.0, 20.0], [400.0, 240.0], &ids);
    p.graph.set_frame_color(&id, Some([0.2, 0.4, 0.8])).unwrap();

    let (json, _) = Project::from_json(&p.to_json().unwrap(), &reg).unwrap();
    assert_eq!(json, p, "JSON round trip");
    let (binary, _) = Project::from_binary(&p.to_binary().unwrap(), &reg).unwrap();
    assert_eq!(binary, p, "binary round trip");
    let frame = json.graph.frame(&id).unwrap();
    assert_eq!(frame.title, "Mountains");
    assert_eq!(frame.nodes.len(), 2);

    // Deleting a node takes it out of its frame.
    p.remove_node(&nodes[0]).unwrap();
    assert!(!p.graph.frame(&id).unwrap().nodes.contains(&nodes[0]));
}
