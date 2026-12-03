//! Exports set up from the editor's Export panel: the terrain flag, file
//! names, engine presets and the R16 format.

mod support;

use terrain_core::export::{ExportFormat, ExportPreset, build_exports};
use terrain_core::project::ExportSpec;
use terrain_core::{EvalOptions, NodeRegistry, Project};

use support::{registry, temp_dir};

/// fBm -> Levels -> Blur, plus a side branch fBm -> Terrace.
fn branched(reg: &NodeRegistry) -> (Project, [String; 4]) {
    let mut p = Project::default();
    let fbm = p.graph.add_node(reg, "noise.fbm", [0.0, 0.0]).unwrap();
    let levels = p.graph.add_node(reg, "adjust.levels", [300.0, 0.0]).unwrap();
    let blur = p.graph.add_node(reg, "adjust.blur", [600.0, 0.0]).unwrap();
    let side = p.graph.add_node(reg, "adjust.levels", [300.0, 200.0]).unwrap();
    p.graph.connect(reg, &fbm, "out", &levels, "in").unwrap();
    p.graph.connect(reg, &levels, "out", &blur, "in").unwrap();
    p.graph.connect(reg, &fbm, "out", &side, "in").unwrap();
    (p, [fbm, levels, blur, side])
}

#[test]
fn terrain_is_the_end_of_the_main_chain_until_marked() {
    let reg = registry();
    let (mut p, [_, levels, blur, side]) = branched(&reg);
    // Blur and the side branch both end a chain; Blur has more upstream.
    assert_eq!(p.terrain_node(&reg).as_deref(), Some(blur.as_str()));
    // An exported end wins over a longer chain.
    p.exports.push(ExportSpec::new(&side, "out", "png16"));
    assert_eq!(p.terrain_node(&reg).as_deref(), Some(side.as_str()));
    // A mark wins over both, even mid-chain.
    p.set_terrain(&reg, Some(&levels)).unwrap();
    assert_eq!(p.terrain_node(&reg).as_deref(), Some(levels.as_str()));
    // A mask read from the end of the chain doesn't carry the terrain on.
    p.set_terrain(&reg, None).unwrap();
    p.exports.clear();
    let slope = p.graph.add_node(&reg, "data.slope", [900.0, 0.0]).unwrap();
    p.graph.connect(&reg, &blur, "out", &slope, "in").unwrap();
    assert_eq!(p.terrain_node(&reg).as_deref(), Some(blur.as_str()));
    p.set_terrain(&reg, Some(&levels)).unwrap();
    // Removing the marked node goes back to picking one.
    p.remove_node(&levels).unwrap();
    assert_eq!(p.terrain, None);
}

#[test]
fn moving_the_terrain_flag_moves_its_height_exports() {
    let reg = registry();
    let (mut p, [fbm, levels, blur, _]) = branched(&reg);
    p.set_terrain(&reg, Some(&blur)).unwrap();
    let mut height = ExportSpec::new(&blur, "out", "png16");
    height.preset = Some("unreal".into());
    p.exports.push(height);
    p.exports.push(ExportSpec::new(&fbm, "out", "png8"));
    p.set_terrain(&reg, Some(&levels)).unwrap();
    assert!(p.exports.iter().any(|e| e.node == levels && e.preset.as_deref() == Some("unreal")));
    assert!(!p.exports.iter().any(|e| e.node == blur));
    // Other exports stay where they were.
    assert!(p.exports.iter().any(|e| e.node == fbm));
}

#[test]
fn terrain_flag_round_trips_through_the_project_file() {
    let reg = registry();
    let (mut p, [_, levels, ..]) = branched(&reg);
    p.set_terrain(&reg, Some(&levels)).unwrap();
    let mut spec = ExportSpec::new(&levels, "out", "r16");
    spec.name = Some("Heightmap".into());
    spec.preset = Some("unity".into());
    p.exports.push(spec.clone());
    let back = Project::from_json(&p.to_json().unwrap(), &reg).unwrap().0;
    assert_eq!(back.terrain.as_deref(), Some(levels.as_str()));
    assert_eq!(back.exports, vec![spec]);
}

#[test]
fn named_r16_export_writes_little_endian_heights() {
    let reg = registry();
    let (p, [_, _, blur, _]) = branched(&reg);
    let mut spec = ExportSpec::new(&blur, "out", "r16");
    spec.name = Some("Terrain height".into());
    let folder = temp_dir("export-targets-r16");
    let written = build_exports(&p, &reg, &[spec], 65, &folder, &EvalOptions::default()).unwrap();
    let file = folder.join("Terrain height.r16");
    assert!(written.contains(&file), "{written:?}");
    let bytes = std::fs::read(&file).unwrap();
    assert_eq!(bytes.len(), 65 * 65 * 2);
    let values: Vec<u16> = bytes.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    assert!(values.iter().any(|&v| v != values[0]), "heights vary");
}

#[test]
fn two_exports_with_one_file_name_are_refused() {
    let reg = registry();
    let (p, [fbm, levels, ..]) = branched(&reg);
    let mut a = ExportSpec::new(&fbm, "out", "png16");
    a.name = Some("height".into());
    let mut b = ExportSpec::new(&levels, "out", "png16");
    b.name = Some("height".into());
    let folder = temp_dir("export-targets-clash");
    let error = build_exports(&p, &reg, &[a, b], 33, &folder, &EvalOptions::default()).unwrap_err();
    assert!(error.to_string().contains("height.png"), "{error}");
}

#[test]
fn presets_pick_formats_and_sizes() {
    assert_eq!(ExportPreset::Unreal.format(), ExportFormat::Png16);
    assert_eq!(ExportPreset::Unity.format(), ExportFormat::R16);
    assert!(ExportPreset::Unreal.fits(2017));
    assert!(!ExportPreset::Unreal.fits(2048));
    assert_eq!(ExportPreset::Unreal.nearest(2048), 2017);
    assert_eq!(ExportPreset::Unity.nearest(2048), 2049);
    assert!(!ExportFormat::R16.supports(terrain_core::node::PortType::ColorMap));
}
