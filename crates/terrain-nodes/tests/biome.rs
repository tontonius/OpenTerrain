use terrain_core::{EvalOptions, GridSpec, ParamValue, Project, evaluate_node};
use terrain_nodes::biome::{bundled_preset, insert_bundle};
#[test]
fn every_bundle_resolves_builds_and_preserves_unrelated_work() {
    let reg = terrain_nodes::registry();
    for climate in &terrain_sim::biome::BIOMES[..8] {
        let mut p = Project::default();
        p.world.size_m = [256., 256.];
        let terrain = p.graph.add_node(&reg, "primitive.constant", [0., 0.]).unwrap();
        p.graph
            .set_param(&reg, &terrain, "height_m", ParamValue::Float(0.))
            .unwrap();
        let before = p.clone();
        let ids = insert_bundle(&mut p, &reg, &terrain, "out", climate, bundled_preset).unwrap();
        assert_eq!(p.graph.node(&terrain), before.graph.node(&terrain));
        let id = ids.last().unwrap();
        let spec = GridSpec::full_world(&p.world, 65).unwrap();
        let out = evaluate_node(&p.graph, &reg, &p.world, spec, id, &EvalOptions::default()).unwrap();
        assert!(out["points"].points().is_some());
        let (reload, warnings) = Project::from_json(&p.to_json().unwrap(), &reg).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(reload.graph, p.graph);
    }
}
#[test]
fn failed_bundle_is_atomic() {
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let source = p.graph.add_node(&reg, "primitive.constant", [0., 0.]).unwrap();
    let before = p.clone();
    assert!(insert_bundle(&mut p, &reg, &source, "out", "unknown", bundled_preset).is_err());
    assert_eq!(p.graph, before.graph);
    assert!(
        insert_bundle(&mut p, &reg, &source, "out", "boreal", |_| Err(
            terrain_core::CoreError::Preset("missing reference".into())
        ))
        .is_err()
    );
    assert_eq!(p.graph, before.graph);
}
