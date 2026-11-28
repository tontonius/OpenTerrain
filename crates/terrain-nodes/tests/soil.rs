mod support;

use std::collections::BTreeMap;

use support::registry;
use terrain_core::tiled::evaluate_tiled;
use terrain_core::{EvalOptions, FieldUnit, GridSpec, ParamValue, Project, Value, evaluate_node};

fn project() -> (Project, String) {
    let reg = registry();
    let mut p = Project::default();
    p.world.size_m = [512.0, 512.0];
    let cone = p.graph.add_node(&reg, "primitive.cone", [0.0, 0.0]).unwrap();
    let soil = p.graph.add_node(&reg, "data.soil", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &cone, "out", &soil, "in").unwrap();
    p.graph
        .set_param(&reg, &soil, "analysis_detail_m", ParamValue::Float(16.0))
        .unwrap();
    (p, soil)
}

fn output(p: &Project, id: &str, res: u32) -> BTreeMap<String, Value> {
    evaluate_node(
        &p.graph,
        &registry(),
        &p.world,
        GridSpec::full_world(&p.world, res).unwrap(),
        id,
        &EvalOptions::default(),
    )
    .unwrap()
}

#[test]
fn soil_units_and_tiled_outputs_match_direct_across_resolutions() {
    let (p, id) = project();
    let reg = registry();
    let schema = reg.schema("data.soil").unwrap();
    for res in [65, 129] {
        let full = GridSpec::full_world(&p.world, res).unwrap();
        let direct = output(&p, &id, res);
        assert_eq!(direct["soil_depth"].scalar().unwrap().unit, FieldUnit::Metres);
        for tile_size in [17, 43] {
            let targets: Vec<_> = schema
                .outputs
                .iter()
                .map(|o| (id.clone(), o.key.clone()))
                .collect();
            let mut assembled: BTreeMap<String, Vec<f32>> = schema
                .outputs
                .iter()
                .map(|o| (o.key.clone(), vec![f32::NAN; full.len()]))
                .collect();
            evaluate_tiled(
                &p.graph,
                &reg,
                &p.world,
                full,
                &targets,
                tile_size,
                &EvalOptions::default(),
                &mut |tile, _, port, value| {
                    let data = assembled.get_mut(port).unwrap();
                    let offset = tile.core.offset();
                    let samples = value.samples();
                    for y in 0..tile.core.height as usize {
                        let at = (offset[1] as usize + y) * full.width as usize + offset[0] as usize;
                        let src = y * tile.core.width as usize;
                        let n = tile.core.width as usize;
                        data[at..at + n].copy_from_slice(&samples[src..src + n]);
                    }
                    Ok(())
                },
            )
            .unwrap();
            for (key, value) in &direct {
                assert_eq!(value.samples(), assembled[key], "{key}, {res}, tile {tile_size}");
            }
        }
    }
}

#[test]
fn connected_climate_and_sun_fields_feed_soil() {
    let (mut p, id) = project();
    let reg = registry();
    let terrain = p
        .graph
        .nodes()
        .find(|n| n.type_id == "primitive.cone")
        .unwrap()
        .id
        .clone();
    let climate = p.graph.add_node(&reg, "data.climate", [0.0, 0.0]).unwrap();
    let sun = p.graph.add_node(&reg, "data.sun_aspect", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &climate, "in").unwrap();
    p.graph.connect(&reg, &terrain, "out", &sun, "in").unwrap();
    p.graph
        .connect(&reg, &climate, "precipitation", &id, "precipitation")
        .unwrap();
    p.graph
        .connect(&reg, &sun, "heat_load", &id, "heat_load")
        .unwrap();
    let out = output(&p, &id, 65);
    assert!(out.values().all(|v| v.samples().iter().all(|f| f.is_finite())));
}

#[test]
fn draft_v1_soil_migration_preserves_its_math_mode_and_round_trips() {
    let reg = registry();
    let (mut p, id) = project();
    // Draft graphs predate the portable math switch. Pin the old platform
    // math explicitly rather than silently changing an authored terrain.
    p.graph
        .set_param(&reg, &id, "legacy_math", ParamValue::Bool(true))
        .unwrap();
    let expected = output(&p, &id, 65);
    let mut saved: serde_json::Value = serde_json::from_str(&p.to_json().unwrap()).unwrap();
    let node = saved["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["id"] == id)
        .unwrap();
    node["type_version"] = 1.into();
    node["params"].as_object_mut().unwrap().remove("legacy_math");
    let (migrated, warnings) = Project::from_json(&saved.to_string(), &reg).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        migrated.graph.node(&id).unwrap().params["legacy_math"],
        ParamValue::Bool(true)
    );
    let actual = output(&migrated, &id, 65);
    for key in expected.keys() {
        assert_eq!(actual[key].samples(), expected[key].samples(), "legacy {key}");
    }
    let (reloaded, warnings) = Project::from_json(&migrated.to_json().unwrap(), &reg).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(migrated.graph, reloaded.graph);
    let (fresh, fresh_id) = project();
    assert_ne!(
        fresh.graph.node(&fresh_id).unwrap().params.get("legacy_math"),
        Some(&ParamValue::Bool(true))
    );
}
