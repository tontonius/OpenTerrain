//! Custom nodes: making one from nodes, using it, editing it and expanding it
//! must never change the terrain.

mod support;

use std::collections::BTreeMap;

use terrain_core::custom::is_custom;
use terrain_core::{EvalOptions, GridSpec, ParamValue, Project, Value, evaluate_node};

use support::registry;

/// Polygons -> Levels -> Blur, all deterministic: no seeds involved.
fn project() -> (Project, [String; 3]) {
    let reg = registry();
    let mut p = Project::default();
    let poly = p.graph.add_node(&reg, "primitive.polygons", [0.0, 0.0]).unwrap();
    let levels = p.graph.add_node(&reg, "adjust.levels", [300.0, 0.0]).unwrap();
    let blur = p.graph.add_node(&reg, "adjust.blur", [600.0, 0.0]).unwrap();
    p.graph.connect(&reg, &poly, "out", &levels, "in").unwrap();
    p.graph.connect(&reg, &levels, "out", &blur, "in").unwrap();
    p.graph
        .set_param(&reg, &levels, "gamma", ParamValue::Float(1.7))
        .unwrap();
    p.set_export(&levels, "out", "exr32", true).unwrap();
    (p, [poly, levels, blur])
}

/// `node.port` of the project, computed the way the app computes it.
fn eval(p: &Project, node: &str, port: &str) -> Vec<f32> {
    let reg = registry();
    let flat = p.flattened().unwrap();
    let (n, port) = flat.resolve(node, port);
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let out = evaluate_node(&flat.graph, &reg, &p.world, spec, &n, &EvalOptions::default()).unwrap();
    match &out[&port] {
        Value::Heightfield(g) | Value::Mask(g) => g.data.clone(),
        other => other.samples().to_vec(),
    }
}

fn gamma_param(levels: &str) -> [String; 2] {
    [levels.to_string(), "gamma".to_string()]
}

#[test]
fn making_a_custom_node_keeps_the_terrain() {
    let reg = registry();
    let (mut p, [poly, levels, blur]) = project();
    let before = eval(&p, &blur, "out");

    let (key, use_id) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[gamma_param(&levels)],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    assert_eq!(key, "shaped_land");
    assert!(
        p.graph.node(&poly).is_none() && p.graph.node(&levels).is_none(),
        "the nodes are replaced"
    );
    assert!(is_custom(&p.graph.node(&use_id).unwrap().type_id));
    assert_eq!(p.graph.links().len(), 1, "the custom node feeds Blur");
    assert_eq!(
        eval(&p, &blur, "out"),
        before,
        "same terrain through the custom node"
    );
    // The export mark moved to the custom node's output.
    assert_eq!(p.exports.len(), 1);
    assert_eq!(p.exports[0].node, use_id);

    // Its schema shows the chosen setting, under the inner node's name, with the value it had.
    let types = p.registry(&reg);
    let schema = types.schema(&p.graph.node(&use_id).unwrap().type_id).unwrap();
    assert_eq!(schema.category, "Custom");
    assert!(schema.inputs.is_empty(), "Polygons needs no input");
    assert_eq!(schema.outputs.len(), 1);
    let gamma = schema.param(&format!("{levels}.gamma")).unwrap();
    assert_eq!(
        (gamma.group.as_str(), &gamma.default),
        ("Levels", &ParamValue::Float(1.7))
    );
    assert_eq!(schema.params.len(), 1, "only the chosen settings");
}

#[test]
fn a_custom_node_setting_acts_like_the_inner_setting() {
    let reg = registry();
    let (mut hand, [_, h_levels, h_blur]) = project();
    hand.graph
        .set_param(&reg, &h_levels, "gamma", ParamValue::Float(0.6))
        .unwrap();
    let expected = eval(&hand, &h_blur, "out");

    let (mut p, [poly, levels, blur]) = project();
    let (_, use_id) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[gamma_param(&levels)],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    let types = p.registry(&reg).into_owned();
    p.graph
        .set_param(
            &types,
            &use_id,
            &format!("{levels}.gamma"),
            ParamValue::Float(0.6),
        )
        .unwrap();
    assert_eq!(eval(&p, &blur, "out"), expected);
}

#[test]
fn expanding_gives_back_the_same_nodes() {
    let reg = registry();
    let (mut p, [poly, levels, blur]) = project();
    let before = eval(&p, &blur, "out");
    let (_, use_id) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[gamma_param(&levels)],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    let ids = p.expand_custom_node(&reg, &use_id).unwrap();
    assert_eq!(ids.len(), 2);
    assert!(p.graph.node(&use_id).is_none());
    assert!(p.graph.nodes().all(|n| !is_custom(&n.type_id)));
    assert_eq!(eval(&p, &blur, "out"), before);
    assert_eq!(p.exports.len(), 1, "the export mark comes back to Levels");
}

#[test]
fn editing_a_custom_node_updates_every_use_and_keeps_their_values() {
    let reg = registry();
    let (mut p, [poly, levels, _]) = project();
    let (key, first) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[gamma_param(&levels)],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    let gamma_key = format!("{levels}.gamma");
    let type_id = p.graph.node(&first).unwrap().type_id.clone();
    let types = p.registry(&reg).into_owned();
    let second = p.graph.add_node(&types, &type_id, [0.0, 400.0]).unwrap();
    p.graph
        .set_param(&types, &second, &gamma_key, ParamValue::Float(2.5))
        .unwrap();

    // Edit the first use: expand it, change a hidden setting, save it back.
    let inner: Vec<String> = p.custom_nodes[&key].nodes.iter().map(|n| n.id.clone()).collect();
    let fresh = p.expand_custom_node(&reg, &first).unwrap();
    p.graph
        .set_param(&reg, &fresh[1], "in_high_m", ParamValue::Float(1500.0))
        .unwrap();
    let rename: BTreeMap<String, String> = fresh.iter().cloned().zip(inner.iter().cloned()).collect();
    let refs: Vec<&str> = fresh.iter().map(String::as_str).collect();
    let (same, _) = p
        .make_custom_node(
            &reg,
            &refs,
            "Shaped Land",
            "",
            &[[fresh[1].clone(), "gamma".into()]],
            Some(&key),
            &rename,
        )
        .unwrap();
    assert_eq!(same, key);
    let def = &p.custom_nodes[&key];
    assert_eq!(def.version, 2);
    assert_eq!(def.nodes[1].params["in_high_m"], ParamValue::Float(1500.0));
    assert_eq!(
        p.graph.node(&second).unwrap().params[&gamma_key],
        ParamValue::Float(2.5),
        "the other use keeps its own value"
    );
}

#[test]
fn custom_nodes_survive_save_and_reload() {
    let reg = registry();
    let (mut p, [poly, levels, blur]) = project();
    p.make_custom_node(
        &reg,
        &[&poly, &levels],
        "Shaped Land",
        "Land from polygons",
        &[gamma_param(&levels)],
        None,
        &BTreeMap::new(),
    )
    .unwrap();
    let before = eval(&p, &blur, "out");
    let (json, warnings) = Project::from_json(&p.to_json().unwrap(), &reg).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(json, p);
    let (binary, _) = Project::from_binary(&p.to_binary().unwrap(), &reg).unwrap();
    assert_eq!(binary, p);
    assert_eq!(eval(&binary, &blur, "out"), before);
    // And as a library file.
    let def = p.custom_nodes.values().next().unwrap();
    let again = terrain_core::CustomNodeDef::from_json(&def.to_json().unwrap()).unwrap();
    assert_eq!(&again, def);
}

#[test]
fn refused_selections() {
    let reg = registry();
    let (mut p, [poly, levels, _]) = project();
    assert!(
        p.make_custom_node(&reg, &[], "X", "", &[], None, &BTreeMap::new())
            .is_err()
    );
    assert!(
        p.make_custom_node(&reg, &[&poly], "  ", "", &[], None, &BTreeMap::new())
            .is_err()
    );
    let (_, use_id) = p
        .make_custom_node(&reg, &[&poly, &levels], "A", "", &[], None, &BTreeMap::new())
        .unwrap();
    let err = p
        .make_custom_node(&reg, &[&use_id], "B", "", &[], None, &BTreeMap::new())
        .unwrap_err();
    assert!(err.to_string().contains("can't contain other custom nodes"));
}

/// Seeded nodes (noise) keep their pattern: the use made from them keeps
/// their ids; other uses get patterns of their own.
#[test]
fn random_patterns_survive_making_and_expanding() {
    let reg = registry();
    let mut p = Project::default();
    let noise = p.graph.add_node(&reg, "noise.perlin", [0.0, 0.0]).unwrap();
    let levels = p.graph.add_node(&reg, "adjust.levels", [300.0, 0.0]).unwrap();
    let blur = p.graph.add_node(&reg, "adjust.blur", [600.0, 0.0]).unwrap();
    p.graph.connect(&reg, &noise, "out", &levels, "in").unwrap();
    p.graph.connect(&reg, &levels, "out", &blur, "in").unwrap();
    let before = eval(&p, &blur, "out");

    let (key, first) = p
        .make_custom_node(&reg, &[&noise, &levels], "Noise", "", &[], None, &BTreeMap::new())
        .unwrap();
    assert_eq!(
        eval(&p, &blur, "out"),
        before,
        "same pattern through the custom node"
    );

    let types = p.registry(&reg).into_owned();
    let type_id = p.graph.node(&first).unwrap().type_id.clone();
    let second = p.graph.add_node(&types, &type_id, [0.0, 400.0]).unwrap();
    assert_ne!(
        eval(&p, &second, "out"),
        eval(&p, &first, "out"),
        "another use has its own pattern"
    );

    // Editing round trip: expand the original use, save it back.
    let fresh = p.expand_custom_node(&reg, &first).unwrap();
    assert_eq!(
        fresh,
        [noise.clone(), levels.clone()],
        "the original nodes come back with their ids"
    );
    assert_eq!(eval(&p, &blur, "out"), before);
    let rename: BTreeMap<String, String> = fresh.iter().map(|id| (id.clone(), id.clone())).collect();
    let refs: Vec<&str> = fresh.iter().map(String::as_str).collect();
    p.make_custom_node(&reg, &refs, "Noise", "", &[], Some(&key), &rename)
        .unwrap();
    assert_eq!(
        eval(&p, &blur, "out"),
        before,
        "and the same pattern after saving the edit"
    );
}

/// Editing a custom node's insides (as the edit tab does) updates every use.
#[test]
fn editing_inside_updates_every_use() {
    let reg = registry();
    let (mut p, [poly, levels, blur]) = project();
    let (key, first) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    let before = eval(&p, &blur, "out");

    // Add a Blur inside, between Levels and the output.
    let inner_blur = p
        .custom_add_node(&reg, &key, "adjust.blur", [600.0, 0.0])
        .unwrap();
    assert!(
        p.graph.node(&inner_blur).is_none(),
        "added inside, not to the graph"
    );
    p.custom_connect(&reg, &key, (&levels, "out"), (&inner_blur, "in"))
        .unwrap();
    let out = p.custom_nodes[&key].outputs[0].key.clone();
    assert_eq!(
        p.custom_link_output(&reg, &key, Some(&out), &inner_blur, "out")
            .unwrap(),
        out
    );
    p.custom_set_param(&reg, &key, &inner_blur, "radius_m", ParamValue::Float(400.0))
        .unwrap();
    assert_ne!(eval(&p, &blur, "out"), before, "the use now blurs twice");
    assert_eq!(p.custom_nodes[&key].version, 5, "every edit is a new version");

    // Show the inner Blur's radius on the custom node.
    p.custom_show_param(&reg, &key, &inner_blur, "radius_m", true)
        .unwrap();
    let types = p.registry(&reg);
    let schema = types.schema(&p.graph.node(&first).unwrap().type_id).unwrap();
    assert!(schema.param(&format!("{inner_blur}.radius_m")).is_some());

    // A new input: the Blur's strength port isn't exposed, so feed Levels
    // from outside instead of Polygons.
    let input = p.custom_link_input(&reg, &key, None, &levels, "in").unwrap();
    let schema = p
        .registry(&reg)
        .schema(&p.graph.node(&first).unwrap().type_id)
        .unwrap()
        .clone();
    assert!(
        schema.input(&input).is_some(),
        "the custom node has the new input"
    );
    assert!(
        !p.custom_nodes[&key]
            .links
            .iter()
            .any(|l| l[2] == levels && l[3] == "in"),
        "an input fed from outside isn't linked inside"
    );

    // Removing the inner Blur drops its output: the use keeps a Levels output only if linked.
    p.custom_remove_nodes(&reg, &key, &[&inner_blur]).unwrap();
    assert!(p.custom_nodes[&key].outputs.is_empty());
    assert!(p.custom_nodes[&key].params.is_empty());
    assert!(
        p.graph.links().iter().all(|l| l.from.0 != first),
        "links from a port that's gone are removed"
    );
}

/// Previewing a node inside: the original use computes it under its own id,
/// other uses under `use~inner`.
#[test]
fn inner_nodes_have_an_eval_id_per_use() {
    let reg = registry();
    let (mut p, [poly, levels, _]) = project();
    let (key, first) = p
        .make_custom_node(
            &reg,
            &[&poly, &levels],
            "Shaped Land",
            "",
            &[],
            None,
            &BTreeMap::new(),
        )
        .unwrap();
    let types = p.registry(&reg).into_owned();
    let type_id = p.graph.node(&first).unwrap().type_id.clone();
    let second = p.graph.add_node(&types, &type_id, [0.0, 400.0]).unwrap();
    assert_eq!(p.custom_inner_eval_id(&first, &levels).unwrap(), levels);
    assert_eq!(
        p.custom_inner_eval_id(&second, &levels).unwrap(),
        format!("{second}~{levels}")
    );
    assert!(p.custom_inner_eval_id(&second, "n_ffff").is_none());
    // Both compute.
    let _ = eval(&p, &levels, "out");
    let _ = eval(&p, &format!("{second}~{levels}"), "out");
    p.custom_rename(&reg, &key, "Land", "New").unwrap();
    assert_eq!(p.custom_nodes[&key].name, "Land");
    assert!(p.custom_rename(&reg, &key, " ", "").is_err());
}
