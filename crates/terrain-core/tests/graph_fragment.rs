use terrain_core::error::Result;
use terrain_core::{
    EditState, EvalContext, GraphFragment, History, NodeKind, NodeRegistry, NodeSchema, Outputs, ParamDef,
    ParamValue, PortDef, PortType, Project,
};

struct TestNode(NodeSchema);

impl NodeKind for TestNode {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn evaluate(&self, _: &EvalContext) -> Result<Outputs> {
        unreachable!("clipboard operations do not evaluate nodes");
    }
}

fn setup() -> (NodeRegistry, Project, [String; 3]) {
    let mut registry = NodeRegistry::new();
    registry.register(TestNode(NodeSchema {
        type_id: "test.node".into(),
        type_version: 1,
        label: "Test".into(),
        category: "Test".into(),
        description: String::new(),
        inputs: vec![PortDef::new("in", "Input", PortType::Heightfield)],
        outputs: vec![PortDef::new("out", "Output", PortType::Heightfield)],
        params: vec![ParamDef::float("scale", "Scale", 1.0, 0.0, 10.0).drivable()],
        gpu: false,
    }));
    let mut project = Project::default();
    let ids = [0.0, 100.0, 200.0].map(|x| {
        project
            .graph
            .add_node(&registry, "test.node", [x, x / 2.0])
            .unwrap()
    });
    for pair in ids.windows(2) {
        project
            .graph
            .connect(&registry, &pair[0], "out", &pair[1], "in")
            .unwrap();
    }
    (registry, project, ids)
}

#[test]
fn clipboard_round_trip_preserves_selected_settings_layout_and_internal_links() {
    let (registry, mut project, [a, b, outside]) = setup();
    project
        .graph
        .set_param(&registry, &b, "scale", ParamValue::Float(3.0))
        .unwrap();
    project.graph.set_exposed(&registry, &b, "scale", true).unwrap();
    let mut destination = project.clone();
    let text = GraphFragment::capture(&project, [&b, &a, &b])
        .unwrap()
        .to_text()
        .unwrap();
    assert!(!text.contains(&outside));
    let before = EditState::of(&destination);
    let ids = GraphFragment::from_text(&text)
        .unwrap()
        .insert(&mut destination, &registry, [12.0, 30.0])
        .unwrap();
    assert_eq!(ids.len(), 2);
    assert_eq!(destination.graph.node(&ids[0]).unwrap().pos, [12.0, 30.0]);
    let second = destination.graph.node(&ids[1]).unwrap();
    assert_eq!(second.pos, [112.0, 80.0]);
    assert_eq!(second.params, project.graph.node(&b).unwrap().params);
    assert!(second.exposed.contains("scale"));
    assert_eq!(destination.graph.links().len(), 3);
    assert_eq!(destination.graph.link_into(&ids[1], "in").unwrap().from.0, ids[0]);
    assert_eq!(destination.graph.link_into(&outside, "in").unwrap().from.0, b);

    let after = EditState::of(&destination);
    let mut history = History::default();
    history.record("Paste nodes", None, 0.0, before.clone());
    history.undo(after.clone()).unwrap().0.apply_to(&mut destination);
    assert_eq!(EditState::of(&destination), before);
    history.redo(before).unwrap().0.apply_to(&mut destination);
    assert_eq!(EditState::of(&destination), after);
}

#[test]
fn invalid_fragments_leave_the_destination_and_id_counter_intact() {
    let (registry, mut project, [a, b, outside]) = setup();
    let text = GraphFragment::capture(&project, [&a, &b])
        .unwrap()
        .to_text()
        .unwrap();
    let before = EditState::of(&project);
    let mut invalid: serde_json::Value = serde_json::from_str(&text).unwrap();
    invalid["links"][0]["to"][0] = serde_json::json!(outside);
    assert!(
        GraphFragment::from_text(&invalid.to_string())
            .unwrap()
            .insert(&mut project, &registry, [0.0, 0.0])
            .is_err()
    );
    invalid["links"][0]["to"][0] = serde_json::json!(b);
    invalid["links"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::json!({"from": [b, "out"], "to": [a, "in"]}));
    assert!(
        GraphFragment::from_text(&invalid.to_string())
            .unwrap()
            .insert(&mut project, &registry, [0.0, 0.0])
            .is_err()
    );
    assert_eq!(EditState::of(&project), before);
    assert!(GraphFragment::from_text("ordinary clipboard text").is_err());
}

#[test]
fn a_custom_node_carries_its_definition_to_another_project() {
    let (registry, mut project, [a, _, _]) = setup();
    let (key, node) = project
        .make_custom_node(&registry, &[&a], "Example", "", &[], None, &Default::default())
        .unwrap();
    let text = GraphFragment::capture(&project, [&node])
        .unwrap()
        .to_text()
        .unwrap();
    let mut destination = Project::default();
    let ids = GraphFragment::from_text(&text)
        .unwrap()
        .insert(&mut destination, &registry, [0.0, 0.0])
        .unwrap();
    assert_eq!(
        destination.graph.node(&ids[0]).unwrap().type_id,
        format!("custom.{key}")
    );
    assert_eq!(
        destination.custom_nodes[&key].nodes,
        project.custom_nodes[&key].nodes
    );
    assert!(destination.custom_nodes[&key].origin.is_none());
}
