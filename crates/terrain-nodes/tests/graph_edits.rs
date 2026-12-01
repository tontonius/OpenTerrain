use terrain_core::Graph;

#[test]
fn lift_out_bridges_the_main_chain_and_drops_side_outputs() {
    let registry = terrain_nodes::registry();
    let mut graph = Graph::new();
    let source = graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
    let mask = graph.add_node(&registry, "noise.fbm", [0.0, 200.0]).unwrap();
    let erosion = graph.add_node(&registry, "simulate.fluvial", [200.0, 0.0]).unwrap();
    let a = graph.add_node(&registry, "adjust.levels", [400.0, 0.0]).unwrap();
    let b = graph.add_node(&registry, "adjust.blur", [400.0, 200.0]).unwrap();
    let flow_user = graph.add_node(&registry, "adjust.invert", [400.0, 400.0]).unwrap();
    graph.connect(&registry, &source, "out", &erosion, "in").unwrap();
    graph.connect(&registry, &mask, "out", &erosion, "mask").unwrap();
    graph.connect(&registry, &erosion, "height", &a, "in").unwrap();
    graph.connect(&registry, &erosion, "height", &b, "in").unwrap();
    graph.connect(&registry, &erosion, "flow", &flow_user, "in").unwrap();

    assert!(graph.lift_out(&registry, &erosion).unwrap());

    assert!(graph.links().iter().all(|l| l.from.0 != erosion && l.to.0 != erosion));
    assert_eq!(graph.link_into(&a, "in").unwrap().from, (source.clone(), "out".into()));
    assert_eq!(graph.link_into(&b, "in").unwrap().from, (source.clone(), "out".into()));
    assert!(graph.link_into(&flow_user, "in").is_none());
    assert!(!graph.lift_out(&registry, &erosion).unwrap());
}

#[test]
fn lift_out_without_an_input_just_disconnects() {
    let registry = terrain_nodes::registry();
    let mut graph = Graph::new();
    let source = graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
    let target = graph.add_node(&registry, "adjust.levels", [200.0, 0.0]).unwrap();
    graph.connect(&registry, &source, "out", &target, "in").unwrap();
    assert!(graph.lift_out(&registry, &source).unwrap());
    assert!(graph.links().is_empty());
}

#[test]
fn gathered_wires_follow_a_swapped_junction_source() {
    let registry = terrain_nodes::registry();
    let mut graph = Graph::new();
    let first = graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
    let second = graph.add_node(&registry, "noise.ridged", [0.0, 200.0]).unwrap();
    let a = graph.add_node(&registry, "adjust.levels", [400.0, 0.0]).unwrap();
    let b = graph.add_node(&registry, "adjust.blur", [400.0, 200.0]).unwrap();
    graph.connect(&registry, &first, "out", &a, "in").unwrap();
    graph.connect(&registry, &first, "out", &b, "in").unwrap();

    let junction = graph.gather_into_junction(&registry, &first, "out", [200.0, 0.0]).unwrap();
    assert_eq!(graph.node(&junction).unwrap().type_id, "junction.height");
    assert_eq!(graph.link_into(&junction, "in").unwrap().from.0, first);
    for target in [&a, &b] {
        assert_eq!(graph.link_into(target, "in").unwrap().from.0, junction);
    }

    // Swapping the junction's source is one connect.
    graph.connect(&registry, &second, "out", &junction, "in").unwrap();
    assert!(graph.links().iter().all(|l| l.from.0 != first));

    // A junction on a single wire leaves the others alone.
    let c = graph.add_node(&registry, "adjust.invert", [400.0, 400.0]).unwrap();
    graph.connect(&registry, &second, "out", &c, "in").unwrap();
    let single = graph.insert_junction(&registry, &c, "in", [300.0, 400.0]).unwrap();
    assert_eq!(graph.link_into(&c, "in").unwrap().from.0, single);
    assert_eq!(graph.link_into(&single, "in").unwrap().from.0, second);
    assert_eq!(graph.link_into(&junction, "in").unwrap().from.0, second);
}

#[test]
fn junction_passes_its_input_through() {
    use terrain_core::{EvalOptions, GridSpec, Project, evaluate_node};
    let registry = terrain_nodes::registry();
    let mut project = Project::default();
    let source = project.graph.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
    let target = project.graph.add_node(&registry, "adjust.levels", [200.0, 0.0]).unwrap();
    project.graph.connect(&registry, &source, "out", &target, "in").unwrap();
    let junction = project.graph.gather_into_junction(&registry, &source, "out", [100.0, 0.0]).unwrap();
    let spec = GridSpec::new(16, 16, [0.0, 0.0], [1000.0, 1000.0]);
    let eval = |id: &str| {
        evaluate_node(&project.graph, &registry, &project.world, spec, id, &EvalOptions::default()).unwrap()
    };
    let direct = eval(&source)["out"].grid().data.clone();
    let through = eval(&junction)["out"].grid().data.clone();
    assert_eq!(direct, through);
}
