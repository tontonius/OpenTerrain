use std::sync::Mutex;

use terrain_core::{EvalCache, EvalOptions, GridSpec, Project, evaluate_node};

#[test]
fn on_node_reports_computed_nodes_in_order_and_skips_cache_hits() {
    let registry = terrain_nodes::registry();
    let mut project = Project::default();
    let g = &mut project.graph;
    let noise = g.add_node(&registry, "noise.fbm", [0.0, 0.0]).unwrap();
    let levels = g.add_node(&registry, "adjust.levels", [200.0, 0.0]).unwrap();
    let blur = g.add_node(&registry, "adjust.blur", [400.0, 0.0]).unwrap();
    g.connect(&registry, &noise, "out", &levels, "in").unwrap();
    g.connect(&registry, &levels, "out", &blur, "in").unwrap();

    let spec = GridSpec::new(32, 32, [0.0, 0.0], [1000.0, 1000.0]);
    let cache = EvalCache::new(64 << 20);
    let run = || {
        let seen = Mutex::new(Vec::<(String, f32)>::new());
        let on_node = |id: &str, f: f32| seen.lock().unwrap().push((id.to_string(), f));
        let opts = EvalOptions { cache: Some(&cache), on_node: Some(&on_node), ..Default::default() };
        evaluate_node(&project.graph, &registry, &project.world, spec, &blur, &opts).unwrap();
        seen.into_inner().unwrap()
    };

    let first = run();
    let started: Vec<_> = first.iter().filter(|(_, f)| *f == 0.0).map(|(id, _)| id.clone()).collect();
    assert_eq!(started, [noise.clone(), levels.clone(), blur.clone()]);
    assert!(first.iter().all(|(_, f)| (0.0..=1.0).contains(f)));
    assert!(run().is_empty(), "cached nodes are not reported");
}
