//! The Polygons node: each polygon is flat ground at its own height, with a
//! slope over the falloff, and overlaps follow the Overlap setting.

mod support;

use support::registry;
use terrain_core::{EvalOptions, GridSpec, ParamValue, Project, evaluate_node};

/// Heights (Out) and Mask of a Polygons node with `polygons` on an 8 km world
/// at 257² (32 m cells).
fn run(polygons: serde_json::Value, overlap: &str) -> (Vec<f32>, Vec<f32>, GridSpec) {
    let reg = registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "primitive.polygons", [0.0, 0.0]).unwrap();
    for (key, value) in [
        ("polygons", ParamValue::Other(polygons)),
        ("falloff_m", ParamValue::Float(256.0)),
        ("base_m", ParamValue::Float(-100.0)),
        ("overlap", ParamValue::Text(overlap.into())),
    ] {
        p.graph.set_param(&reg, &id, key, value).unwrap();
    }
    let spec = GridSpec::full_world(&p.world, 257).unwrap();
    let out = evaluate_node(&p.graph, &reg, &p.world, spec, &id, &EvalOptions::default()).unwrap();
    (
        out["out"].grid().data.clone(),
        out["mask"].grid().data.clone(),
        spec,
    )
}

/// Value at world position `(x, y)` metres (on a sample).
fn at(data: &[f32], spec: GridSpec, x: f64, y: f64) -> f32 {
    let cell = spec.cell_size_m();
    let (i, j) = ((x / cell[0]).round() as usize, (y / cell[1]).round() as usize);
    data[j * spec.width as usize + i]
}

fn continents() -> serde_json::Value {
    // Points are metres from the centre (4096, 4096) of the 8 km world.
    serde_json::json!([
        {"name": "West", "height_m": 300, "points": [[-3500, -1000], [-1000, -1000], [-1000, 1000], [-3500, 1000]]},
        {"name": "East", "height_m": 800, "points": [[1000, -2000], [3500, -2000], [3500, 2000], [1000, 2000]]},
        {"name": "Lake", "height_m": 150, "points": [[1500, -500], [2500, -500], [2500, 500], [1500, 500]]}
    ])
}

#[test]
fn each_polygon_is_flat_at_its_height() {
    let (h, mask, spec) = run(continents(), "top");
    assert_eq!(at(&h, spec, 4096.0 - 2000.0, 4096.0), 300.0);
    assert_eq!(at(&h, spec, 4096.0 + 1200.0, 4096.0 + 1500.0), 800.0);
    // The lake, later in the list, covers the eastern continent.
    assert_eq!(at(&h, spec, 4096.0 + 2000.0, 4096.0), 150.0);
    // Open sea between the continents, beyond the falloff.
    assert_eq!(at(&h, spec, 4096.0, 4096.0), -100.0);
    assert_eq!(at(&mask, spec, 4096.0, 4096.0), 0.0);
    assert_eq!(at(&mask, spec, 4096.0 - 2000.0, 4096.0), 1.0);
    // On the slope east of the western continent (sample x = 3232 m, 136 m
    // from its edge): a smoothstep from the land down to the sea floor.
    let slope = at(&h, spec, 3232.0, 4096.0);
    let expected = -100.0 + 400.0 * (1.0 - terrain_core::ops::smoothstep64(0.0, 256.0, 136.0));
    assert!((slope as f64 - expected).abs() < 1e-3, "{slope} vs {expected}");
    let lo = h.iter().copied().fold(f32::MAX, f32::min);
    let hi = h.iter().copied().fold(f32::MIN, f32::max);
    assert_eq!((lo, hi), (-100.0, 800.0));
}

#[test]
fn highest_wins_keeps_the_higher_ground() {
    let (h, _, spec) = run(continents(), "max");
    assert_eq!(at(&h, spec, 4096.0 + 2000.0, 4096.0), 800.0);
}

#[test]
fn no_polygons_is_flat_base() {
    let (h, mask, _) = run(serde_json::json!([]), "top");
    assert!(h.iter().all(|&v| v == -100.0));
    assert!(mask.iter().all(|&v| v == 0.0));
}
