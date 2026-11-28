//! Writes the M4 sample projects to `assets/samples/`.
//!
//! ```bash
//! cargo run --release -p openterrain-cli --example make_samples
//! ```

use std::path::Path;

use terrain_core::project::ExportSpec;
use terrain_core::{NodeRegistry, ParamValue, Project, World};

type Params<'a> = &'a [(&'a str, ParamValue)];

fn node(p: &mut Project, reg: &NodeRegistry, type_id: &str, params: Params, x: f32) -> String {
    let id = p.graph.add_node(reg, type_id, [x, 0.0]).expect("node type");
    for (k, v) in params {
        p.graph.set_param(reg, &id, k, v.clone()).unwrap_or_else(|e| panic!("{type_id}.{k}: {e}"));
    }
    id
}

fn link(p: &mut Project, reg: &NodeRegistry, from: &str, to: &str, port: &str) {
    p.graph.connect(reg, from, "out", to, port).expect("link");
}

fn f(v: f64) -> ParamValue {
    ParamValue::Float(v)
}

fn export(p: &mut Project, node: &str, ports: &[&str]) {
    for port in ports {
        p.exports.push(ExportSpec {
            node: node.into(),
            port: (*port).into(),
            format: if *port == "height" { "png16" } else { "png8" }.into(),
        });
    }
}

/// A plateau of layered rock, uplifted while rivers cut canyons into it from
/// the low south edge.
fn canyonlands(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 1600.0],
            seed: 4021,
        },
        ..Default::default()
    };
    let tilt = node(&mut p, reg, "primitive.gradient", &[("height_m", f(350.0)), ("angle_deg", f(90.0))], 0.0);
    let relief = node(
        &mut p,
        reg,
        "noise.fbm",
        &[("feature_size_m", f(1800.0)), ("height_m", f(90.0)), ("base_m", f(250.0))],
        0.0,
    );
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &tilt, &base, "a");
    link(&mut p, reg, &relief, &base, "b");
    let warp = node(&mut p, reg, "noise.fbm", &[("feature_size_m", f(1800.0)), ("height_m", f(50.0))], 200.0);
    let fluvial = node(
        &mut p,
        reg,
        "simulate.fluvial",
        &[
            ("duration_kyr", f(1000.0)),
            ("time_steps", ParamValue::Int(1000)),
            ("uplift_mm_yr", f(0.8)),
            ("erosion", f(6.0)),
            ("strata", f(0.9)),
            ("layer_thickness_m", f(40.0)),
            ("hard_fraction", f(0.45)),
            ("talus_hard_deg", f(80.0)),
            ("tilt_deg", f(0.6)),
        ],
        400.0,
    );
    link(&mut p, reg, &base, &fluvial, "in");
    link(&mut p, reg, &warp, &fluvial, "warp");
    let old = node(&mut p, reg, "simulate.hydraulic", &[("duration_kyr", f(1000.0))], 400.0);
    link(&mut p, reg, &base, &old, "in");
    export(&mut p, &fluvial, &["height", "flow", "deposition", "strata", "rock"]);
    p.ui = serde_json::json!({ "viewed_node": fluvial });
    p
}

/// Mountains with valleys: little layering, steady uplift.
fn alpine_valleys(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 2600.0],
            seed: 77,
        },
        ..Default::default()
    };
    let mountain = node(
        &mut p,
        reg,
        "terrain.mountain",
        &[("height_m", f(1500.0)), ("radius_m", f(4200.0))],
        0.0,
    );
    let ridged = node(
        &mut p,
        reg,
        "noise.ridged",
        &[("feature_size_m", f(2200.0)), ("height_m", f(700.0))],
        0.0,
    );
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &mountain, &base, "a");
    link(&mut p, reg, &ridged, &base, "b");
    let fluvial = node(
        &mut p,
        reg,
        "simulate.fluvial",
        &[
            ("duration_kyr", f(500.0)),
            ("erosion", f(2.0)),
            ("strata", f(0.25)),
            ("layer_thickness_m", f(120.0)),
        ],
        400.0,
    );
    link(&mut p, reg, &base, &fluvial, "in");
    let old = node(&mut p, reg, "simulate.hydraulic", &[("duration_kyr", f(500.0))], 400.0);
    link(&mut p, reg, &base, &old, "in");
    export(&mut p, &fluvial, &["height", "flow", "deposition", "strata", "rock"]);
    p.ui = serde_json::json!({ "viewed_node": fluvial });
    p
}

fn main() {
    let reg = terrain_nodes::registry();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/samples");
    for (name, project) in [("canyonlands", canyonlands(&reg)), ("alpine_valleys", alpine_valleys(&reg))] {
        let path = dir.join(format!("{name}.jlterrain"));
        project.save(&path).expect("save");
        let nodes: Vec<_> = project.graph.nodes().map(|n| format!("{} {}", n.id, n.type_id)).collect();
        println!("wrote {}: {}", path.display(), nodes.join(", "));
    }
}
