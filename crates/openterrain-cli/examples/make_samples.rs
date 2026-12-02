//! Writes the M4 sample projects to `assets/samples/`.
//!
//! ```bash
//! cargo run --release -p openterrain-cli --example make_samples [name ...]
//! ```
//!
//! With names, only those samples are written.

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

/// A high plateau of layered rock beside a low outlet: rivers cut canyons
/// back into it from the escarpment (base-level fall, no uplift).
fn canyonlands(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 1200.0],
            seed: 4021,
        },
        ..Default::default()
    };
    let scarp = node(
        &mut p,
        reg,
        "primitive.gradient",
        &[("height_m", f(800.0)), ("angle_deg", f(90.0)), ("length_m", f(2500.0))],
        0.0,
    );
    let relief = node(
        &mut p,
        reg,
        "noise.fbm",
        &[("feature_size_m", f(1500.0)), ("height_m", f(60.0)), ("base_m", f(100.0))],
        0.0,
    );
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &scarp, &base, "a");
    link(&mut p, reg, &relief, &base, "b");
    let warp = node(&mut p, reg, "noise.fbm", &[("feature_size_m", f(1800.0)), ("height_m", f(30.0))], 200.0);
    let fluvial = node(
        &mut p,
        reg,
        "simulate.fluvial",
        &[
            ("duration_kyr", f(1500.0)),
            ("time_steps", ParamValue::Int(1500)),
            ("erosion", f(8.0)),
            ("strata", f(0.9)),
            ("layer_thickness_m", f(40.0)),
            ("hard_fraction", f(0.45)),
            ("talus_hard_deg", f(80.0)),
        ],
        400.0,
    );
    link(&mut p, reg, &base, &fluvial, "in");
    link(&mut p, reg, &warp, &fluvial, "warp");
    let old = node(&mut p, reg, "simulate.hydraulic", &[("duration_kyr", f(1500.0))], 400.0);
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
        &[("height_m", f(1500.0)), ("radius_m", f(4200.0)), ("ridges", f(0.6)), ("style", ParamValue::Text("classic".into()))],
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

/// A single volcano-like cone with a little noise to seed gullies: the
/// simplest test that erosion carves branching valleys.
fn cone(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 2000.0],
            seed: 9,
        },
        ..Default::default()
    };
    let mountain = node(
        &mut p,
        reg,
        "terrain.mountain",
        &[("height_m", f(1800.0)), ("radius_m", f(3600.0)), ("ridges", f(0.1)), ("style", ParamValue::Text("classic".into()))],
        0.0,
    );
    let noise = node(&mut p, reg, "noise.fbm", &[("feature_size_m", f(500.0)), ("height_m", f(25.0))], 0.0);
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &mountain, &base, "a");
    link(&mut p, reg, &noise, &base, "b");
    let fluvial = node(&mut p, reg, "simulate.fluvial", &[("strata", f(0.0))], 400.0);
    link(&mut p, reg, &base, &fluvial, "in");
    let old = node(&mut p, reg, "simulate.hydraulic", &[], 400.0);
    link(&mut p, reg, &base, &old, "in");
    let transport = node(&mut p, reg, "simulate.transport", &[], 400.0);
    link(&mut p, reg, &base, &transport, "in");
    let multiscale = node(&mut p, reg, "simulate.multiscale", &[], 400.0);
    link(&mut p, reg, &base, &multiscale, "in");
    export(&mut p, &fluvial, &["height", "flow", "deposition", "strata", "rock"]);
    p.ui = serde_json::json!({ "viewed_node": fluvial });
    p
}

/// Steep ridged mountains, mostly above the angle of repose: the test for
/// landslides and debris flows in transport erosion.
fn steep_range(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 3200.0],
            seed: 311,
        },
        ..Default::default()
    };
    let mountain = node(
        &mut p,
        reg,
        "terrain.mountain",
        &[("height_m", f(2200.0)), ("radius_m", f(3400.0)), ("ridges", f(0.4)), ("style", ParamValue::Text("classic".into()))],
        0.0,
    );
    let ridged = node(
        &mut p,
        reg,
        "noise.ridged",
        &[("feature_size_m", f(1600.0)), ("height_m", f(900.0))],
        0.0,
    );
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &mountain, &base, "a");
    link(&mut p, reg, &ridged, &base, "b");
    let transport = node(
        &mut p,
        reg,
        "simulate.transport",
        &[
            ("duration_kyr", f(100.0)),
            ("time_steps", ParamValue::Int(400)),
            ("detail_m", f(16.0)),
            ("landslide", f(0.0025)),
            ("debris_erosion", f(0.01)),
        ],
        400.0,
    );
    link(&mut p, reg, &base, &transport, "in");
    let multiscale = node(&mut p, reg, "simulate.multiscale", &[], 400.0);
    link(&mut p, reg, &base, &multiscale, "in");
    export(&mut p, &multiscale, &["height", "flow", "wear", "deposition"]);
    p.ui = serde_json::json!({ "viewed_node": multiscale });
    p
}

/// A flat-topped mesa with steep, smooth flanks, a classic start shape for
/// erosion: the side-by-side test for erosion.
fn mesa(reg: &NodeRegistry) -> Project {
    let mut p = Project {
        world: World {
            size_m: [8192.0, 8192.0],
            height_range_m: [0.0, 1600.0],
            seed: 52,
        },
        ..Default::default()
    };
    let plateau = node(
        &mut p,
        reg,
        "terrain.plateau",
        &[
            ("radius_m", f(2000.0)),
            ("height_m", f(1200.0)),
            ("cliff_m", f(900.0)),
            ("talus_m", f(1100.0)),
            ("talus_height", f(0.25)),
            ("edge_m", f(500.0)),
            ("roughness", f(0.2)),
        ],
        0.0,
    );
    let noise = node(&mut p, reg, "noise.fbm", &[("feature_size_m", f(400.0)), ("height_m", f(15.0))], 0.0);
    let base = node(&mut p, reg, "combine.combine", &[], 200.0);
    link(&mut p, reg, &plateau, &base, "a");
    link(&mut p, reg, &noise, &base, "b");
    let fluvial = node(&mut p, reg, "simulate.fluvial", &[("strata", f(0.0))], 400.0);
    link(&mut p, reg, &base, &fluvial, "in");
    let multiscale = node(&mut p, reg, "simulate.multiscale", &[], 400.0);
    link(&mut p, reg, &base, &multiscale, "in");
    // Fluvial first cuts scalloped, branching notches back into the rim;
    // a short, gentle multiscale pass then adds sharp ravines down the
    // flanks.
    let chained = node(
        &mut p,
        reg,
        "simulate.multiscale",
        &[("duration", f(0.3)), ("downcutting", f(0.4)), ("shape", f(1.0))],
        600.0,
    );
    p.graph.connect(reg, &fluvial, "height", &chained, "in").expect("link");
    // A curve to reshape the eroded heights, and colour: a texture mask
    // from the erosion's flow, wear and deposition, through a SatMap.
    let curve = node(&mut p, reg, "adjust.curve", &[], 800.0);
    p.graph.connect(reg, &multiscale, "height", &curve, "in").expect("link");
    // Real ground colours from Canyonlands, ordered by brightness to suit
    // the texture mask; the terrain input lets "elevation and slope" work.
    let colour = node(
        &mut p,
        reg,
        "colour.satmap",
        &[("map", ParamValue::Text("canyonlands".into())), ("mode", ParamValue::Text("brightness".into()))],
        1000.0,
    );
    p.graph.connect(reg, &multiscale, "height", &colour, "terrain").expect("link");
    let texture = node(&mut p, reg, "colour.texture", &[], 800.0);
    p.graph.connect(reg, &multiscale, "height", &texture, "in").expect("link");
    for key in ["flow", "wear", "deposition"] {
        p.graph.connect(reg, &multiscale, key, &texture, key).expect("link");
    }
    p.graph.connect(reg, &texture, "out", &colour, "in").expect("link");
    export(&mut p, &multiscale, &["height", "flow", "wear", "deposition"]);
    // Open on the coloured result.
    p.ui = serde_json::json!({ "viewed_node": colour });
    p
}

fn main() {
    let reg = terrain_nodes::registry();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/samples");
    for (name, project) in [
        ("canyonlands", canyonlands(&reg)),
        ("alpine_valleys", alpine_valleys(&reg)),
        ("cone", cone(&reg)),
        ("steep_range", steep_range(&reg)),
        ("mesa", mesa(&reg)),
    ] {
        let only: Vec<String> = std::env::args().skip(1).collect();
        if !only.is_empty() && !only.iter().any(|n| n == name) {
            continue;
        }
        let path = dir.join(format!("{name}.jlterrain"));
        project.save(&path).expect("save");
        let nodes: Vec<_> = project.graph.nodes().map(|n| format!("{} {}", n.id, n.type_id)).collect();
        println!("wrote {}: {}", path.display(), nodes.join(", "));
    }
}
