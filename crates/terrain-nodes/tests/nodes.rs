//! Checks every registered node type: finite output, masks in 0..1,
//! determinism across thread counts, resolution independence and golden
//! hashes (so an accidental change to any node's output fails CI).

mod support;

use std::collections::BTreeMap;

use support::{bits, eval, eval_value, project_for, registry, temp_dir};
use terrain_core::PortType;
use terrain_core::seed::fnv1a64;

#[test]
fn every_node_output_is_finite_and_masks_are_normalised() {
    let reg = registry();
    let dir = temp_dir("finite");
    for schema in reg.schemas().filter(|s| !s.type_id.starts_with("test.")) {
        let (p, id) = project_for(&reg, &schema.type_id, &dir);
        let (g, ty) = eval(&p, &reg, &id, 65);
        assert!(
            g.data.iter().all(|v| v.is_finite()),
            "{} produced NaN/inf",
            schema.type_id
        );
        if ty == PortType::Mask {
            assert!(
                g.data.iter().all(|v| (0.0..=1.0).contains(v)),
                "{} mask outside 0..1",
                schema.type_id
            );
        }
    }
}

#[test]
fn every_node_is_deterministic_across_thread_counts() {
    let reg = registry();
    let dir = temp_dir("threads");
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let many = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for schema in reg.schemas().filter(|s| !s.type_id.starts_with("test.")) {
        let (p, id) = project_for(&reg, &schema.type_id, &dir);
        let a = one.install(|| eval(&p, &reg, &id, 97).0);
        let b = many.install(|| eval(&p, &reg, &id, 97).0);
        assert_eq!(
            bits(&a),
            bits(&b),
            "{} differs between 1 and 8 threads",
            schema.type_id
        );
    }
}

/// Allowed mismatch between 513² and 2049², as a fraction of the output's
/// value range: (mean, 99th percentile). Pure functions of position match
/// exactly; neighbourhood operations differ by their discretisation.
fn tolerance(type_id: &str) -> (f64, f64) {
    match type_id {
        // Derivatives and thresholds of derivatives.
        "data.slope" | "data.aspect" | "output.normal_map" => (0.01, 0.08),
        "data.curvature" | "adjust.sharpen" | "data.occlusion" => (0.01, 0.08),
        // Slope and position index, then a world-wide autolevel.
        "colour.texture" => (0.01, 0.08),
        // Downhill pigment follows different cell-scale paths as the routing
        // grid changes (mean 0.00322, p99 0.02321 at 513² vs 2049²).
        "colour.downhill" => (0.004, 0.03),
        // Rocks gather below a slope threshold, spread by a blur.
        "vegetation.debris" => (0.01, 0.08),
        // Anti-aliased: each sample is the mean of the lines across its own
        // cell, so 30 m lines are averaged over 16 m cells at 513² but
        // resolved at 2049². A low-res sample is exactly the mean of the
        // high-res profile over its cell (unit test
        // `a_wide_footprint_is_the_mean_of_its_parts`), but point samples
        // differ near line edges (mean 0.039, p99 0.18).
        "noise.lines" => (0.05, 0.22),
        // The highest point within a 60 m disk: the low-res kernel (3 cells)
        // takes the max over fewer, coarser samples and its radius rounds
        // down to whole cells, so it reads slightly low on slopes (mean
        // 0.00225, p99 0.009 at 513² vs 2049²).
        "adjust.aperture" => (0.003, 0.012),
        // Distances are exact to about one low-res cell (16 m of a 500 m fade).
        "data.distance" => (0.01, 0.05),
        // The first output compared is Debris: thin deposits spread to all
        // eight neighbours in a run shorter than one low-res cell of travel
        // (p99 0.012 at 513² vs 2049²; heights agree to 0.00002 of range).
        "simulate.thermal" => (0.002, 0.02),
        // Sediments on the steep test fBm (93% of it above 30°): nearly all
        // the loose material avalanches, and where it collects follows
        // cell-scale drainage paths that differ between resolutions. 2049²
        // settles on a 1025² grid first, then refines. Height (the first
        // output) mean 0.0025, p99 0.012 at 513² vs 2049².
        "simulate.sediments" => (0.003, 0.015),
        // Stochastic transport: a coarse preview simulates on a coarser grid,
        // which is a different Monte Carlo realization of the same process.
        // The landforms agree; individual deposits (the first output compared)
        // land in different cells.
        "simulate.transport" => (0.01, 0.25),
        // A coarse preview simulates on its own, coarser pyramid, and stream
        // power grows with cell size (flow is measured in metres), so thin
        // deposits (the first output compared) shift and differ a little.
        // p99 0.052 at Duration 1 / Downcutting 0.8; 0.098 at the lighter
        // defaults (0.3 / 0.25), where the fine levels a preview leaves out
        // are a larger share of the change. Making erosion independent of
        // cell size (ROADMAP M4) should bring this down.
        "simulate.multiscale" => (0.005, 0.11),
        // Stream Erosion's preview runs the Detail size pyramid's coarse
        // levels only; the fine levels it leaves out cut the gullies, and
        // random receivers pick other cells on a coarser grid (mean 0.0039,
        // p99 0.096 at 513² vs 2049²).
        "simulate.stream" => (0.005, 0.11),
        // Massif and Peak run Multiscale lightly on top of the shape, so a
        // preview's valleys shift by a cell here and there (p99 0.016).
        "terrain.mountain" => (0.002, 0.025),
        _ => (0.002, 0.01),
    }
}

#[test]
fn every_node_is_resolution_independent() {
    // 513 and 2049 samples: every 4th high-res sample sits exactly on a low-res one.
    let reg = registry();
    let dir = temp_dir("resolution");
    let mut report = Vec::new();
    for schema in reg.schemas().filter(|s| !s.type_id.starts_with("test.")) {
        let (p, id) = project_for(&reg, &schema.type_id, &dir);
        let lo = eval_value(&p, &reg, &id, 513).channels();
        let hi = eval_value(&p, &reg, &id, 2049).channels();
        // Every channel (one, or R, G, B, A), each relative to its own range.
        let mut diffs: Vec<f64> = lo
            .iter()
            .zip(&hi)
            .flat_map(|(lo, hi)| {
                let (min, max) = hi.min_max();
                let range = ((max - min) as f64).max(1e-3);
                (0..513u32)
                    .flat_map(|j| (0..513u32).map(move |i| (i, j)))
                    .map(move |(i, j)| (lo.get(i, j) - hi.get(i * 4, j * 4)).abs() as f64 / range)
            })
            .collect();
        diffs.sort_by(f64::total_cmp);
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let p99 = diffs[diffs.len() * 99 / 100];
        let (tol_mean, tol_p99) = tolerance(&schema.type_id);
        report.push(format!("{:<22} mean {mean:.5}  p99 {p99:.5}", schema.type_id));
        assert!(
            mean <= tol_mean && p99 <= tol_p99,
            "{} is not resolution independent: mean {mean:.5} (max {tol_mean}), p99 {p99:.5} (max {tol_p99})",
            schema.type_id
        );
    }
    println!("{}", report.join("\n"));
}

/// Golden hashes of every node's default outputs at 65², each stored with the
/// node's `type_version` (`v1:0123…`). A node's output may only change along
/// with a higher `type_version` (and a `NodeKind::migrate` that keeps old
/// projects' results where it can), since it changes users' terrains. Then
/// regenerate with `LT_BLESS=1 cargo test -p terrain-nodes --test nodes golden`
/// and explain the change in the pull request.
#[test]
fn golden_hashes() {
    let reg = registry();
    let dir = temp_dir("golden");
    let mut hashes = BTreeMap::new();
    for schema in reg.schemas().filter(|s| !s.type_id.starts_with("test.")) {
        let (p, id) = project_for(&reg, &schema.type_id, &dir);
        // Every output, in declared order (single-output nodes: just that one).
        let spec = terrain_core::GridSpec::full_world(&p.world, 65).unwrap();
        let out =
            terrain_core::evaluate_node(&p.graph, &reg, &p.world, spec, &id, &Default::default()).unwrap();
        let bytes: Vec<u8> = schema
            .outputs
            .iter()
            .flat_map(|o| out[&o.key].samples().iter().flat_map(|v| v.to_le_bytes()))
            .collect();
        hashes.insert(
            schema.type_id.clone(),
            format!("v{}:{:016x}", schema.type_version, fnv1a64(&bytes)),
        );
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/golden/node_hashes.json");
    let stored: BTreeMap<String, String> =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("tests/golden/node_hashes.json missing"))
            .unwrap();
    let version = |h: &str| h.split_once(':').map(|(v, _)| v.to_string());
    let mut unversioned = Vec::new();
    let mut changed = Vec::new();
    for (k, v) in &hashes {
        match stored.get(k) {
            Some(s) if s == v => {}
            Some(s) if version(s) == version(v) => unversioned.push(format!("{k} (now {v}, was {s})")),
            Some(_) => changed.push(format!("{k} changed (now {v})")),
            None => changed.push(format!("{k} has no stored hash (now {v})")),
        }
    }
    assert!(
        unversioned.is_empty(),
        "node outputs changed without a new type_version:\n  {}\nBump the node's type_version so \
         projects can tell old results from new, then re-bless.",
        unversioned.join("\n  ")
    );
    if std::env::var_os("LT_BLESS").is_some() {
        std::fs::write(&path, serde_json::to_string_pretty(&hashes).unwrap() + "\n").unwrap();
        return;
    }
    assert!(
        changed.is_empty(),
        "node outputs changed:\n  {}\nIf deliberate, re-run with LT_BLESS=1.",
        changed.join("\n  ")
    );
}
