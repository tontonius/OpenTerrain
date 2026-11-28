//! Released vegetation projects and CPU outputs. See tests/fixtures/vegetation/README.md.

mod support;

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde_json::{Value as Json, json};
use terrain_core::export::build_marked;
use terrain_core::tiled::evaluate_tiled;
use terrain_core::{EvalOptions, GridSpec, ParamValue, Project, Value, evaluate_node};

const RELEASES: [&str; 2] = ["v2026.1.0", "v2026.2.0"];
const RESOLUTIONS: [u32; 2] = [65, 129];
const TYPES: [&str; 5] = [
    "vegetation.trees",
    "vegetation.shrubs",
    "vegetation.grass",
    "vegetation.debris",
    "output.pack_masks",
];

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/vegetation")
}

fn set(p: &mut Project, reg: &terrain_core::NodeRegistry, id: &str, key: &str, value: ParamValue) {
    p.graph.set_param(reg, id, key, value).unwrap();
}

/// Run only on a clean checkout of the release tag named by the environment
/// variable. Both file formats are produced by that release's serializer.
fn released_project() -> Project {
    let reg = support::registry();
    let mut p = Project::default();
    p.world.size_m = [512.0, 512.0];
    p.world.height_range_m = [0.0, 500.0];
    p.world.seed = 202601;
    let terrain = p.graph.add_node(&reg, "noise.fbm", [0.0, 0.0]).unwrap();
    set(&mut p, &reg, &terrain, "feature_size_m", ParamValue::Float(160.0));
    set(&mut p, &reg, &terrain, "height_m", ParamValue::Float(350.0));
    let wet = p.graph.add_node(&reg, "data.wetness", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &wet, "in").unwrap();
    let mut ids = Vec::new();
    for type_id in TYPES {
        ids.push(p.graph.add_node(&reg, type_id, [0.0, 0.0]).unwrap());
    }
    let [trees, shrubs, grass, debris, pack] = ids.try_into().unwrap();
    for id in [&trees, &shrubs, &grass, &debris] {
        p.graph.connect(&reg, &terrain, "out", id, "in").unwrap();
    }
    for id in [&trees, &shrubs, &grass] {
        p.graph.connect(&reg, &wet, "wetness", id, "water").unwrap();
        p.graph.connect(&reg, &wet, "wetness", id, "snow").unwrap();
        p.graph.connect(&reg, &wet, "wetness", id, "area").unwrap();
    }
    p.graph
        .connect(&reg, &trees, "occupied", &shrubs, "occupied")
        .unwrap();
    p.graph
        .connect(&reg, &shrubs, "occupied", &grass, "occupied")
        .unwrap();
    p.graph
        .connect(&reg, &trees, "dead_zones", &debris, "dead_zones")
        .unwrap();
    p.graph.connect(&reg, &wet, "wetness", &debris, "area").unwrap();
    p.graph.set_exposed(&reg, &trees, "coverage", true).unwrap();
    p.graph
        .connect(&reg, &wet, "wetness", &trees, "p:coverage")
        .unwrap();
    for (id, name) in [
        (&trees, "release_pine"),
        (&shrubs, "release_shrub"),
        (&grass, "release_grass"),
        (&debris, "release_rock"),
    ] {
        set(&mut p, &reg, id, "species", ParamValue::Text(name.into()));
    }
    for (port, id) in [("r", &trees), ("g", &shrubs), ("b", &grass), ("a", &debris)] {
        p.graph.connect(&reg, id, "density", &pack, port).unwrap();
    }
    p.set_export(&trees, "points", "csv", true).unwrap();
    p.set_export(&trees, "points", "json", true).unwrap();
    p.set_export(&pack, "out", "png8", true).unwrap();
    p
}

fn digest(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn value_fingerprint(v: &Value) -> Json {
    if let Some(points) = v.points() {
        let mut rows: Vec<_> = points
            .iter()
            .map(|p| [p.x_m, p.y_m, p.z_m, p.rotation_deg, p.scale].map(f32::to_bits))
            .collect();
        rows.sort_unstable();
        let bytes = rows
            .iter()
            .flat_map(|row| row.iter().flat_map(|v| v.to_le_bytes()));
        json!({"count": rows.len(), "bits_fnv64": digest(bytes), "species": points.species})
    } else {
        let bytes = v.samples().iter().flat_map(|x| x.to_bits().to_le_bytes());
        json!({"count": v.samples().len(), "bits_fnv64": digest(bytes)})
    }
}

fn snapshot(p: &Project, threads: usize) -> Json {
    let reg = support::registry();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        let mut all = BTreeMap::new();
        for res in RESOLUTIONS {
            let spec = GridSpec::full_world(&p.world, res).unwrap();
            let mut by_node = BTreeMap::new();
            for n in p.graph.nodes().filter(|n| TYPES.contains(&n.type_id.as_str())) {
                let out =
                    evaluate_node(&p.graph, &reg, &p.world, spec, &n.id, &EvalOptions::default()).unwrap();
                by_node.insert(
                    n.type_id.clone(),
                    out.iter()
                        .filter(|(key, _)| !key.starts_with("suitability_") && *key != "limiting_factor")
                        .map(|(key, v)| (key.clone(), value_fingerprint(v)))
                        .collect::<BTreeMap<_, _>>(),
                );
            }
            all.insert(res.to_string(), by_node);
        }
        json!(all)
    })
}

fn export_snapshot(p: &Project) -> Json {
    let dir = support::temp_dir("vegetation-release-export");
    let written = build_marked(p, &support::registry(), 65, &dir, &EvalOptions::default()).unwrap();
    let mut files = BTreeMap::new();
    for path in written {
        let name = path.file_name().unwrap().to_str().unwrap();
        if name == "build.json" || path.extension().is_none_or(|e| e == "png") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        if path.extension().is_some_and(|e| e == "csv") {
            assert!(bytes.starts_with(b"x,y,z,rotation_deg,scale,species\n"));
        }
        files.insert(
            name.to_string(),
            json!({"bytes": bytes.len(), "fnv64": digest(bytes)}),
        );
    }
    assert_eq!(files.len(), 2, "CSV and JSON point exports");
    json!(files)
}

fn tiled_snapshot(p: &Project) -> Json {
    let reg = support::registry();
    let spec = GridSpec::full_world(&p.world, 129).unwrap();
    let pack = p
        .graph
        .nodes()
        .find(|n| n.type_id == "output.pack_masks")
        .unwrap();
    let trees = p.graph.nodes().find(|n| n.type_id == "vegetation.trees").unwrap();
    let targets = vec![
        (pack.id.clone(), "out".into()),
        (trees.id.clone(), "points".into()),
    ];
    let mut parts = BTreeMap::new();
    evaluate_tiled(
        &p.graph,
        &reg,
        &p.world,
        spec,
        &targets,
        40,
        &EvalOptions::default(),
        &mut |tile, node, port, value| {
            let offset = tile.core.offset();
            let key = format!("{node}.{port}.{}.{}", offset[0], offset[1]);
            parts.insert(key, value_fingerprint(&value));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(parts.len(), 32, "16 tiles for each marked output");
    json!(parts)
}

fn schema_snapshot() -> Json {
    let reg = support::registry();
    let mut schemas = BTreeMap::new();
    for type_id in TYPES {
        let schema = reg.schema(type_id).unwrap();
        let defaults: BTreeMap<_, _> = schema
            .params
            .iter()
            .map(|param| (param.key.clone(), &param.default))
            .collect();
        schemas.insert(
            type_id,
            json!({"type_version": schema.type_version, "defaults": defaults}),
        );
    }
    json!(schemas)
}

#[test]
fn released_projects_keep_exact_cpu_outputs() {
    let reg = support::registry();
    let dir = fixture_dir();
    if let Ok(release) = std::env::var("LT_RECORD_VEGETATION_RELEASE") {
        assert!(RELEASES.contains(&release.as_str()));
        let p = released_project();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{release}.jlterrain")), p.to_json().unwrap()).unwrap();
        std::fs::write(dir.join(format!("{release}.lterrain")), p.to_binary().unwrap()).unwrap();
        let record = json!({"release": release, "schema": schema_snapshot(), "snapshot": snapshot(&p, 1), "exports": export_snapshot(&p), "tiled": tiled_snapshot(&p)});
        std::fs::write(
            dir.join(format!("{release}.json")),
            serde_json::to_string_pretty(&record).unwrap() + "\n",
        )
        .unwrap();
        return;
    }
    for release in RELEASES {
        let expected: Json =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{release}.json"))).unwrap()).unwrap();
        assert_eq!(expected["release"], release);
        let current_schema = schema_snapshot();
        for (type_id, old) in expected["schema"].as_object().unwrap() {
            let now = &current_schema[type_id];
            assert!(now["type_version"].as_u64().unwrap() >= old["type_version"].as_u64().unwrap());
            for (key, value) in old["defaults"].as_object().unwrap() {
                assert_eq!(
                    &now["defaults"][key], value,
                    "{release} {type_id}.{key} legacy default"
                );
            }
        }
        let mut canonical = None;
        for extension in ["jlterrain", "lterrain"] {
            let bytes = std::fs::read(dir.join(format!("{release}.{extension}"))).unwrap();
            let (p, warnings) = Project::from_bytes(&bytes, &reg).unwrap();
            assert!(warnings.is_empty(), "{release}.{extension}: {warnings:?}");
            let once = p.to_json().unwrap();
            let (again, warnings) = Project::from_json(&once, &reg).unwrap();
            assert!(warnings.is_empty());
            assert_eq!(again.to_json().unwrap(), once, "migration was not idempotent");
            if let Some(previous) = &canonical {
                assert_eq!(&once, previous);
            } else {
                canonical = Some(once);
            }
            for threads in [1, 4] {
                assert_eq!(
                    snapshot(&again, threads),
                    expected["snapshot"],
                    "{release}.{extension}, {threads} threads"
                );
            }
            assert_eq!(
                export_snapshot(&again),
                expected["exports"],
                "{release}.{extension} exports"
            );
            assert_eq!(
                tiled_snapshot(&again),
                expected["tiled"],
                "{release}.{extension} tiled outputs"
            );
        }
    }
}

#[test]
fn released_vegetation_cache_reuses_and_invalidates() {
    let reg = support::registry();
    let bytes = std::fs::read(fixture_dir().join("v2026.1.0.lterrain")).unwrap();
    let (mut p, _) = Project::from_binary(&bytes, &reg).unwrap();
    let trees = p
        .graph
        .nodes()
        .find(|n| n.type_id == "vegetation.trees")
        .unwrap()
        .id
        .clone();
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let cache = terrain_core::EvalCache::new(128 * 1024 * 1024);
    let run = |p: &Project| {
        evaluate_node(
            &p.graph,
            &reg,
            &p.world,
            spec,
            &trees,
            &EvalOptions {
                cache: Some(&cache),
                ..EvalOptions::default()
            },
        )
        .unwrap()
    };
    let original = run(&p);
    let first = cache.stats();
    assert!(first.misses > 0);
    let repeated = run(&p);
    for (key, value) in &original {
        assert_eq!(value_fingerprint(value), value_fingerprint(&repeated[key]));
    }
    let reused = cache.stats();
    assert_eq!(reused.misses, first.misses);
    assert!(reused.hits > first.hits);
    set(&mut p, &reg, &trees, "coverage", ParamValue::Float(0.3));
    let changed = run(&p);
    assert!(cache.stats().misses > reused.misses);
    assert_ne!(
        value_fingerprint(&changed["density"]),
        value_fingerprint(&original["density"])
    );
}
