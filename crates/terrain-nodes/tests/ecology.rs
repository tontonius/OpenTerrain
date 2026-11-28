use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use terrain_core::points::{PlantAttributes, Point, PointSet};
use terrain_core::{
    EvalContext, EvalOptions, GridSpec, NodeKind, NodeRegistry, NodeSchema, Outputs, ParamValue, PortDef,
    PortType, Project, Reach, Value, evaluate_node,
};
struct Plants(NodeSchema);
impl NodeKind for Plants {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn reach(&self, _: &EvalContext) -> Reach {
        Reach::Local(0.)
    }
    fn evaluate(&self, ctx: &EvalContext) -> terrain_core::error::Result<Outputs> {
        let mut points = PointSet::new(ctx.spec, "canopy");
        points.species.push("understory".into());
        for (id, x, height, species) in [(1, 128., 10., 0), (2, 129., 1., 1), (3, 100., 2., 1)] {
            points.push_with_attributes(
                Point {
                    x_m: x,
                    y_m: 128.,
                    z_m: 0.,
                    rotation_deg: 0.,
                    scale: 1.,
                    species,
                },
                PlantAttributes {
                    stable_id: id,
                    age_yr: Some(10.),
                    height_m: Some(height),
                    canopy_radius_m: Some(if height > 5. { 5. } else { 0.5 }),
                    health: Some(1.),
                    ..Default::default()
                },
            )?;
        }
        Ok(Outputs::from([(
            "points".into(),
            Value::Points(Arc::new(points)),
        )]))
    }
}
fn setup() -> (NodeRegistry, Project, String) {
    let mut reg = terrain_nodes::registry();
    reg.register(Plants(NodeSchema {
        type_id: "test.plants".into(),
        type_version: 1,
        label: "Test plants".into(),
        category: "Test".into(),
        description: String::new(),
        inputs: vec![],
        outputs: vec![PortDef::new("points", "Plants", PortType::PointSet)],
        params: vec![],
        gpu: false,
    }));
    let mut p = Project::default();
    p.world.size_m = [256., 256.];
    let terrain = p.graph.add_node(&reg, "primitive.constant", [0., 0.]).unwrap();
    let source = p.graph.add_node(&reg, "test.plants", [0., 100.]).unwrap();
    let sim = p
        .graph
        .add_node(&reg, "vegetation.ecosystem", [500., 0.])
        .unwrap();
    p.graph.connect(&reg, &terrain, "out", &sim, "in").unwrap();
    p.graph.connect(&reg, &source, "points", &sim, "initial").unwrap();
    let species:Vec<_>=[("canopy",0.),("understory",0.9)].into_iter().map(|(name,shade)|serde_json::json!({"name":name,"maximum_height_m":20,"canopy_radius_m":5,"lifespan_yr":100,"growth_rate_m_per_yr":1,"maturity_yr":5,"shade_tolerance":shade,"drought_tolerance":0.5,"optimum_temperature_c":15,"temperature_tolerance_c":10,"estimated":true})).collect();
    p.graph
        .set_param(
            &reg,
            &sim,
            "species_config",
            ParamValue::Text(serde_json::to_string(&species).unwrap()),
        )
        .unwrap();
    p.graph
        .set_param(&reg, &sim, "analysis_detail_m", ParamValue::Float(8.))
        .unwrap();
    p.graph
        .set_param(&reg, &sim, "seeds_per_parent", ParamValue::Int(2))
        .unwrap();
    p.graph
        .set_param(&reg, &sim, "years", ParamValue::Int(3))
        .unwrap();
    (reg, p, sim)
}
#[test]
fn actual_plant_state_is_exact_across_previews_threads_and_tiles() {
    let (reg, p, sim) = setup();
    let run = |res| {
        evaluate_node(
            &p.graph,
            &reg,
            &p.world,
            GridSpec::full_world(&p.world, res).unwrap(),
            &sim,
            &EvalOptions::default(),
        )
        .unwrap()
    };
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let many = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let a = one.install(|| run(256));
    let b = many.install(|| run(512));
    let ap = a["points"].points().unwrap();
    let bp = b["points"].points().unwrap();
    assert_eq!(ap.data, bp.data);
    assert_eq!(ap.attributes, bp.attributes);
    assert_eq!(ap.species, bp.species);
    assert!(ap.len() > 3);
    // Emit a portable fingerprint for comparing real (nonempty) state across
    // toolchain/libc environments, in addition to the exact comparisons here.
    let mut bytes: Vec<u8> = ap.data.iter().flat_map(|v| v.to_le_bytes()).collect();
    for i in 0..ap.len() {
        bytes.extend(ap.species_index[i].to_le_bytes());
        let a = ap.attributes_at(i).unwrap();
        bytes.extend(a.stable_id.to_le_bytes());
        for value in [
            a.age_yr,
            a.height_m,
            a.canopy_radius_m,
            a.health,
            a.wind_stiffness,
            a.size_factor,
        ] {
            bytes.extend(value.map_or(u32::MAX, f32::to_bits).to_le_bytes());
        }
    }
    println!("ecosystem_v1_state:{:016x}", terrain_core::seed::fnv1a64(&bytes));
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let expected = run(65);
    let cache = terrain_core::EvalCache::default();
    for tile_size in [17, 31] {
        let mut collected = Vec::new();
        let mut canopy = vec![f32::NAN; spec.len()];
        terrain_core::tiled::evaluate_tiled(
            &p.graph,
            &reg,
            &p.world,
            spec,
            &[
                (sim.clone(), "points".into()),
                (sim.clone(), "canopy_height".into()),
            ],
            tile_size,
            &EvalOptions {
                cache: Some(&cache),
                ..Default::default()
            },
            &mut |tile, _, port, value| {
                if port == "points" {
                    let points = value.points().unwrap();
                    for i in 0..points.len() {
                        collected.push((
                            points.stable_id_at(i),
                            points.get(i),
                            points.attributes_at(i).copied(),
                        ));
                    }
                } else {
                    let off = tile.core.offset();
                    for row in 0..tile.core.height as usize {
                        let dst = (off[1] as usize + row) * spec.width as usize + off[0] as usize;
                        let src = row * tile.core.width as usize;
                        canopy[dst..dst + tile.core.width as usize]
                            .copy_from_slice(&value.samples()[src..src + tile.core.width as usize]);
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        collected.sort_unstable_by_key(|p| p.0);
        let points = expected["points"].points().unwrap();
        let reference: Vec<_> = (0..points.len())
            .map(|i| {
                (
                    points.stable_id_at(i),
                    points.get(i),
                    points.attributes_at(i).copied(),
                )
            })
            .collect();
        assert_eq!(collected.len(), reference.len());
        for (actual, wanted) in collected.iter().zip(&reference) {
            assert_eq!(actual, wanted, "tile size {tile_size}");
        }
        assert_eq!(canopy, expected["canopy_height"].samples());
    }
}
#[test]
fn zero_years_preserves_attributes_progress_cancels_and_resume_is_clean() {
    let (reg, mut p, sim) = setup();
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let source = p.graph.link_into(&sim, "initial").unwrap().from.0.clone();
    p.graph
        .set_param(&reg, &sim, "years", ParamValue::Int(0))
        .unwrap();
    let zero = evaluate_node(&p.graph, &reg, &p.world, spec, &sim, &Default::default()).unwrap();
    let initial = evaluate_node(&p.graph, &reg, &p.world, spec, &source, &Default::default()).unwrap();
    assert_eq!(zero["points"].samples(), initial["points"].samples());
    assert_eq!(
        zero["points"].points().unwrap().attributes,
        initial["points"].points().unwrap().attributes
    );
    p.graph
        .set_param(&reg, &sim, "years", ParamValue::Int(3))
        .unwrap();
    let reports = Mutex::new(Vec::new());
    let progress = |f| reports.lock().unwrap().push(f);
    evaluate_node(
        &p.graph,
        &reg,
        &p.world,
        spec,
        &sim,
        &EvalOptions {
            progress: Some(&progress),
            ..Default::default()
        },
    )
    .unwrap();
    let values = reports.into_inner().unwrap();
    assert!(values.len() > 5);
    assert!(values.windows(2).all(|v| v[1] >= v[0]), "{values:?}");
    let cancel = AtomicBool::new(false);
    let cache = terrain_core::EvalCache::default();
    let progress = |f| {
        if f > 0.2 {
            cancel.store(true, Ordering::Relaxed)
        }
    };
    assert!(
        evaluate_node(
            &p.graph,
            &reg,
            &p.world,
            spec,
            &sim,
            &EvalOptions {
                cancel: Some(&cancel),
                cache: Some(&cache),
                progress: Some(&progress),
                ..Default::default()
            }
        )
        .is_err()
    );
    cancel.store(false, Ordering::Relaxed);
    let resumed = evaluate_node(
        &p.graph,
        &reg,
        &p.world,
        spec,
        &sim,
        &EvalOptions {
            cache: Some(&cache),
            ..Default::default()
        },
    )
    .unwrap();
    let fresh = evaluate_node(&p.graph, &reg, &p.world, spec, &sim, &Default::default()).unwrap();
    assert_eq!(
        resumed["points"].points().unwrap().attributes,
        fresh["points"].points().unwrap().attributes
    );
}
#[test]
fn instance_controls_keep_positions_and_ground_weights_normalize() {
    let (reg, mut p, sim) = setup();
    let instances = p
        .graph
        .add_node(&reg, "vegetation.instances", [900., 0.])
        .unwrap();
    p.graph
        .connect(&reg, &sim, "points", &instances, "plants")
        .unwrap();
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let before = evaluate_node(&p.graph, &reg, &p.world, spec, &instances, &Default::default()).unwrap();
    p.graph
        .set_param(&reg, &instances, "lod_far_m", ParamValue::Float(900.))
        .unwrap();
    let after = evaluate_node(&p.graph, &reg, &p.world, spec, &instances, &Default::default()).unwrap();
    assert_eq!(before["points"].samples(), after["points"].samples());
    assert_eq!(
        before["points"].points().unwrap().attributes,
        after["points"].points().unwrap().attributes
    );
    p.set_export(&instances, "points", "json_attributed", true)
        .unwrap();
    p.set_export(&instances, "points", "exr_points", true).unwrap();
    let folder = std::env::temp_dir().join(format!("lt-instance-export-{}", std::process::id()));
    let reports = Mutex::new(Vec::new());
    let progress = |value| reports.lock().unwrap().push(value);
    terrain_core::export::build_marked(
        &p,
        &reg,
        65,
        &folder,
        &EvalOptions {
            progress: Some(&progress),
            ..Default::default()
        },
    )
    .unwrap();
    let reports = reports.into_inner().unwrap();
    assert!(
        reports.windows(2).all(|v| v[1] >= v[0]),
        "build/export progress {reports:?}"
    );
    assert_eq!(reports.last(), Some(&1.));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(folder.join("build.json")).unwrap()).unwrap();
    for file in manifest["files"].as_array().unwrap() {
        assert_eq!(file["point_schema"]["instance_layout"]["lod_far_m"], 900.);
    }
    std::fs::remove_dir_all(folder).unwrap();
    let ground = p
        .graph
        .add_node(&reg, "vegetation.ground_layers", [1100., 0.])
        .unwrap();
    p.graph
        .connect(&reg, &sim, "canopy_cover", &ground, "canopy")
        .unwrap();
    p.graph
        .connect(&reg, &sim, "light_at_ground", &ground, "light")
        .unwrap();
    p.graph.connect(&reg, &sim, "age_class", &ground, "age").unwrap();
    let layers = evaluate_node(&p.graph, &reg, &p.world, spec, &ground, &Default::default()).unwrap();
    for i in 0..spec.len() {
        let total: f32 = layers.values().map(|v| v.samples()[i]).sum();
        assert!((total - 1.).abs() < 1e-6);
    }
}
