use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use terrain_core::error::{CoreError, Result};
use terrain_core::tiled::{evaluate_analysis_tiled, evaluate_tiled};
use terrain_core::{
    EvalCache, EvalContext, EvalOptions, FieldUnit, Grid, GridSpec, NodeKind, NodeRegistry, NodeSchema,
    Outputs, PortDef, PortType, Project, Reach, ScalarGrid, Value, evaluate_node,
};

struct AnalyticField(NodeSchema);

impl AnalyticField {
    fn new(type_id: &str, unit: FieldUnit) -> Self {
        Self(NodeSchema {
            type_id: type_id.into(),
            type_version: 1,
            label: "Analytic physical field".into(),
            category: "Test".into(),
            description: String::new(),
            inputs: vec![],
            outputs: vec![PortDef::new("out", "Out", PortType::ScalarField).with_unit(unit)],
            params: vec![],
            gpu: false,
        })
    }
}

impl NodeKind for AnalyticField {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        ctx.report_progress(0.5);
        if ctx.is_cancelled() {
            return Err(CoreError::Cancelled);
        }
        let grid = Grid::from_fn(ctx.spec, |x, y| {
            ((x * 0.013).sin() * 12.0 + (y * 0.017).cos() * 5.0) as f32
        });
        Ok(Outputs::from([(
            "out".into(),
            Value::Scalar(Arc::new(ScalarGrid::new(grid, self.0.outputs[0].unit.unwrap()))),
        )]))
    }

    fn reach(&self, _ctx: &EvalContext) -> Reach {
        Reach::Local(0.0)
    }
}

struct InputField(NodeSchema);

impl InputField {
    fn new(type_id: &str, unit: FieldUnit) -> Self {
        Self(NodeSchema {
            type_id: type_id.into(),
            type_version: 1,
            label: "Physical input".into(),
            category: "Test".into(),
            description: String::new(),
            inputs: vec![PortDef::new("in", "In", PortType::ScalarField).with_unit(unit)],
            outputs: vec![],
            params: vec![],
            gpu: false,
        })
    }
}

impl NodeKind for InputField {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn evaluate(&self, _ctx: &EvalContext) -> Result<Outputs> {
        Ok(Outputs::new())
    }
}

fn setup() -> (Project, NodeRegistry, String) {
    let mut registry = NodeRegistry::new();
    registry.register(AnalyticField::new("test.temperature", FieldUnit::Celsius));
    let mut project = Project::default();
    let id = project
        .graph
        .add_node(&registry, "test.temperature", [0.0, 0.0])
        .unwrap();
    (project, registry, id)
}

#[test]
fn scalar_links_require_equal_units_and_preserve_legacy_types() {
    let (mut project, mut registry, source) = setup();
    registry.register(InputField::new("test.celsius_input", FieldUnit::Celsius));
    registry.register(InputField::new("test.rain_input", FieldUnit::MillimetresPerYear));
    let same = project
        .graph
        .add_node(&registry, "test.celsius_input", [0.0, 0.0])
        .unwrap();
    let other = project
        .graph
        .add_node(&registry, "test.rain_input", [0.0, 0.0])
        .unwrap();
    project
        .graph
        .connect(&registry, &source, "out", &same, "in")
        .unwrap();
    assert!(matches!(
        project.graph.connect(&registry, &source, "out", &other, "in"),
        Err(CoreError::InvalidLink { .. })
    ));
    assert!(!PortType::ScalarField.can_feed(PortType::Mask));
    assert!(!PortType::Mask.can_feed(PortType::ScalarField));
}

#[test]
fn scalar_unit_change_invalidates_cached_result() {
    let (project, celsius_registry, id) = setup();
    let spec = GridSpec::new(9, 9, [0.0, 0.0], [40.0, 40.0]);
    let cache = EvalCache::new(1 << 20);
    let opts = EvalOptions {
        cache: Some(&cache),
        ..Default::default()
    };
    evaluate_node(
        &project.graph,
        &celsius_registry,
        &project.world,
        spec,
        &id,
        &opts,
    )
    .unwrap();
    assert_eq!(cache.stats().misses, 1);

    let mut metres_registry = NodeRegistry::new();
    metres_registry.register(AnalyticField::new("test.temperature", FieldUnit::Metres));
    let output = evaluate_node(&project.graph, &metres_registry, &project.world, spec, &id, &opts).unwrap();
    assert_eq!(output["out"].scalar().unwrap().unit, FieldUnit::Metres);
    assert_eq!(cache.stats().misses, 2);
}

#[test]
fn physical_grid_is_exact_in_tiles_across_origins_and_core_sizes() {
    let (project, registry, id) = setup();
    for origin in [[0.0, 0.0], [125.0, -90.0]] {
        let spec = GridSpec::new(65, 49, origin, [320.0, 240.0]);
        let full = evaluate_node(
            &project.graph,
            &registry,
            &project.world,
            spec,
            &id,
            &EvalOptions::default(),
        )
        .unwrap();
        let expected = full["out"].samples().to_vec();
        for core in [8, 17, 31] {
            let mut actual = vec![f32::NAN; spec.len()];
            evaluate_tiled(
                &project.graph,
                &registry,
                &project.world,
                spec,
                &[(id.clone(), "out".into())],
                core,
                &EvalOptions::default(),
                &mut |tile, _, _, value| {
                    assert_eq!(value.scalar().unwrap().unit, FieldUnit::Celsius);
                    let offset = tile.core.offset();
                    for j in 0..tile.core.height {
                        for i in 0..tile.core.width {
                            let dst =
                                (j + offset[1]) as usize * spec.width as usize + (i + offset[0]) as usize;
                            let src = j as usize * tile.core.width as usize + i as usize;
                            actual[dst] = value.samples()[src];
                        }
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(actual, expected, "origin={origin:?}, core={core}");
        }
    }
}

#[test]
fn tiled_physical_progress_is_monotonic_and_can_cancel() {
    let (project, registry, id) = setup();
    let spec = GridSpec::new(65, 65, [0.0, 0.0], [320.0, 320.0]);
    let samples = Mutex::new(Vec::new());
    let progress = |p: f32| samples.lock().unwrap().push(p);
    let target = [(id.clone(), "out".into())];
    evaluate_tiled(
        &project.graph,
        &registry,
        &project.world,
        spec,
        &target,
        17,
        &EvalOptions {
            progress: Some(&progress),
            ..Default::default()
        },
        &mut |_, _, _, _| Ok(()),
    )
    .unwrap();
    let values = samples.lock().unwrap();
    assert!(!values.is_empty());
    assert!(values.windows(2).all(|p| p[0] <= p[1]));
    assert_eq!(*values.last().unwrap(), 1.0);

    let cancel = AtomicBool::new(false);
    let progress = |p: f32| {
        if p > 0.25 {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let result = evaluate_tiled(
        &project.graph,
        &registry,
        &project.world,
        spec,
        &target,
        17,
        &EvalOptions {
            cancel: Some(&cancel),
            progress: Some(&progress),
            ..Default::default()
        },
        &mut |_, _, _, _| Ok(()),
    );
    assert!(matches!(result, Err(CoreError::Cancelled)));
}

#[test]
fn analysis_entry_point_evaluates_upstream_without_a_full_world_allocation() {
    let (mut project, registry, id) = setup();
    project.world.size_m = [320.0, 240.0];
    let spec = GridSpec::analysis_world(&project.world, 5.0).unwrap();
    let expected = evaluate_node(
        &project.graph,
        &registry,
        &project.world,
        spec,
        &id,
        &EvalOptions::default(),
    )
    .unwrap();
    let mut actual = vec![f32::NAN; spec.len()];
    evaluate_analysis_tiled(
        &project.graph,
        &registry,
        &project.world,
        5.0,
        &[(id.clone(), "out".into())],
        17,
        &EvalOptions::default(),
        &mut |tile, _, _, value| {
            let offset = tile.core.offset();
            for j in 0..tile.core.height {
                for i in 0..tile.core.width {
                    let dst = (j + offset[1]) as usize * spec.width as usize + (i + offset[0]) as usize;
                    let src = j as usize * tile.core.width as usize + i as usize;
                    actual[dst] = value.samples()[src];
                }
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(actual, expected["out"].samples());

    project.world.size_m = [65_536.0, 65_536.0];
    let huge = GridSpec::analysis_world(&project.world, 1.0).unwrap();
    assert_eq!(huge.width, 65_537);
    let cancel = AtomicBool::new(false);
    let mut seen = 0;
    let result = evaluate_analysis_tiled(
        &project.graph,
        &registry,
        &project.world,
        1.0,
        &[(id.clone(), "out".into())],
        513,
        &EvalOptions {
            cancel: Some(&cancel),
            ..Default::default()
        },
        &mut |tile, _, _, value| {
            seen += 1;
            assert!(tile.core.len() <= 513 * 513);
            assert!(value.bytes() <= 513 * 513 * 4);
            cancel.store(true, Ordering::Relaxed);
            Ok(())
        },
    );
    assert_eq!(seen, 1);
    assert!(matches!(result, Err(CoreError::Cancelled)));

    assert!(matches!(
        evaluate_analysis_tiled(
            &project.graph,
            &registry,
            &project.world,
            1.0,
            &[(id.clone(), "out".into())],
            65_537,
            &EvalOptions::default(),
            &mut |_, _, _, _| Ok(()),
        ),
        Err(CoreError::Project(_))
    ));
}
