use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use terrain_core::ecosystem::{
    EcosystemState, PlantState, PointAssembler, StateConfig, StateLimits, StateMonitor, StatePlan, StateStep,
    child_id, collect_initial_points, simulate_state,
};
use terrain_core::error::{CoreError, Result};
use terrain_core::tiled::tiles;
use terrain_core::{
    EvalContext, EvalOptions, GridSpec, NodeKind, NodeRegistry, NodeSchema, Outputs, PlantAttributes, Point,
    PointSet, PortDef, PortType, Project, Reach, Value,
};

fn point(x: f32, species: u16, scale: f32) -> Point {
    Point {
        x_m: x,
        y_m: 8.0,
        z_m: 10.0,
        rotation_deg: 0.0,
        scale,
        species,
    }
}

fn line_state(spec: GridSpec) -> EcosystemState {
    let mut plants = Vec::new();
    for i in 0..32u64 {
        plants.push(PlantState {
            id: i + 1,
            point: point(
                1.0 + i as f32 * 2.0,
                (i % 2) as u16,
                if i == 0 { 1.0 } else { 0.0 },
            ),
            attributes: None,
        });
    }
    EcosystemState {
        spec,
        species: vec!["oak".into(), "pine".into()],
        plants,
    }
}

fn config(years: u32, interaction_reach_m: f64, tile_size: u32) -> StateConfig {
    StateConfig {
        years,
        initial_reach_m: 0.0,
        interaction_reach_m,
        dispersal_reach_m: 0.0,
        tile_size,
        limits: StateLimits::default(),
    }
}

struct Spread;

impl StateStep for Spread {
    fn advance(
        &self,
        _year: u32,
        plants: &[PlantState],
        _species: &[String],
        monitor: &dyn StateMonitor,
    ) -> Result<Vec<PlantState>> {
        let mut next = Vec::with_capacity(plants.len());
        for (i, plant) in plants.iter().enumerate() {
            if monitor.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            let active = plant.point.scale > 0.5
                || plants
                    .iter()
                    .any(|other| other.point.scale > 0.5 && (plant.point.x_m - other.point.x_m).abs() <= 2.0);
            let mut plant = *plant;
            plant.point.scale = if active { 1.0 } else { 0.0 };
            next.push(plant);
            if i % 8 == 0 {
                monitor.report(i as f32 / plants.len().max(1) as f32);
            }
        }
        Ok(next)
    }
}

#[test]
fn multi_year_influence_crosses_several_tile_boundaries_exactly() {
    let spec = GridSpec::new(129, 17, [0.0, 0.0], [128.0, 16.0]);
    let initial = line_state(spec);
    let years = 12;
    let mut reference = initial.plants.clone();
    let monitor = NeverCancel;
    for year in 0..years {
        reference = Spread
            .advance(year, &reference, &initial.species, &monitor)
            .unwrap();
    }
    reference.sort_unstable_by_key(|p| p.id);
    for tile_size in [8, 13, 19] {
        let plan = StatePlan::new(spec, config(years, 2.0, tile_size)).unwrap();
        assert_eq!(plan.total_reach_m, 24.0);
        assert!(!plan.global_fallback);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let result = pool
                .install(|| simulate_state(&initial, &plan, &Spread, None, None))
                .unwrap();
            assert_eq!(
                result.plants, reference,
                "tile size {tile_size}, threads {threads}"
            );
            assert_eq!(result.plants.iter().filter(|p| p.point.scale > 0.5).count(), 13);
        }
    }
}

struct NeverCancel;
impl StateMonitor for NeverCancel {
    fn is_cancelled(&self) -> bool {
        false
    }
    fn report(&self, _fraction: f32) {}
}

struct DoublePopulation;
impl StateStep for DoublePopulation {
    fn advance(
        &self,
        year: u32,
        plants: &[PlantState],
        _species: &[String],
        _monitor: &dyn StateMonitor,
    ) -> Result<Vec<PlantState>> {
        let mut next = plants.to_vec();
        next.extend(plants.iter().map(|plant| PlantState {
            id: child_id(plant.id, year, 0),
            point: plant.point,
            attributes: None,
        }));
        Ok(next)
    }
}

#[test]
fn fallback_runs_one_world_solve_and_reports_mid_step_progress() {
    let spec = GridSpec::new(65, 17, [0.0, 0.0], [64.0, 16.0]);
    let initial = line_state(spec);
    let plan = StatePlan::new(spec, config(20, 2.0, 8)).unwrap();
    assert!(plan.global_fallback);
    let progress = Mutex::new(Vec::new());
    let report = |p| progress.lock().unwrap().push(p);
    let result = simulate_state(&initial, &plan, &Spread, None, Some(&report)).unwrap();
    assert_eq!(result.plants.len(), initial.plants.len());
    let progress = progress.lock().unwrap();
    assert!(progress.iter().any(|&p| p > 0.0 && p < 0.05));
    assert!(progress.windows(2).all(|p| p[0] <= p[1]));
    assert_eq!(*progress.last().unwrap(), 1.0);
}

#[test]
fn limits_cancel_and_cache_fingerprint_cover_state_inputs() {
    let spec = GridSpec::new(65, 17, [0.0, 0.0], [64.0, 16.0]);
    let initial = line_state(spec);
    let mut settings = config(3, 2.0, 8);
    settings.limits.max_plants = 16;
    let plan = StatePlan::new(spec, settings).unwrap();
    assert!(matches!(
        simulate_state(&initial, &plan, &Spread, None, None),
        Err(CoreError::Project(_))
    ));
    settings.years = 1;
    settings.interaction_reach_m = 20.0;
    settings.limits.max_plants = 33;
    let growth_plan = StatePlan::new(spec, settings).unwrap();
    assert!(matches!(
        simulate_state(&initial, &growth_plan, &DoublePopulation, None, None),
        Err(CoreError::Project(_))
    ));
    settings.years = 3;
    settings.interaction_reach_m = 2.0;
    settings.limits = StateLimits::default();
    let plan = StatePlan::new(spec, settings).unwrap();
    let cancel = AtomicBool::new(false);
    let progress = |p: f32| {
        if p > 0.1 {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    assert!(matches!(
        simulate_state(&initial, &plan, &Spread, Some(&cancel), Some(&progress)),
        Err(CoreError::Cancelled)
    ));
    assert_ne!(plan.cache_key(&initial, 1), plan.cache_key(&initial, 2));
    let mut changed = initial.clone();
    changed.plants[0].point.scale = 0.75;
    assert_ne!(plan.cache_key(&initial, 1), plan.cache_key(&changed, 1));
    assert_ne!(
        plan.cache_key(&initial, 1),
        StatePlan::new(spec, config(4, 2.0, 8))
            .unwrap()
            .cache_key(&initial, 1)
    );
    assert!(StatePlan::new(spec, config(257, 2.0, 8)).is_err());
    assert_ne!(child_id(1, 1, 0), child_id(1, 2, 0));
}

#[test]
fn owned_stream_remaps_species_and_deduplicates_edges() {
    let spec = GridSpec::new(9, 9, [0.0, 0.0], [8.0, 8.0]);
    let parts = tiles(spec, 5);
    let mut assembler = PointAssembler::new(spec, [8.0, 8.0], StateLimits::default());
    let mut chunks = Vec::new();
    for tile in &parts {
        let mut points = PointSet::new(tile.core, "pine");
        points.species = if tile.index[0] % 2 == 0 {
            vec!["pine".into(), "oak".into()]
        } else {
            vec!["oak".into(), "pine".into()]
        };
        let pine = points.species.iter().position(|s| s == "pine").unwrap() as u16;
        let oak = points.species.iter().position(|s| s == "oak").unwrap() as u16;
        points.push(Point {
            y_m: tile.core.origin_m[1] as f32,
            ..point(tile.core.origin_m[0] as f32, pine, 1.0)
        });
        points.push(Point {
            y_m: tile.core.origin_m[1] as f32,
            ..point(tile.core.origin_m[0] as f32, pine, 1.0)
        });
        points
            .push_with_attributes(
                Point {
                    y_m: 8.0,
                    ..point(8.0, oak, 1.0)
                },
                PlantAttributes {
                    stable_id: (1u64 << 55) + 42,
                    age_yr: Some(23.0),
                    canopy_radius_m: Some(3.0),
                    ..Default::default()
                },
            )
            .unwrap();
        assembler.push(tile, &points).unwrap();
        chunks.push((*tile, points));
    }
    let state = assembler.finish().unwrap();
    assert_eq!(state.species, ["oak", "pine"]);
    assert_eq!(state.plants.len(), 5);
    assert_eq!(
        state
            .plants
            .iter()
            .filter(|p| p.point.x_m == 8.0 && p.point.y_m == 8.0)
            .count(),
        1
    );
    assert_eq!(state.to_point_set().len(), 5);
    assert_eq!(
        state.to_point_set().stable_id_at(
            state
                .to_point_set()
                .iter()
                .position(|p| p.x_m == 8.0 && p.y_m == 8.0)
                .unwrap()
        ),
        (1u64 << 55) + 42
    );
    let mut reordered = PointAssembler::new(spec, [8.0, 8.0], StateLimits::default());
    for (tile, points) in chunks.iter().rev() {
        reordered.push(tile, points).unwrap();
    }
    assert_eq!(reordered.finish().unwrap(), state);
}

struct PointSource(NodeSchema);
impl PointSource {
    fn new() -> Self {
        Self(NodeSchema {
            type_id: "test.points".into(),
            type_version: 1,
            label: "Points".into(),
            category: "Test".into(),
            description: String::new(),
            inputs: vec![],
            outputs: vec![PortDef::new("out", "Points", PortType::PointSet)],
            params: vec![],
            gpu: false,
        })
    }
}
impl NodeKind for PointSource {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn reach(&self, _ctx: &EvalContext) -> Reach {
        Reach::Local(0.0)
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let mut points = PointSet::new(ctx.spec, "oak");
        for x in 0..=16 {
            if x as f64 >= ctx.spec.origin_m[0] && x as f64 <= ctx.spec.origin_m[0] + ctx.spec.extent_m[0] {
                points.push(Point {
                    x_m: x as f32,
                    y_m: 8.0,
                    z_m: 0.0,
                    rotation_deg: 0.0,
                    scale: 1.0,
                    species: 0,
                });
            }
        }
        Ok(BTreeMap::from([("out".into(), Value::Points(Arc::new(points)))]))
    }
}

#[test]
fn canonical_graph_point_stream_is_owned_and_stable() {
    let mut registry = NodeRegistry::new();
    registry.register(PointSource::new());
    let mut project = Project::default();
    project.world.size_m = [16.0, 16.0];
    let node = project
        .graph
        .add_node(&registry, "test.points", [0.0, 0.0])
        .unwrap();
    let mut ids = Vec::new();
    for core in [5, 9] {
        let state = collect_initial_points(
            &project.graph,
            &registry,
            &project.world,
            1.0,
            &node,
            "out",
            core,
            StateLimits::default(),
            &EvalOptions::default(),
        )
        .unwrap();
        assert_eq!(state.plants.len(), 17);
        assert_eq!(state.species, ["oak"]);
        ids.push(state.plants.iter().map(|p| p.id).collect::<Vec<_>>());
    }
    assert_eq!(ids[0], ids[1]);
}
