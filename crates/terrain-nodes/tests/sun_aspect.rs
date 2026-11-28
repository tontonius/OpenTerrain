//! Sun node physical units and canonical tiled equality.

mod support;

use terrain_core::{
    EvalOptions, FieldUnit, GridSpec, Project, Value, evaluate_analysis_tiled, evaluate_node,
};

fn project() -> (Project, terrain_core::NodeRegistry, String) {
    let reg = support::registry();
    let mut project = Project::default();
    project.world.size_m = [512.0, 512.0];
    let terrain = support::smooth_source(&reg, &mut project);
    let sun = project
        .graph
        .add_node(&reg, "data.sun_aspect", [0.0, 0.0])
        .unwrap();
    project.graph.connect(&reg, &terrain, "out", &sun, "in").unwrap();
    (project, reg, sun)
}

#[test]
fn sun_node_exposes_raw_physical_units_and_flat_validity() {
    let (project, reg, id) = project();
    let spec = GridSpec::full_world(&project.world, 33).unwrap();
    let out = evaluate_node(
        &project.graph,
        &reg,
        &project.world,
        spec,
        &id,
        &EvalOptions::default(),
    )
    .unwrap();
    for (key, unit) in [
        ("aspect", FieldUnit::Degrees),
        ("insolation", FieldUnit::MegajoulesPerSquareMetre),
        ("potential_radiation", FieldUnit::MegajoulesPerSquareMetrePerYear),
        ("heat_load", FieldUnit::UnitlessIndex),
    ] {
        assert_eq!(out[key].scalar().unwrap().unit, unit);
    }
    assert!(matches!(out["aspect_defined"], Value::Mask(_)));
    assert!(
        out["insolation"]
            .scalar()
            .unwrap()
            .grid
            .data
            .iter()
            .all(|&v| v >= 0.0)
    );
    let aspect = &out["aspect"].scalar().unwrap().grid.data;
    let defined = &out["aspect_defined"].grid().data;
    assert!(
        aspect
            .iter()
            .zip(defined)
            .all(|(&a, &valid)| (valid == 0.0 && a.is_nan()) || (valid == 1.0 && (0.0..360.0).contains(&a)))
    );
}

#[test]
fn canonical_sun_tiles_match_direct_grid() {
    let (mut project, reg, id) = project();
    let spec = GridSpec::analysis_world(&project.world, 8.0).unwrap();
    for horizon_m in [0.0, 16.0] {
        project
            .graph
            .set_param(
                &reg,
                &id,
                "horizon_distance_m",
                terrain_core::ParamValue::Float(horizon_m),
            )
            .unwrap();
        project
            .graph
            .set_param(&reg, &id, "horizon_step_m", terrain_core::ParamValue::Float(8.0))
            .unwrap();
        let direct = evaluate_node(
            &project.graph,
            &reg,
            &project.world,
            spec,
            &id,
            &EvalOptions::default(),
        )
        .unwrap();
        let expected = &direct["insolation"].scalar().unwrap().grid.data;
        let mut assembled = vec![None; spec.len()];
        evaluate_analysis_tiled(
            &project.graph,
            &reg,
            &project.world,
            8.0,
            &[(id.clone(), "insolation".into())],
            17,
            &EvalOptions::default(),
            &mut |tile, _, _, value| {
                let field = value.scalar().unwrap();
                assert_eq!(field.unit, FieldUnit::MegajoulesPerSquareMetre);
                let offset = tile.core.offset();
                for j in 0..tile.core.height {
                    for i in 0..tile.core.width {
                        let target =
                            (j + offset[1]) as usize * spec.width as usize + (i + offset[0]) as usize;
                        assembled[target] = Some(
                            field.grid.data[j as usize * tile.core.width as usize + i as usize].to_bits(),
                        );
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        for (actual, expected) in assembled.into_iter().zip(expected) {
            assert_eq!(actual, Some(expected.to_bits()), "horizon distance {horizon_m}");
        }
    }
}
