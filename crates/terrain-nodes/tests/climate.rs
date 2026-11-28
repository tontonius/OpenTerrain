//! Climate node contracts over fixed physical analysis and display grids.

mod support;

use std::collections::BTreeMap;

use support::{registry, temp_dir};
use terrain_core::export::build_marked;
use terrain_core::tiled::evaluate_tiled;
use terrain_core::{EvalOptions, FieldUnit, GridSpec, ParamValue, Project, Value, evaluate_node};

fn project() -> (Project, String) {
    let reg = registry();
    let mut p = Project::default();
    p.world.size_m = [1024.0, 1024.0];
    p.world.height_range_m = [0.0, 2000.0];
    let terrain = p.graph.add_node(&reg, "primitive.cone", [0.0, 0.0]).unwrap();
    p.graph
        .set_param(&reg, &terrain, "height_m", ParamValue::Float(1500.0))
        .unwrap();
    p.graph
        .set_param(&reg, &terrain, "radius_m", ParamValue::Float(400.0))
        .unwrap();
    let climate = p.graph.add_node(&reg, "data.climate", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &climate, "in").unwrap();
    for (key, value) in [
        ("transport_distance_m", 800.0),
        ("transport_detail_m", 32.0),
        ("analysis_detail_m", 16.0),
    ] {
        p.graph
            .set_param(&reg, &climate, key, ParamValue::Float(value))
            .unwrap();
    }
    (p, climate)
}

fn output(p: &Project, id: &str, res: u32) -> BTreeMap<String, Value> {
    let spec = GridSpec::full_world(&p.world, res).unwrap();
    evaluate_node(&p.graph, &registry(), &p.world, spec, id, &EvalOptions::default()).unwrap()
}

fn tiled(p: &Project, id: &str, res: u32, tile_size: u32) -> BTreeMap<String, Vec<f32>> {
    let reg = registry();
    let full = GridSpec::full_world(&p.world, res).unwrap();
    let schema = reg.schema("data.climate").unwrap();
    let targets: Vec<_> = schema
        .outputs
        .iter()
        .map(|o| (id.to_string(), o.key.clone()))
        .collect();
    let mut assembled: BTreeMap<String, Vec<f32>> = schema
        .outputs
        .iter()
        .map(|o| (o.key.clone(), vec![f32::NAN; full.len()]))
        .collect();
    evaluate_tiled(
        &p.graph,
        &reg,
        &p.world,
        full,
        &targets,
        tile_size,
        &EvalOptions::default(),
        &mut |tile, _, port, value| {
            let data = assembled.get_mut(port).unwrap();
            let offset = tile.core.offset();
            let samples = value.samples();
            for j in 0..tile.core.height as usize {
                let at = (offset[1] as usize + j) * full.width as usize + offset[0] as usize;
                let src = j * tile.core.width as usize;
                let n = tile.core.width as usize;
                data[at..at + n].copy_from_slice(&samples[src..src + n]);
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(assembled.values().all(|data| data.iter().all(|v| v.is_finite())));
    assembled
}

#[test]
fn raw_units_previews_and_fixed_world_analysis() {
    let (p, id) = project();
    let a = output(&p, &id, 256);
    let b = output(&p, &id, 512);
    for (key, unit) in [
        ("temperature", FieldUnit::Celsius),
        ("precipitation", FieldUnit::MillimetresPerYear),
        ("growing_season", FieldUnit::DegreeDays),
    ] {
        for out in [&a, &b] {
            let field = out[key].scalar().unwrap();
            assert_eq!(field.unit, unit);
            let preview = out[&format!("{key}_preview")].grid();
            for (raw, normalized) in field.grid.data.iter().zip(&preview.data) {
                assert!((*normalized - unit.normalize_preview(*raw)).abs() < 1.0e-6);
            }
        }
    }
    // Raw temperature is calibrated in metres, not normalized world height.
    let centre = a["temperature"].grid().sample_bilinear_m(512.0, 512.0);
    let corner = a["temperature"].grid().sample_bilinear_m(0.0, 0.0);
    assert!(centre < corner - 8.0);
    // Both display grids sample the same fixed 16 m climate analysis.
    for key in ["temperature", "precipitation", "growing_season"] {
        let lo = a[key].grid().sample_bilinear_m(512.0, 512.0);
        let hi = b[key].grid().sample_bilinear_m(512.0, 512.0);
        let tolerance = if key == "precipitation" {
            30.0
        } else if key == "growing_season" {
            50.0
        } else {
            1.0
        };
        assert!((lo - hi).abs() < tolerance, "{key}: {lo} vs {hi}");
    }
}

#[test]
fn ordinary_and_tiled_evaluation_share_climate_world_pass() {
    let (p, id) = project();
    for res in [256, 512] {
        let direct = output(&p, &id, res);
        for tile_size in [41, 128] {
            let tile = tiled(&p, &id, res, tile_size);
            for (key, value) in &direct {
                assert_eq!(value.samples(), tile[key], "{key} at {res}, tile {tile_size}");
            }
        }
    }
}

#[test]
fn raw_fields_and_preview_masks_export_with_units() {
    let (mut p, id) = project();
    p.set_export(&id, "temperature", "exr32", true).unwrap();
    p.set_export(&id, "precipitation", "exr32", true).unwrap();
    p.set_export(&id, "growing_season", "exr32", true).unwrap();
    p.set_export(&id, "temperature_preview", "png8", true).unwrap();
    let dir = temp_dir("climate-export");
    let files = build_marked(&p, &registry(), 129, &dir, &EvalOptions::default()).unwrap();
    assert_eq!(files.len(), 5);
    let raw = output(&p, &id, 129);
    for port in ["temperature", "precipitation", "growing_season"] {
        let path = files
            .iter()
            .find(|path| {
                path.extension().is_some_and(|extension| extension == "exr")
                    && path.file_name().unwrap().to_string_lossy().contains(port)
            })
            .unwrap();
        let exr = exr::prelude::read_first_flat_layer_from_file(path).unwrap();
        let values: Vec<f32> = exr.layer_data.channel_data.list[0]
            .sample_data
            .values_as_f32()
            .collect();
        assert_eq!(
            values,
            raw[port].samples(),
            "{port} EXR must retain physical values"
        );
    }
    let info: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("build.json")).unwrap()).unwrap();
    for (port, unit) in [
        ("temperature", "celsius"),
        ("precipitation", "millimetres_per_year"),
        ("growing_season", "degree_days"),
    ] {
        let entry = info["files"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["port"] == port)
            .unwrap();
        assert_eq!(entry["unit"], unit);
    }
    let preview = info["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["port"] == "temperature_preview")
        .unwrap();
    assert_eq!(preview["format"], "png8");
    let (loaded, warnings) = Project::from_binary(&p.to_binary().unwrap(), &registry()).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(
        output(&p, &id, 129)["temperature"].samples(),
        output(&loaded, &id, 129)["temperature"].samples()
    );
}

#[test]
fn authored_scalar_baseline_connects_only_matching_units() {
    let reg = registry();
    let (mut p, first) = project();
    let terrain = p.graph.link_into(&first, "in").unwrap().from.0.clone();
    p.graph
        .set_param(&reg, &first, "base_precip_mm", ParamValue::Float(300.0))
        .unwrap();
    p.graph
        .set_param(&reg, &first, "orographic_strength", ParamValue::Float(0.0))
        .unwrap();
    let second = p.graph.add_node(&reg, "data.climate", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &second, "in").unwrap();
    p.graph
        .set_param(&reg, &second, "orographic_strength", ParamValue::Float(0.0))
        .unwrap();
    assert!(
        p.graph
            .connect(&reg, &first, "temperature", &second, "baseline_precipitation")
            .is_err()
    );
    p.graph
        .connect(&reg, &first, "precipitation", &second, "baseline_precipitation")
        .unwrap();
    let out = output(&p, &second, 129);
    assert!(
        out["precipitation"]
            .samples()
            .iter()
            .all(|v| (*v - 300.0).abs() < 1.0e-3)
    );
}

#[test]
fn excessive_world_and_analysis_detail_are_rejected_before_allocation() {
    let (mut p, id) = project();
    p.world.size_m = [100_000.0, 100_000.0];
    p.graph
        .set_param(&registry(), &id, "analysis_detail_m", ParamValue::Float(4.0))
        .unwrap();
    let spec = GridSpec::full_world(&p.world, 65).unwrap();
    let error = evaluate_node(
        &p.graph,
        &registry(),
        &p.world,
        spec,
        &id,
        &EvalOptions::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("four million cells"), "{error}");
}
