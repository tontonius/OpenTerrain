use std::sync::{Arc, atomic::AtomicBool};
use terrain_core::export::{ExportFormat, POINTS_ENCODING, write_value, write_value_controlled};
use terrain_core::points::{PlantAttributes, Point, PointSet};
use terrain_core::{EvalOptions, GridSpec, Value, World};
fn fixture() -> PointSet {
    let spec = GridSpec::new(3, 3, [0., 0.], [100., 100.]);
    let mut p = PointSet::new(spec, "synthetic");
    for (id, x) in [(u64::MAX - 1, 20.), (1, 10.)] {
        p.push_with_attributes(
            Point {
                x_m: x,
                y_m: 10.,
                z_m: -42.25,
                rotation_deg: 125.,
                scale: 2.,
                species: 0,
            },
            PlantAttributes {
                stable_id: id,
                height_m: Some(12.),
                canopy_radius_m: Some(3.),
                health: Some(0.8),
                ..Default::default()
            },
        )
        .unwrap();
    }
    p
}
#[test]
fn attributed_formats_preserve_exact_ids_units_and_legacy_contract() {
    let p = fixture();
    let value = Value::Points(Arc::new(p.clone()));
    let dir = std::env::temp_dir().join(format!("lt-attributed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for format in [
        ExportFormat::CsvAttributed,
        ExportFormat::JsonAttributed,
        ExportFormat::ExrPoints,
    ] {
        let path = dir.join(format.extension());
        let file = write_value(&value, &World::default(), format, &path, "test", "points").unwrap();
        assert_eq!(file.point_schema.unwrap().version, 2);
        assert_eq!(file.points, Some(2));
        if format == ExportFormat::JsonAttributed {
            let data: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(data["points"][0][6], "0000000000000001");
            assert_eq!(data["points"][1][6], "fffffffffffffffe");
            assert_eq!(data["points"][0][2], -42.25);
            assert_eq!(data["points"][0][8], 12.);
        }
        if format == ExportFormat::ExrPoints {
            use exr::prelude::*;
            let image = read()
                .no_deep_data()
                .largest_resolution_level()
                .all_channels()
                .all_layers()
                .all_attributes()
                .from_file(&path)
                .unwrap();
            let channels = &image.layer_data[0].channel_data.list;
            let ids = channels.iter().find(|c| c.name.to_string() == "IdHi").unwrap();
            match &ids.sample_data {
                FlatSamples::U32(values) => assert_eq!(&values[..2], &[0, u32::MAX]),
                _ => panic!("identity channel must be integer"),
            }
        }
    }
    let path = dir.join("legacy.csv");
    let file = write_value(
        &value,
        &World::default(),
        ExportFormat::Csv,
        &path,
        "test",
        "points",
    )
    .unwrap();
    assert!(file.point_schema.is_none());
    assert_eq!(file.encoding, POINTS_ENCODING);
    assert_eq!(std::fs::read_to_string(path).unwrap(), p.to_csv());
    let cancelled = AtomicBool::new(true);
    let path = dir.join("cancelled.json");
    assert!(
        write_value_controlled(
            &value,
            &World::default(),
            ExportFormat::JsonAttributed,
            &path,
            "test",
            "points",
            &EvalOptions {
                cancel: Some(&cancelled),
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(!path.exists());
    let empty = Value::Points(Arc::new(PointSet::new(p.spec, "synthetic")));
    write_value(
        &empty,
        &World::default(),
        ExportFormat::ExrPoints,
        &dir.join("empty.exr"),
        "test",
        "points",
    )
    .unwrap();
}
