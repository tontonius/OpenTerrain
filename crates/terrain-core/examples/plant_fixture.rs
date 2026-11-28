//! Generate the small cross-language attributed import contract fixture.
use std::{path::Path, sync::Arc};
use terrain_core::export::{BuildInfo, ExportFormat, write_value};
use terrain_core::points::{PlantAttributes, Point, PointSet};
use terrain_core::{Grid, GridSpec, Value, World};
fn main() {
    let folder = std::env::args().nth(1).expect("output folder");
    let folder = Path::new(&folder);
    std::fs::create_dir_all(folder).unwrap();
    let world = World {
        size_m: [128., 128.],
        height_range_m: [-50., 100.],
        ..Default::default()
    };
    let spec = GridSpec::full_world(&world, 33).unwrap();
    let mut points = PointSet::new(spec, "synthetic");
    points.species.push("unknown_dimensions".into());
    for (i, id) in [1, u64::MAX - 1, 0x0123456789abcdef].into_iter().enumerate() {
        points
            .push_with_attributes(
                Point {
                    x_m: 20. + i as f32 * 20.,
                    y_m: 32.,
                    z_m: -42.25,
                    rotation_deg: 90.,
                    scale: 2.,
                    species: if i == 2 { 1 } else { 0 },
                },
                PlantAttributes {
                    stable_id: id,
                    height_m: if i == 2 { None } else { Some(12.) },
                    canopy_radius_m: if i == 2 { None } else { Some(3.) },
                    age_yr: Some(10.),
                    health: Some(0.8),
                    wind_stiffness: Some(0.25),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let value = Value::Points(Arc::new(points));
    let mut files = Vec::new();
    for format in [
        ExportFormat::JsonAttributed,
        ExportFormat::CsvAttributed,
        ExportFormat::ExrPoints,
        ExportFormat::Csv,
    ] {
        files.push(
            write_value(
                &value,
                &world,
                format,
                &folder.join(format!("plants.{}", format.extension())),
                "plants",
                "points",
            )
            .unwrap(),
        );
    }
    files.push(
        write_value(
            &Value::Heightfield(Arc::new(Grid::filled(spec, -42.25))),
            &world,
            ExportFormat::Exr32,
            &folder.join("height.exr"),
            "terrain",
            "out",
        )
        .unwrap(),
    );
    std::fs::write(
        folder.join("build.json"),
        serde_json::to_vec_pretty(&BuildInfo::new(&world, &spec, files)).unwrap(),
    )
    .unwrap();
}
