//! CPU reference scaling harness. Build --release, then measure the binary
//! with /usr/bin/time -v (do not include compiler memory in solver results).
use std::time::Instant;
use terrain_core::export::ExportFormat;
use terrain_core::points::{PlantAttributes, Point, PointSet};
use terrain_core::{EvalOptions, Grid, GridSpec};
use terrain_sim::Unmonitored;
use terrain_sim::growth::{self, Environment, Settings, Species};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let count = args.first().map_or(100_000, |s| s.parse::<usize>().unwrap());
    let years = args.get(1).map_or(10, |s| s.parse::<u32>().unwrap());
    assert!(count <= 2_000_000 && years <= 256);
    let side = (count as f64).sqrt().ceil() as usize;
    let extent = side as f64 * 10.;
    let spec = GridSpec::new(129, 129, [0., 0.], [extent, extent]);
    let terrain = Grid::filled(spec, 0.);
    let mut points = PointSet::new(spec, "synthetic");
    for i in 0..count {
        points
            .push_with_attributes(
                Point {
                    x_m: (i % side) as f32 * 10. + 5.,
                    y_m: (i / side) as f32 * 10. + 5.,
                    z_m: 0.,
                    rotation_deg: 0.,
                    scale: 1.,
                    species: 0,
                },
                PlantAttributes {
                    stable_id: i as u64,
                    age_yr: Some(10.),
                    height_m: Some(5.),
                    canopy_radius_m: Some(2.),
                    health: Some(1.),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let sp = Species {
        name: "synthetic".into(),
        maximum_height_m: 20.,
        canopy_radius_m: 5.,
        lifespan_yr: 200.,
        growth_rate_m_per_yr: 0.5,
        maturity_yr: 20.,
        shade_tolerance: 0.5,
        drought_tolerance: 0.5,
        optimum_temperature_c: 15.,
        temperature_tolerance_c: 10.,
        source: String::new(),
        estimated: true,
    };
    let env = Environment {
        world_size_m: None,
        terrain: &terrain,
        temperature: None,
        moisture: None,
        light: None,
        suitability: None,
        growing_season: None,
        exposure: None,
        snow: None,
        seed_area: None,
        disturbance: None,
        disturbance_year: None,
        grazing: None,
    };
    let settings = Settings {
        max_plants: 2_000_000,
        ..Default::default()
    };
    let start = Instant::now();
    for year in 0..years {
        points = growth::advance(
            &points,
            std::slice::from_ref(&sp),
            &env,
            &settings,
            year,
            12345,
            &Unmonitored,
        )
        .unwrap();
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{}",
        serde_json::json!({"version":terrain_core::APP_VERSION,"profile":"release","initial_plants":count,"survivors":points.len(),"years":years,"seed":12345,"world_m":extent,"analysis_grid":[129,129],"interaction_m":settings.interaction_m,"seeds_per_parent":0,"threads":rayon::current_num_threads(),"simulation_seconds":seconds,"point_bytes":points.bytes()})
    );
    if let Some(folder) = args.get(2) {
        std::fs::create_dir_all(folder).unwrap();
        for format in [
            ExportFormat::JsonAttributed,
            ExportFormat::CsvAttributed,
            ExportFormat::ExrPoints,
        ] {
            let path = std::path::Path::new(folder).join(format.extension());
            let start = Instant::now();
            terrain_core::plant_export::write(&points, format, &path, &EvalOptions::default()).unwrap();
            println!(
                "{}",
                serde_json::json!({"format":format.key(),"export_seconds":start.elapsed().as_secs_f64(),"bytes":std::fs::metadata(path).unwrap().len()})
            );
        }
    }
}
