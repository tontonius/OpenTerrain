//! Synthetic controls test model trends, not forecasts of botanical populations.
use terrain_field::points::{PlantAttributes, Point, PointSet};
use terrain_field::{Grid, GridSpec};
use terrain_sim::Unmonitored;
use terrain_sim::growth::{self, Environment, Settings, Species};
fn species(name: &str) -> Species {
    Species {
        name: name.into(),
        maximum_height_m: 20.,
        canopy_radius_m: 5.,
        lifespan_yr: 200.,
        growth_rate_m_per_yr: 1.,
        maturity_yr: 20.,
        shade_tolerance: 0.5,
        drought_tolerance: 0.5,
        optimum_temperature_c: 15.,
        temperature_tolerance_c: 12.,
        estimated: true,
        source: String::new(),
    }
}
fn environment(terrain: &Grid) -> Environment<'_> {
    Environment {
        world_size_m: None,
        terrain,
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
    }
}
fn stand(spec: GridSpec, n: usize) -> PointSet {
    let mut p = PointSet::new(spec, "synthetic");
    for y in 0..n {
        for x in 0..n {
            let id = terrain_field::seed::mix64((y * n + x) as u64);
            p.push_with_attributes(
                Point {
                    x_m: 10. + x as f32 * 1.5,
                    y_m: 10. + y as f32 * 1.5,
                    z_m: 0.,
                    rotation_deg: 0.,
                    scale: 1.,
                    species: 0,
                },
                PlantAttributes {
                    stable_id: id,
                    age_yr: Some(0.),
                    height_m: Some(2.),
                    canopy_radius_m: Some(0.5),
                    health: Some(1.),
                    ..Default::default()
                },
            )
            .unwrap();
        }
    }
    p
}
#[test]
fn crowded_even_aged_stand_has_a_biomass_density_trajectory() {
    // For the model's explicitly isometric crowns, r ∝ h and the geometric
    // biomass proxy is h*r², not height alone. Crowded area occupancy gives
    // N ∝ r^-2, hence B ∝ N^-3/2. This is a model-to-geometry check, not a
    // universal empirical exponent. Non-universality and allometry:
    // https://pmc.ncbi.nlm.nih.gov/articles/PMC3043928/
    // A predeclared ±0.75 tolerance accounts for finite edges, stochastic
    // mortality and discrete crown competition; uncrowded and mature plateaus
    // are excluded (mean height 4..16 m; fewer than half the initial plants).
    let terrain = Grid::filled(GridSpec::new(65, 65, [0., 0.], [128., 128.]), 0.);
    let sp = species("synthetic");
    let settings = Settings {
        interaction_m: 10.,
        ..Default::default()
    };
    let mut points = stand(terrain.spec, 64);
    let initial = points.len();
    let mut samples = Vec::new();
    let mut previous = initial;
    for year in 0..65 {
        points = growth::advance(
            &points,
            std::slice::from_ref(&sp),
            &environment(&terrain),
            &settings,
            year,
            7,
            &Unmonitored,
        )
        .unwrap();
        let n = points.len();
        let mean_h = (0..n)
            .map(|i| points.attributes_at(i).unwrap().height_m.unwrap() as f64)
            .sum::<f64>()
            / n.max(1) as f64;
        let biomass = (0..n)
            .map(|i| {
                let a = points.attributes_at(i).unwrap();
                f64::from(a.height_m.unwrap()) * f64::from(a.canopy_radius_m.unwrap()).powi(2)
            })
            .sum::<f64>()
            / n.max(1) as f64;
        if n < initial / 2 && n > 30 && n < previous && (4. ..16.).contains(&mean_h) {
            samples.push(((n as f64 / (128. * 128.)).ln(), biomass.ln()));
        }
        previous = n;
    }
    assert!(
        samples.len() >= 5,
        "enough crowded growing observations: {}",
        samples.len()
    );
    let n = samples.len() as f64;
    let mx = samples.iter().map(|p| p.0).sum::<f64>() / n;
    let my = samples.iter().map(|p| p.1).sum::<f64>() / n;
    let cov = samples.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
    let var = samples.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
    let slope = cov / var;
    println!(
        "crowded biomass-density log slope {slope:.3} from {} observations",
        samples.len()
    );
    assert!((slope + 1.5).abs() <= 0.75, "biomass-density slope {slope}");
}
#[test]
fn stress_responds_to_climate_exposure_and_snow_not_display_elevation() {
    let spec = GridSpec::new(33, 33, [0., 0.], [128., 128.]);
    let terrain = Grid::filled(spec, 0.);
    let high = Grid::filled(spec, 3000.);
    let mut points = PointSet::new(spec, "synthetic");
    points
        .push_with_attributes(
            Point {
                x_m: 64.,
                y_m: 64.,
                z_m: 0.,
                rotation_deg: 0.,
                scale: 1.,
                species: 0,
            },
            PlantAttributes {
                stable_id: 99,
                age_yr: Some(5.),
                height_m: Some(8.),
                canopy_radius_m: Some(2.),
                health: Some(1.),
                ..Default::default()
            },
        )
        .unwrap();
    let sp = species("synthetic");
    let settings = Settings {
        treeline: true,
        ..Default::default()
    };
    let warm = growth::advance(
        &points,
        std::slice::from_ref(&sp),
        &environment(&terrain),
        &settings,
        0,
        1,
        &Unmonitored,
    )
    .unwrap();
    let elevated = growth::advance(
        &points,
        std::slice::from_ref(&sp),
        &environment(&high),
        &settings,
        0,
        1,
        &Unmonitored,
    )
    .unwrap();
    assert_eq!(
        warm.attributes, elevated.attributes,
        "constant physical climate does not invent an altitude cutoff"
    );
    let cold = Grid::filled(spec, 10.);
    let full = Grid::filled(spec, 1.);
    let mut e = environment(&terrain);
    e.growing_season = Some(&cold);
    e.exposure = Some(&full);
    e.snow = Some(&full);
    let stressed = growth::advance(&points, &[sp], &e, &settings, 0, 1, &Unmonitored).unwrap();
    assert!(stressed.attributes_at(0).unwrap().height_m < warm.attributes_at(0).unwrap().height_m);
    assert!(stressed.attributes_at(0).unwrap().health < warm.attributes_at(0).unwrap().health);
}

#[test]
fn burned_ground_recolonizes_and_fast_pioneers_grow_first() {
    // Synthetic traits isolate the expected early-recovery mechanism: faster
    // growth and earlier maturity, rather than an asserted universal species
    // ordering. No seed rain is the negative control. Event-year germination
    // is suppressed; later arrivals can establish without moving survivors.
    let terrain = Grid::filled(GridSpec::new(33, 33, [0., 0.], [128., 128.]), 0.);
    let burn = Grid::filled(terrain.spec, 1.);
    let mut pioneer = species("pioneer");
    pioneer.growth_rate_m_per_yr = 2.;
    pioneer.maturity_yr = 2.;
    let mut late = species("late");
    late.growth_rate_m_per_yr = 0.2;
    late.maturity_yr = 20.;
    let traits = [pioneer, late];
    for seed in [7, 31, 101] {
        let mut points = PointSet::new(terrain.spec, "pioneer");
        points.species.push("late".into());
        let mut env = environment(&terrain);
        env.disturbance = Some(&burn);
        let s = Settings {
            seed_rain: 1.,
            seed_spacing_m: 16.,
            self_thinning: false,
            ..Default::default()
        };
        points = growth::advance(&points, &traits, &env, &s, 0, seed, &Unmonitored).unwrap();
        assert!(points.is_empty(), "event year blocks arrivals");
        let no_seed = growth::advance(
            &points,
            &traits,
            &env,
            &Settings {
                seed_rain: 0.,
                ..s.clone()
            },
            1,
            seed,
            &Unmonitored,
        )
        .unwrap();
        assert!(no_seed.is_empty(), "no arrival cannot recolonize");
        for year in 1..6 {
            points = growth::advance(&points, &traits, &env, &s, year, seed, &Unmonitored).unwrap();
        }
        let mean = |name: &str| {
            let heights: Vec<_> = (0..points.len())
                .filter(|&i| points.species_of(i) == name)
                .map(|i| points.attributes_at(i).unwrap().height_m.unwrap())
                .collect();
            assert!(!heights.is_empty());
            heights.iter().sum::<f32>() / heights.len() as f32
        };
        assert!(
            mean("pioneer") > mean("late"),
            "early recovery follows synthetic growth traits, seed {seed}"
        );
    }
}
