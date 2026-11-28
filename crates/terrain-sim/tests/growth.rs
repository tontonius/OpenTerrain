use terrain_field::points::{PlantAttributes, Point, PointSet};
use terrain_field::{Grid, GridSpec};
use terrain_sim::growth::{self, Environment, Settings, Species};
use terrain_sim::{Monitor, Unmonitored};

fn species() -> Species {
    Species {
        name: "synthetic".into(),
        maximum_height_m: 20.,
        canopy_radius_m: 5.,
        lifespan_yr: 100.,
        growth_rate_m_per_yr: 1.,
        maturity_yr: 5.,
        shade_tolerance: 0.,
        drought_tolerance: 0.,
        optimum_temperature_c: 15.,
        temperature_tolerance_c: 10.,
        source: String::new(),
        estimated: true,
    }
}
fn terrain() -> Grid {
    Grid::filled(GridSpec::new(65, 65, [0., 0.], [128., 128.]), 10.)
}
fn env(h: &Grid) -> Environment<'_> {
    Environment {
        world_size_m: None,
        terrain: h,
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
fn points(spec: GridSpec) -> PointSet {
    let mut p = PointSet::new(spec, "synthetic");
    p.push_with_attributes(
        Point {
            x_m: 64.,
            y_m: 64.,
            z_m: 10.,
            rotation_deg: 0.,
            scale: 1.,
            species: 0,
        },
        PlantAttributes {
            stable_id: u64::MAX - 100,
            age_yr: Some(10.),
            height_m: Some(10.),
            canopy_radius_m: Some(4.),
            health: Some(1.),
            ..Default::default()
        },
    )
    .unwrap();
    p
}
#[test]
fn annual_growth_is_bounded_and_missing_traits_are_explicit() {
    let h = terrain();
    let p = points(h.spec);
    let sp = species();
    let out = growth::advance(
        &p,
        std::slice::from_ref(&sp),
        &env(&h),
        &Settings::default(),
        0,
        3,
        &Unmonitored,
    )
    .unwrap();
    let a = out.attributes_at(0).unwrap();
    assert_eq!(a.age_yr, Some(11.));
    assert!(a.height_m.unwrap() > 10. && a.height_m.unwrap() <= 20.);
    assert_eq!(a.stable_id, u64::MAX - 100);
    assert!(
        growth::advance(&p, &[], &env(&h), &Settings::default(), 0, 3, &Unmonitored)
            .unwrap_err()
            .to_string()
            .contains("missing")
    );
    let mut invalid = sp;
    invalid.maximum_height_m = 0.;
    assert!(invalid.validate().is_err());
    let mut legacy = PointSet::new(h.spec, "synthetic");
    legacy.push(p.get(0));
    assert!(
        growth::initialize(
            &legacy,
            &[species()],
            &Settings {
                initialize_legacy: false,
                ..Default::default()
            }
        )
        .is_err()
    );
}
#[test]
fn competition_moisture_shade_and_age_have_isolated_controls() {
    let h = terrain();
    let mut p = points(h.spec);
    p.push_with_attributes(
        Point {
            x_m: 64.1,
            ..p.get(0)
        },
        PlantAttributes {
            stable_id: 42,
            height_m: Some(1.),
            canopy_radius_m: Some(0.5),
            ..*p.attributes_at(0).unwrap()
        },
    )
    .unwrap();
    let dry = Grid::filled(h.spec, 0.);
    let wet = env(&h);
    let mut arid = env(&h);
    arid.moisture = Some(&dry);
    // Disable cohort exclusion here to isolate the optical shade response.
    let s = Settings {
        self_thinning: false,
        ..Default::default()
    };
    let sp = species();
    let out = growth::advance(&p, std::slice::from_ref(&sp), &wet, &s, 0, 3, &Unmonitored).unwrap();
    let short = (0..out.len()).find(|&i| out.stable_id_at(i) == 42).unwrap();
    let low = out.attributes_at(short).unwrap();
    assert!(low.health.unwrap() < 0.9, "short crown is shaded");
    let arid = growth::advance(
        &points(h.spec),
        std::slice::from_ref(&sp),
        &arid,
        &s,
        0,
        3,
        &Unmonitored,
    )
    .unwrap();
    let isolated = growth::advance(
        &points(h.spec),
        std::slice::from_ref(&sp),
        &wet,
        &s,
        0,
        3,
        &Unmonitored,
    )
    .unwrap();
    assert!(arid.attributes_at(0).unwrap().height_m < isolated.attributes_at(0).unwrap().height_m);
    let mut old = p.clone();
    old.attributes.as_mut().unwrap()[0].as_mut().unwrap().age_yr = Some(sp.lifespan_yr - 1.);
    let old = growth::advance(&old, &[sp], &wet, &s, 0, 3, &Unmonitored).unwrap();
    assert!(!(0..old.len()).any(|i| old.stable_id_at(i) == u64::MAX - 100));
}
#[test]
fn recruitment_respects_cutoff_wind_maturity_and_barriers() {
    let h = terrain();
    let p = points(h.spec);
    let sp = species();
    let s = Settings {
        seeds_per_parent: 16,
        dispersal_m: 12.,
        wind_strength: 1.,
        wind_to_deg: 90.,
        ..Default::default()
    };
    let out = growth::advance(&p, std::slice::from_ref(&sp), &env(&h), &s, 0, 5, &Unmonitored).unwrap();
    assert!(out.len() > 1);
    for i in 0..out.len() {
        if out.stable_id_at(i) == p.stable_id_at(0) {
            continue;
        }
        let q = out.get(i);
        assert!(q.x_m >= 64. && q.x_m <= 76.);
        assert_eq!(q.y_m, 64.);
    }
    let reverse = growth::advance(
        &p,
        std::slice::from_ref(&sp),
        &env(&h),
        &Settings {
            wind_to_deg: 270.,
            ..s.clone()
        },
        0,
        5,
        &Unmonitored,
    )
    .unwrap();
    assert!(reverse.iter().all(|q| q.x_m <= 64.001));
    let blocked = Grid::filled(h.spec, 0.);
    let mut e = env(&h);
    e.seed_area = Some(&blocked);
    assert_eq!(
        growth::advance(&p, std::slice::from_ref(&sp), &e, &s, 0, 5, &Unmonitored)
            .unwrap()
            .len(),
        1
    );
    let mut immature = sp;
    immature.maturity_yr = 20.;
    assert_eq!(
        growth::advance(&p, &[immature], &env(&h), &s, 0, 5, &Unmonitored)
            .unwrap()
            .len(),
        1
    );
}
#[test]
fn canopy_footprints_age_bins_and_shared_optics() {
    let h = terrain();
    let p = points(h.spec);
    let c = growth::canopy(&p, h.spec, 5., &Unmonitored).unwrap();
    let i = 32 * 65 + 32;
    assert_eq!(c.height.data[i], 10.);
    assert_eq!(c.age.data[i], 2.);
    assert_eq!(c.light.data[i], growth::crown_light(1.));
    assert_eq!(c.cover.data[i], 1. - c.light.data[i]);
    assert_eq!(c.light.data[0], 1.);
    assert!(growth::canopy(&p, h.spec, 1., &Unmonitored).is_err());
    let mut overlap = p.clone();
    overlap
        .push_with_attributes(
            p.get(0),
            PlantAttributes {
                stable_id: 3,
                height_m: Some(15.),
                age_yr: Some(80.),
                ..*p.attributes_at(0).unwrap()
            },
        )
        .unwrap();
    let c = growth::canopy(&overlap, h.spec, 5., &Unmonitored).unwrap();
    assert_eq!(c.height.data[i], 15.);
    assert_eq!(c.age.data[i], 4.);
    assert_eq!(c.light.data[i], growth::crown_light(2.));
}
#[test]
fn treeline_is_climate_driven_and_disturbances_require_events() {
    let h = terrain();
    let p = points(h.spec);
    let sp = species();
    let s = Settings {
        treeline: true,
        ..Default::default()
    };
    let low = Grid::filled(h.spec, 10.);
    let mut cold = env(&h);
    cold.growing_season = Some(&low);
    let stunted = growth::advance(&p, std::slice::from_ref(&sp), &cold, &s, 0, 3, &Unmonitored).unwrap();
    assert!(stunted.attributes_at(0).unwrap().height_m.unwrap() < 10.);
    let burn = Grid::filled(h.spec, 1.);
    let mut e = env(&h);
    e.disturbance = Some(&burn);
    assert!(
        growth::advance(&p, std::slice::from_ref(&sp), &e, &s, 0, 3, &Unmonitored)
            .unwrap()
            .is_empty()
    );
    assert!(
        !growth::advance(&p, std::slice::from_ref(&sp), &e, &s, 1, 3, &Unmonitored)
            .unwrap()
            .is_empty()
    );
    let mut e = env(&h);
    e.grazing = Some(&burn);
    let grazed = growth::advance(
        &p,
        &[sp],
        &e,
        &Settings {
            grazing_duration: 1,
            ..s
        },
        0,
        3,
        &Unmonitored,
    )
    .unwrap();
    assert!(grazed.attributes_at(0).unwrap().health.unwrap() < 1.);
}

#[test]
fn connected_event_date_and_grazing_recovery_are_authoritative() {
    let h = terrain();
    let p = points(h.spec);
    let sp = species();
    let full = Grid::filled(h.spec, 1.);
    let date = Grid::filled(h.spec, 3.);
    let mut e = env(&h);
    e.disturbance = Some(&full);
    e.disturbance_year = Some(&date);
    assert!(
        !growth::advance(
            &p,
            std::slice::from_ref(&sp),
            &e,
            &Settings::default(),
            0,
            1,
            &Unmonitored
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        growth::advance(
            &p,
            std::slice::from_ref(&sp),
            &e,
            &Settings::default(),
            3,
            1,
            &Unmonitored
        )
        .unwrap()
        .is_empty()
    );
    let mut e = env(&h);
    e.grazing = Some(&full);
    let s = Settings {
        grazing_duration: 1,
        ..Default::default()
    };
    let grazed = growth::advance(&p, std::slice::from_ref(&sp), &e, &s, 0, 1, &Unmonitored).unwrap();
    let recovered = growth::advance(&grazed, &[sp], &e, &s, 1, 1, &Unmonitored).unwrap();
    assert!(recovered.attributes_at(0).unwrap().health > grazed.attributes_at(0).unwrap().health);
}
struct Cancel;
impl Monitor for Cancel {
    fn is_cancelled(&self) -> bool {
        true
    }
}
#[test]
fn cancellation_limits_and_repeatability() {
    let h = terrain();
    let p = points(h.spec);
    let sp = species();
    let s = Settings::default();
    assert!(growth::advance(&p, std::slice::from_ref(&sp), &env(&h), &s, 0, 1, &Cancel).is_err());
    assert!(
        growth::advance(
            &p,
            std::slice::from_ref(&sp),
            &env(&h),
            &Settings {
                max_plants: 0,
                ..s.clone()
            },
            0,
            1,
            &Unmonitored
        )
        .is_err()
    );
    assert_eq!(
        growth::advance(&p, std::slice::from_ref(&sp), &env(&h), &s, 0, 1, &Unmonitored).unwrap(),
        growth::advance(&p, &[sp], &env(&h), &s, 0, 1, &Unmonitored).unwrap()
    );
}
