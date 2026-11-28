use terrain_field::{Grid, GridSpec};
use terrain_sim::disturbance::{self, Cause, Inputs, Settings};
use terrain_sim::{Monitor, Unmonitored};
fn terrain() -> Grid {
    Grid::from_fn(GridSpec::new(33, 33, [0., 0.], [320., 320.]), |x, _| {
        (400. - x) as f32
    })
}
fn settings(cause: Cause) -> Settings {
    Settings {
        cause,
        steps: 8,
        runout_m: 100.,
        strength: 1.,
        wind_to_deg: 90.,
        wind_strength: 0.,
        slope_threshold_deg: 30.,
        duration: 24.,
        event_year: 5,
        observation_year: 10,
    }
}
#[test]
fn each_disturbance_requires_its_cause_and_respects_timing() {
    let terrain = terrain();
    let zero = Grid::filled(terrain.spec, 0.);
    let full = Grid::filled(terrain.spec, 1.);
    let mut trigger = zero.clone();
    trigger.data[16 * 33 + 16] = 1.;
    let mut input = Inputs {
        terrain: &terrain,
        trigger: None,
        fuel: None,
        moisture: None,
        snow: None,
        depth: None,
        allowed: None,
    };
    for cause in [
        Cause::Fire,
        Cause::Flood,
        Cause::Avalanche,
        Cause::Landslide,
        Cause::Grazing,
    ] {
        assert!(
            disturbance::solve(&input, &settings(cause), 1, &Unmonitored)
                .unwrap()
                .severity
                .data
                .iter()
                .all(|v| *v == 0.)
        );
    }
    input.trigger = Some(&trigger);
    input.fuel = Some(&full);
    let fire = disturbance::solve(&input, &settings(Cause::Fire), 1, &Unmonitored).unwrap();
    assert!(fire.severity.data.iter().filter(|v| **v > 0.).count() > 1);
    assert_eq!(fire.time_since.data[16 * 33 + 16], 5.);
    input.moisture = Some(&full);
    assert!(
        disturbance::solve(&input, &settings(Cause::Fire), 1, &Unmonitored)
            .unwrap()
            .severity
            .data
            .iter()
            .all(|v| *v == 0.)
    );
    input.moisture = None;
    input.snow = Some(&full);
    let avalanche = disturbance::solve(&input, &settings(Cause::Avalanche), 1, &Unmonitored).unwrap();
    assert!(avalanche.severity.data[16 * 33 + 17] > 0.);
    assert_eq!(avalanche.severity.data[16 * 33 + 15], 0.);
    input.moisture = Some(&full);
    let slide = disturbance::solve(&input, &settings(Cause::Landslide), 1, &Unmonitored).unwrap();
    assert!(slide.severity.data[16 * 33 + 17] > 0.);
    input.depth = Some(&full);
    let flood = disturbance::solve(&input, &settings(Cause::Flood), 1, &Unmonitored).unwrap();
    assert!(flood.severity.data.iter().all(|v| *v == 0.5));
    let mut future = settings(Cause::Flood);
    future.observation_year = 4;
    assert!(
        disturbance::solve(&input, &future, 1, &Unmonitored)
            .unwrap()
            .severity
            .data
            .iter()
            .all(|v| *v == 0.)
    );
    input.allowed = Some(&zero);
    assert!(
        disturbance::solve(&input, &settings(Cause::Grazing), 1, &Unmonitored)
            .unwrap()
            .severity
            .data
            .iter()
            .all(|v| *v == 0.)
    );
}
struct Cancel;
impl Monitor for Cancel {
    fn is_cancelled(&self) -> bool {
        true
    }
}
#[test]
fn guards_cancellation_and_repeatability() {
    let terrain = terrain();
    let input = Inputs {
        terrain: &terrain,
        trigger: None,
        fuel: None,
        moisture: None,
        snow: None,
        depth: None,
        allowed: None,
    };
    let s = settings(Cause::Fire);
    assert!(disturbance::solve(&input, &s, 4, &Cancel).is_err());
    let mut excess = settings(Cause::Fire);
    excess.steps = 257;
    assert!(disturbance::solve(&input, &excess, 4, &Unmonitored).is_err());
    assert_eq!(
        disturbance::solve(&input, &s, 4, &Unmonitored).unwrap().severity,
        disturbance::solve(&input, &s, 4, &Unmonitored).unwrap().severity
    );
}

#[test]
fn fire_wind_uphill_bias_wetness_and_barriers_have_controls() {
    let spec = GridSpec::new(9, 9, [0., 0.], [80., 80.]);
    let flat = Grid::filled(spec, 0.);
    let uphill = Grid::from_fn(spec, |x, _| x as f32);
    let fuel = Grid::filled(spec, 1.);
    let wet = Grid::filled(spec, 0.9);
    let mut trigger = Grid::filled(spec, 0.);
    trigger.data[4 * 9 + 4] = 1.;
    let barrier = Grid::from_fn(spec, |x, _| if x > 40. { 0. } else { 1. });
    let mut input = Inputs {
        terrain: &flat,
        trigger: Some(&trigger),
        fuel: Some(&fuel),
        moisture: None,
        snow: None,
        depth: None,
        allowed: None,
    };
    let mut s = settings(Cause::Fire);
    s.steps = 1;
    s.wind_strength = 1.;
    // Aggregate over independent streams, not one lucky stochastic footprint.
    let mass = |input: &Inputs, s: &Settings| -> (f32, f32) {
        let mut sum = (0., 0.);
        for seed in 0..128 {
            let out = disturbance::solve(input, s, seed, &Unmonitored).unwrap();
            sum.0 += out.severity.data[4 * 9 + 3];
            sum.1 += out.severity.data[4 * 9 + 5];
        }
        sum
    };
    let east = mass(&input, &s);
    assert!(east.1 > east.0, "downwind spread {east:?}");
    s.wind_to_deg = 270.;
    let west = mass(&input, &s);
    assert!(west.0 > west.1);
    s.wind_strength = 0.;
    input.terrain = &uphill;
    let rising = mass(&input, &s);
    assert!(rising.1 > rising.0, "fire favours uphill {rising:?}");
    input.moisture = Some(&wet);
    let out = disturbance::solve(&input, &s, 1, &Unmonitored).unwrap();
    assert!(out.severity.data.iter().all(|v| *v == 0.));
    input.moisture = None;
    input.allowed = Some(&barrier);
    s.steps = 8;
    let out = disturbance::solve(&input, &s, 1, &Unmonitored).unwrap();
    for y in 0..9 {
        for x in 5..9 {
            assert_eq!(out.severity.get(x, y), 0.);
        }
    }
    assert!(out.severity.sample_bilinear_m(45.1, 40.) > 0.);
    assert_eq!(
        out.event_year.sample_nearest_m(45.1, 40.),
        5.,
        "interpolated edge damage keeps the authored date, including on a finer downstream grid"
    );
}
