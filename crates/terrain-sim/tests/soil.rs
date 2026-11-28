use terrain_field::{Grid, GridSpec};
use terrain_sim::soil::{self, Inputs, Settings};
use terrain_sim::{Monitor, SimError, Unmonitored};

fn grid(f: impl Fn(usize, usize) -> f32) -> Grid {
    let spec = GridSpec::new(33, 33, [0.0, 0.0], [320.0, 320.0]);
    Grid {
        spec,
        data: (0..33)
            .flat_map(|y| (0..33).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect(),
    }
}

#[test]
fn ridge_valley_and_flat_are_bounded_and_stable() {
    let flat = grid(|_, _| 100.0);
    let a = soil::solve(&flat, &Inputs::default(), &Settings::default(), &Unmonitored).unwrap();
    assert!(
        a.depth_m
            .data
            .iter()
            .all(|v| (*v - a.depth_m.data[0]).abs() < 1e-6)
    );
    let ridge = grid(|x, _| 200.0 - (x as f32 - 16.0).abs() * 5.0);
    let valley = grid(|x, _| 100.0 + (x as f32 - 16.0).abs() * 5.0);
    let r = soil::solve(&ridge, &Inputs::default(), &Settings::default(), &Unmonitored).unwrap();
    let v = soil::solve(&valley, &Inputs::default(), &Settings::default(), &Unmonitored).unwrap();
    let centre = 16 * 33 + 16;
    assert!(v.depth_m.data[centre] > r.depth_m.data[centre]);
    for o in [&a, &r, &v] {
        assert!(o.depth_m.data.iter().all(|&d| (0.05..=2.0).contains(&d)));
        for g in [&o.moisture, &o.fertility, &o.bare_rock, &o.scree] {
            assert!(g.data.iter().all(|&v| (0.0..=1.0).contains(&v)));
        }
    }
}

#[test]
fn connected_inputs_respond_independently_and_skip_routing() {
    let terrain = grid(|x, _| x as f32);
    let base = soil::solve(&terrain, &Inputs::default(), &Settings::default(), &Unmonitored).unwrap();
    let high = Grid::filled(terrain.spec, 1.0);
    let low = Grid::filled(terrain.spec, 0.0);
    let dry = soil::solve(
        &terrain,
        &Inputs {
            precipitation: Some(&low),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings::default(),
        &Unmonitored,
    )
    .unwrap();
    assert!(dry.moisture.data.iter().all(|&v| v == 0.0));
    assert!(dry.depth_m.data[100] > base.depth_m.data[100]);
    let hard = soil::solve(
        &terrain,
        &Inputs {
            hardness: Some(&high),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings::default(),
        &Unmonitored,
    )
    .unwrap();
    assert!(hard.depth_m.data[100] < dry.depth_m.data[100]);
    let deposit = soil::solve(
        &terrain,
        &Inputs {
            deposition: Some(&high),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings::default(),
        &Unmonitored,
    )
    .unwrap();
    assert!(deposit.depth_m.data[100] > dry.depth_m.data[100]);
    let wet = soil::solve(
        &terrain,
        &Inputs {
            wetness: Some(&high),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings::default(),
        &Unmonitored,
    )
    .unwrap();
    assert!(wet.moisture.data[100] > dry.moisture.data[100]);
    let hot = soil::solve(
        &terrain,
        &Inputs {
            heat_load: Some(&high),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings {
            heat_strength: 1.0,
            ..Settings::default()
        },
        &Unmonitored,
    )
    .unwrap();
    let cool = soil::solve(
        &terrain,
        &Inputs {
            heat_load: Some(&low),
            flow: Some(&high),
            ..Inputs::default()
        },
        &Settings {
            heat_strength: 1.0,
            ..Settings::default()
        },
        &Unmonitored,
    )
    .unwrap();
    assert!(cool.moisture.data[100] > hot.moisture.data[100]);
}

struct Cancel;
impl Monitor for Cancel {
    fn is_cancelled(&self) -> bool {
        true
    }
}

#[test]
fn rejects_bad_inputs_and_cancellation() {
    let terrain = grid(|_, _| 0.0);
    assert!(matches!(
        soil::solve(&terrain, &Inputs::default(), &Settings::default(), &Cancel),
        Err(SimError::Cancelled)
    ));
    let bad = Grid::filled(terrain.spec, f32::NAN);
    assert!(matches!(
        soil::solve(
            &terrain,
            &Inputs {
                precipitation: Some(&bad),
                ..Inputs::default()
            },
            &Settings::default(),
            &Unmonitored
        ),
        Err(SimError::Invalid(_))
    ));
}

use std::sync::Mutex;

#[derive(Default)]
struct Progress(Mutex<Vec<f32>>);
impl Monitor for Progress {
    fn report(&self, fraction: f32) {
        self.0.lock().unwrap().push(fraction);
    }
}

#[test]
fn routed_progress_is_monotonic_and_finishes() {
    let terrain = grid(|x, y| (x * x + y) as f32);
    let progress = Progress::default();
    soil::solve(&terrain, &Inputs::default(), &Settings::default(), &progress).unwrap();
    let reports = progress.0.lock().unwrap();
    assert!(reports.windows(2).all(|pair| pair[0] <= pair[1]), "{reports:?}");
    assert_eq!(reports.last(), Some(&1.0));
}
