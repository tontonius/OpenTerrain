//! Sediments: adds exactly the material poured, never lowers the terrain,
//! settles at the resting angle, follows its mask, and is deterministic.

use std::collections::BTreeMap;
use std::sync::Arc;

use terrain_core::{EvalContext, Grid, GridSpec, NodeKind, Outputs, ParamValue, Value, World};
use terrain_nodes::erosion::Sediments;

fn world() -> World {
    World {
        size_m: [1024.0, 1024.0],
        ..World::default()
    }
}

fn spec(res: u32) -> GridSpec {
    GridSpec::full_world(&world(), res).unwrap()
}

/// A steep-sided plateau on a flat plain: cliffs above the resting angle.
fn plateau(res: u32) -> Grid {
    Grid::from_fn(spec(res), |x, y| {
        let r = ((x - 512.0).powi(2) + (y - 512.0).powi(2)).sqrt();
        (100.0 + 150.0 * (1.0 - ((r - 200.0) / 40.0).clamp(0.0, 1.0))) as f32
    })
}

fn run(grid: &Grid, params: &[(&str, ParamValue)], mask: Option<Grid>) -> Outputs {
    let world = world();
    let params = params.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    let mut inputs = BTreeMap::from([("in".into(), Value::Heightfield(Arc::new(grid.clone())))]);
    if let Some(m) = mask {
        inputs.insert("mask".into(), Value::Mask(Arc::new(m)));
    }
    let node = Sediments::default();
    node.evaluate(&EvalContext::new(&world, grid.spec, 7, "sediments", node.schema(), &params, inputs))
        .unwrap()
}

fn sum(g: &Grid) -> f64 {
    g.data.iter().map(|v| *v as f64).sum()
}

#[test]
fn adds_the_amount_poured_and_never_lowers_the_terrain() {
    let g = plateau(65);
    let out = run(&g, &[("amount_m", ParamValue::Float(10.0))], None);
    let h = out["height"].grid();
    let added = (sum(h) - sum(&g)) / g.data.len() as f64;
    assert!((added - 10.0).abs() < 0.01, "added {added} m on average");
    assert!(h.data.iter().zip(&g.data).all(|(a, b)| a >= b));
}

#[test]
fn sediment_runs_off_cliffs_into_aprons_at_their_feet() {
    let g = plateau(65);
    let out = run(&g, &[("amount_m", ParamValue::Float(10.0)), ("grain", ParamValue::Text("classic".into()))], None);
    let h = out["height"].grid();
    let at = |x: f64, y: f64| {
        let s = g.spec;
        let i = ((x / 1024.0) * (s.width - 1) as f64).round() as usize;
        let j = ((y / 1024.0) * (s.height - 1) as f64).round() as usize;
        j * s.width as usize + i
    };
    // Cliff foot (r ≈ 248 m) gets far more than the far plain or the top.
    let foot = h.data[at(512.0 + 256.0, 512.0)] - g.data[at(512.0 + 256.0, 512.0)];
    let plain = h.data[at(1000.0, 1000.0)] - g.data[at(1000.0, 1000.0)];
    let top = h.data[at(512.0, 512.0)] - g.data[at(512.0, 512.0)];
    assert!(foot > 1.5 * plain && foot > 1.5 * top, "foot {foot}, plain {plain}, top {top}");
}

#[test]
fn loose_material_settles_at_or_below_its_resting_angle() {
    let g = plateau(65);
    let out = run(
        &g,
        &[("amount_m", ParamValue::Float(20.0)), ("angle_deg", ParamValue::Float(30.0)), ("grain", ParamValue::Text("classic".into()))],
        None,
    );
    let h = out["height"].grid();
    let dx = g.spec.cell_size_m()[0] as f32;
    let tan = 30f32.to_radians().tan();
    let w = g.spec.width as usize;
    // Where the step down is all loose material (the bed is flat there),
    // the surface stands within a little of the resting slope.
    let mut worst = 0.0f32;
    for (i, pair) in h.data.windows(2).enumerate() {
        if (i + 1) % w == 0 || (g.data[i] - g.data[i + 1]).abs() > 1e-3 {
            continue;
        }
        worst = worst.max((pair[0] - pair[1]).abs() / dx - tan);
    }
    assert!(worst < 0.15, "loose slope exceeds the resting slope by {worst}");
}

#[test]
fn the_mask_decides_where_it_falls() {
    let g = Grid::from_fn(spec(33), |_, _| 50.0);
    let mask = Grid::from_fn(spec(33), |x, _| if x < 512.0 { 1.0 } else { 0.0 });
    let out = run(&g, &[("amount_m", ParamValue::Float(4.0)), ("grain", ParamValue::Text("classic".into()))], Some(mask));
    let h = out["height"].grid();
    assert!(h.data[2 * 33 + 2] > 53.0);
    assert!(h.data[2 * 33 + 30] < 50.01);
}

#[test]
fn every_grain_is_deterministic_across_thread_counts() {
    let g = plateau(33);
    for grain in ["fine", "bulky", "classic"] {
        let params = [("grain", ParamValue::Text(grain.into())), ("grainy", ParamValue::Bool(true))];
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| run(&g, &params, None));
        let many = run(&g, &params, None);
        for port in ["height", "sediment"] {
            let bits = |o: &Outputs| o[port].grid().data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&one), bits(&many), "{grain} {port}");
            assert!(one[port].grid().data.iter().all(|v| v.is_finite()));
        }
        let m = one["sediment"].grid();
        assert!(m.data.iter().all(|v| (0.0..=1.0).contains(v)));
    }
}

/// Above 1025 samples the material settles on a coarser grid, then is scaled
/// up and settled again: it still adds about the amount poured.
#[test]
fn coarse_to_fine_keeps_the_amount() {
    let g = plateau(1100);
    let out = run(&g, &[("amount_m", ParamValue::Float(10.0))], None);
    let h = out["height"].grid();
    let added = (sum(h) - sum(&g)) / g.data.len() as f64;
    assert!((added - 10.0).abs() < 0.1, "added {added} m on average");
    assert!(h.data.iter().zip(&g.data).all(|(a, b)| a >= b));
}
