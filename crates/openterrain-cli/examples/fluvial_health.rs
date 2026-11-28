//! Health check for the drainage network of `simulate.fluvial` (CPU
//! reference) on the canyonlands sample at 513²: lake pits at routing time,
//! the share of rain that reaches the edges, drained areas and mean height.
//!
//! ```bash
//! UPLIFT=0 K=6 cargo run --release -p openterrain-cli --example fluvial_health
//! ```
//!
//! Knobs (env): DUR, STEPS, K (erosion), AC (channel area), UPLIFT, CREEP,
//! TALUS, STRATA, FILLS (fill passes per step).

use std::path::Path;
use terrain_core::{EvalOptions, GridSpec, Project, evaluate_node};
use terrain_sim::erosion::fluvial::*;
fn pct(v: &[f32], p: f32) -> f32 { let mut s = v.to_vec(); s.sort_by(f32::total_cmp); s[((s.len() - 1) as f32 * p) as usize] }
fn main() {
    let reg = terrain_nodes::registry();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/samples/canyonlands.jlterrain");
    let (p, _) = Project::load(&path, &reg).unwrap();
    let spec = GridSpec::full_world(&p.world, 513).unwrap();
    let h0 = evaluate_node(&p.graph, &reg, &p.world, spec, "n_0003", &EvalOptions::default()).unwrap()["out"].grid().data.clone();
    let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let s = Settings { duration_kyr: env("DUR", 1000.0), time_steps: env("STEPS", 1000.0) as u32, erosion: env("K", 6.0), flow_concentration: 2.0, channel_area_m2: env("AC", 2.0e3), uplift_mm_yr: env("UPLIFT", 0.8), creep_m2_yr: env("CREEP", 0.002),
        talus_soft_deg: env("TALUS", 40.0), talus_hard_deg: 80.0, strata: env("STRATA", 0.9), layer_thickness_m: 40.0, hard_fraction: 0.45, tilt_deg: 0.6, tilt_azimuth_deg: 0.0, seed: 1, detail_m: 16.0 };
    let c = Constants::new(&s, spec).unwrap();
    let f = Fields::default();
    let mut h = h0.clone();
    let mut water = initial_surface(&c, &h);
    for _ in 0..c.warmup { water = fill(&c, &h, &water); }
    let mut area = vec![c.dx * c.dy; h.len()];
    let w = weights(&c, &water);
    for _ in 0..c.warmup { area = accumulate(&c, &water, &w, &area); }
    let report = |step: u32, h: &[f32], water: &[f32], area: &[f32]| {
        let lakes = water.iter().zip(h).filter(|(w, h)| **w - **h > 0.01).count();
        let ws = weights(&c, water);
        let pits = ws.iter().filter(|&&v| v <= 0.0).count();
        println!("step {step:4}: area p99 {:10.0} max {:12.0} m²  lake cells {lakes:6}  pits on w {pits:5}  mean h {:7.1}",
            pct(area, 0.99), pct(area, 1.0), h.iter().sum::<f32>() / h.len() as f32);
    };
    report(0, &h, &water, &area);
    let n = c.width as usize;
    for step in 1..=c.steps {
        for _ in 0..std::env::var("FILLS").ok().and_then(|v| v.parse().ok()).unwrap_or(FILL_PASSES) {
            water = fill(&c, &h, &water);
        }
        let w = weights(&c, &water);
        if [1, 8, 32, 128, 400, c.steps].contains(&step) {
            // Pits at routing time (interior cells with no lower neighbour on the surface).
            let pits: Vec<usize> = (0..h.len()).filter(|&i| { let (x, y) = (i % n, i / n); x > 0 && y > 0 && x + 1 < n && y + 1 < n && w[i] <= 0.0 }).collect();
            let lake_pits = pits.iter().filter(|&&i| water[i] > h[i]).count();
            // Water reaching the edges, as a share of all rain.
            let mut outflow = 0.0f64;
            for (i, a) in area.iter().enumerate() { let (x, y) = (i % n, i / n); if x == 0 || y == 0 || x + 1 == n || y + 1 == n { outflow += *a as f64; } }
            let rain = (h.len() as f64) * (c.dx * c.dy) as f64;
            println!("step {step:4}: pits at routing {:5} (in lakes {lake_pits:5})  edge inflow {:5.1}% of rain  area p99 {:9.0} max {:10.0}  mean h {:6.1}",
                pits.len(), outflow / rain * 100.0, pct(&area, 0.99), pct(&area, 1.0), h.iter().sum::<f32>() / h.len() as f32);
        }
        for _ in 0..FLOW_PASSES { area = accumulate(&c, &water, &w, &area); }
        let next = erode(&c, &f, &h, &area, &water);
        water = carry_surface(&c, &f, &h, &next, &water);
        h = next;
    }
}
