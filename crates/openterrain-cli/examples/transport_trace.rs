//! Field statistics per step of `simulate.transport` (CPU reference) on a
//! 1,800 m cone at 128², for calibrating its parameters.
//!
//! ```bash
//! K=1 KD=0.001 STEPS=100 cargo run --release -p openterrain-cli --example transport_trace
//! ```
use terrain_core::{Grid, GridSpec};
use terrain_sim::erosion::transport::*;

fn pct(v: &[f32], p: f32) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    s[((s.len() - 1) as f32 * p) as usize]
}

fn main() {
    let env = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let n = env("RES", 128.0) as u32;
    let size = 8192.0;
    let spec = GridSpec::new(n, n, [0.0, 0.0], [size, size]);
    let g = Grid::from_fn(spec, |x, y| {
        let r = ((x - size / 2.0).powi(2) + (y - size / 2.0).powi(2)).sqrt();
        ((1.0 - r / 3600.0).max(0.0).powf(1.2) * 1800.0 + (x * 0.01).sin() * 10.0 + (y * 0.013).cos() * 10.0) as f32
    });
    let steps = env("STEPS", 100.0) as u32;
    let s = Settings {
        duration_kyr: steps as f64 * env("DT", 250.0) / 1000.0,
        time_steps: steps,
        rainfall_m_yr: env("RAIN", 1.0),
        erosion: env("K", 1.0),
        deposition: env("KD", 0.001),
        friction: env("FD", 0.06),
        evaporation: env("KE", 0.0005),
        uplift_mm_yr: 0.0,
        repose_deg: 37.0,
        samples_per_cell: env("SPC", 0.5),
        filter: 0.1,
        seed: 1,
        detail_m: 1.0,
    };
    let c = Constants::new(&s, spec).unwrap();
    let f = Fields::default();
    let mut st = initial_state(&c, &g.data);
    let cells = (n * n) as usize;
    let fld = |st: &[f32], k: usize| st[k * cells..(k + 1) * cells].to_vec();
    for step in 0..c.steps {
        slope(&c, &mut st);
        let sums = particles(&c, &st, step);
        resolve(&c, &mut st, &sums);
        erode(&c, &f, &mut st);
        slump(&c, &mut st);
        if [0, 1, 4, 9, 19, 49, 99, 199, 499, 999].contains(&step) || step + 1 == c.steps {
            let speed: Vec<f32> = (0..cells).map(|i| (st[VX * cells + i].powi(2) + st[VY * cells + i].powi(2)).sqrt()).collect();
            let hf = fld(&st, HF);
            let hs = fld(&st, HS);
            let e = fld(&st, E);
            let z = fld(&st, Z);
            let dz: Vec<f32> = z.iter().zip(&g.data).map(|(a, b)| a - b).collect();
            println!(
                "step {:4}: |v| p50 {:7.3} p99 {:7.3} m/s | hf p50 {:8.5} p99 {:8.5} m | hs p99 {:9.2e} | E/step p50 {:8.2e} p99 {:8.2e} m | dz p1 {:8.2} p99 {:8.2} | z {:7.1}..{:7.1}",
                step + 1, pct(&speed, 0.5), pct(&speed, 0.99), pct(&hf, 0.5), pct(&hf, 0.99), pct(&hs, 0.99),
                pct(&e, 0.5), pct(&e, 0.99), pct(&dz, 0.01), pct(&dz, 0.99), pct(&z, 0.0), pct(&z, 1.0)
            );
        }
    }
}
