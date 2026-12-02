//! Multi-scale erosion on a real device: deterministic, and close to the CPU
//! reference over a short run.

use std::sync::Arc;

use terrain_core::{EvalOptions, Gpu, GridSpec, ParamValue, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn project(duration: f64) -> (Project, String) {
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "simulate.multiscale", [0.0, 0.0]).unwrap();
    let src = p.graph.add_node(&reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    p.graph.set_param(&reg, &src, "style", ParamValue::Text("classic".into())).unwrap();
    p.graph.connect(&reg, &src, "out", &id, "in").unwrap();
    p.graph.set_param(&reg, &id, "duration", ParamValue::Float(duration)).unwrap();
    // Coarse cells keep the CPU reference quick.
    let cell = p.world.size_m[0] / 128.0;
    p.graph.set_param(&reg, &id, "detail_m", ParamValue::Float(cell)).unwrap();
    p.graph.set_param(&reg, &id, "erosion_scale_m", ParamValue::Float(cell * 32.0)).unwrap();
    (p, id)
}

fn output(p: &Project, id: &str, gpu: Option<&Gpu>, port: &str) -> Vec<f32> {
    let reg = terrain_nodes::registry();
    let spec = GridSpec::full_world(&p.world, 129).unwrap();
    let out = evaluate_node(&p.graph, &reg, &p.world, spec, id, &EvalOptions { gpu, ..Default::default() }).unwrap();
    out[port].grid().data.clone()
}

#[test]
fn gpu_runs_are_bit_identical_and_match_the_cpu() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let (p, id) = project(0.1);
    let a = output(&p, &id, Some(&gpu), "height");
    assert_eq!(gpu.stats().fallbacks, 0, "{:?}", gpu.stats().last_error);
    let b = output(&p, &id, Some(&gpu), "height");
    assert_eq!(a, b, "no atomics or races: runs are identical");
    let cpu = output(&p, &id, None, "height");
    let base = output(&project(0.0).0, &id, None, "height");
    let changed = cpu.iter().zip(&base).filter(|(x, y)| (*x - *y).abs() > 0.01).count();
    let range = cpu.iter().copied().fold(f32::MIN, f32::max) - cpu.iter().copied().fold(f32::MAX, f32::min);
    let off = cpu.iter().zip(&a).filter(|(x, y)| (*x - *y).abs() > 1e-3 * range).count();
    let share = off as f32 / cpu.len() as f32;
    let worst = cpu.iter().zip(&a).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("changed {changed}, off by >0.1% of range: {:.3}%, worst {worst} m of {range}", share * 100.0);
    assert!(changed > 1000, "erosion should change the terrain");
    // No randomness: only last-bit differences in pow/sqrt, which a few
    // thousand passes don't amplify.
    assert!(worst < 1e-3 * range, "{worst}");
    for port in ["flow", "wear", "deposition"] {
        let (c, g) = (output(&p, &id, None, port), output(&p, &id, Some(&gpu), port));
        let off = c.iter().zip(&g).filter(|(x, y)| (*x - *y).abs() > 0.05).count();
        println!("{port}: {off} samples off by > 0.05");
        assert!((off as f32) < 0.03 * c.len() as f32, "{port}: {off}");
    }
}

/// Gully depth reaches the kernel: the GPU matches the CPU with it set, and
/// the result differs from Gully depth 1.
#[test]
fn gully_depth_matches_the_cpu() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let reg = terrain_nodes::registry();
    let (mut p, id) = project(0.1);
    p.graph.set_param(&reg, &id, "gully_depth", ParamValue::Float(0.3)).unwrap();
    let gpu_out = output(&p, &id, Some(&gpu), "height");
    assert_eq!(gpu.stats().fallbacks, 0, "{:?}", gpu.stats().last_error);
    let cpu = output(&p, &id, None, "height");
    let range = cpu.iter().copied().fold(f32::MIN, f32::max) - cpu.iter().copied().fold(f32::MAX, f32::min);
    let worst = cpu.iter().zip(&gpu_out).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3 * range, "GPU against CPU: {worst} m of {range}");
    let full = output(&project(0.1).0, &id, Some(&gpu), "height");
    let differ = full.iter().zip(&gpu_out).filter(|(x, y)| (*x - *y).abs() > 0.01).count();
    assert!(differ > 100, "Gully depth should change the result ({differ} samples)");
}

/// One pass of each kind on identical inputs: the kernel's arithmetic
/// against the CPU reference's.
#[test]
fn single_passes_match_the_cpu() {
    use terrain_core::{Grid, Params};
    use terrain_sim::erosion::multiscale::*;
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let n = 65u32;
    let spec = GridSpec::new(n, n, [100.0, -50.0], [640.0, 640.0]);
    let g = Grid::from_fn(spec, |x, y| {
        let r = ((x - 420.0).powi(2) + (y - 270.0).powi(2)).sqrt();
        ((300.0 - r).max(0.0) * 0.9 + (x * 0.07).sin() * 3.0 + (y * 0.05).cos() * 3.0) as f32
    });
    let s = Settings {
        duration: 1.0,
        downcutting: 1.0,
        gully_depth: 1.0,
        erosion_scale_m: 320.0,
        detail_m: 10.0,
        shape: 1.0,
        repose_deg: 33.0,
        repose_variation: 0.22,
        deposition: 1.0,
        seed: 7,
    };
    let c = Constants::new(&s, spec);
    let mut p = Params::default().u(0, c.width).u(1, c.height).u(6, c.seed);
    for (i, v) in [c.dx, c.dy, c.diag, c.k, c.matter, c.tan_repose, c.variation, c.deposition, c.rain, c.origin[0], c.origin[1]]
        .into_iter()
        .enumerate()
    {
        p = p.f(i, v);
    }
    let len = spec.len();
    let stream: Vec<f32> = (0..len).map(|i| 10.0 + (i % 17) as f32 * 30.0).collect();
    let sed: Vec<f32> = (0..len).map(|i| (i % 5) as f32 * 0.01).collect();
    let k = &terrain_nodes::kernels::MULTISCALE;
    let (zb, sb, db) = (gpu.upload(&g.data).unwrap(), gpu.upload(&stream).unwrap(), gpu.upload(&sed).unwrap());
    let d = gpu.dummy().unwrap();
    let run = |pass: u32, b: [&terrain_core::GpuBuffer; 3]| -> Vec<f32> {
        let out = gpu.alloc(len).unwrap();
        gpu.dispatch_grid(k, &[b[0], b[1], b[2], &d, &d, &d, &d, &out], &p.u(4, pass), spec).unwrap();
        gpu.flush().unwrap();
        out.download().unwrap()
    };
    let report = |name: &str, cpu: &[f32], gpu: &[f32]| {
        let mut worst = (0.0f32, 0usize);
        for i in 0..cpu.len() {
            let e = (cpu[i] - gpu[i]).abs() / cpu[i].abs().max(1.0);
            if e > worst.0 {
                worst = (e, i);
            }
        }
        let i = worst.1;
        println!("{name}: worst rel {:.2e} at ({},{}) cpu {} gpu {}", worst.0, i % 65, i / 65, cpu[i], gpu[i]);
        worst.0
    };
    let (mut z2, mut st2, mut sed2) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    erosion_pass(&c, None, &g.data, &stream, &mut z2, &mut st2);
    let wts = gpu.alloc(8 * len).unwrap();
    gpu.dispatch_grid(k, &[&zb, &d, &d, &d, &d, &d, &d, &wts], &p.u(4, 9), spec).unwrap();
    let run = |pass: u32, b: [&terrain_core::GpuBuffer; 3]| -> Vec<f32> {
        let out = gpu.alloc(len).unwrap();
        gpu.dispatch_grid(k, &[b[0], b[1], b[2], &d, &wts, &d, &d, &out], &p.u(4, pass), spec).unwrap();
        gpu.flush().unwrap();
        out.download().unwrap()
    };
    let gflow = run(0, [&zb, &sb, &d]);
    let e1 = report("erosion flow", &st2, &gflow);
    let gfb = gpu.upload(&st2).unwrap();
    let e2 = report("erosion height", &z2, &run(1, [&zb, &gfb, &d]));
    let repose = repose_field(&c, &g.data);
    let grep_ = gpu.alloc(len).unwrap();
    gpu.dispatch_grid(k, &[&zb, &d, &d, &d, &d, &d, &d, &grep_], &p.u(4, 10), spec).unwrap();
    gpu.flush().unwrap();
    let e0 = report("repose", &repose, &grep_.download().unwrap());
    thermal_pass(&c, None, &repose, &g.data, &mut z2);
    let out = gpu.alloc(len).unwrap();
    gpu.dispatch_grid(k, &[&zb, &d, &d, &d, &d, &grep_, &d, &out], &p.u(4, 2), spec).unwrap();
    gpu.flush().unwrap();
    let e3 = report("thermal", &z2, &out.download().unwrap());
    deposition_pass(&c, None, &g.data, &stream, &sed, &mut z2, &mut st2, &mut sed2);
    let e4 = report("deposition flow", &st2, &run(3, [&zb, &sb, &d]));
    let gfb = gpu.upload(&st2).unwrap();
    let e5 = report("deposition sediment", &sed2, &run(4, [&zb, &gfb, &db]));
    let e6 = report("deposition height", &z2, &run(5, [&zb, &gfb, &db]));
    for e in [e0, e1, e2, e3, e4, e5, e6] {
        assert!(e < 1e-4, "{e}");
    }
}

/// Time of each pass at 1024² (`cargo test --release -p terrain-wgpu --test
/// multiscale bench -- --ignored --nocapture`).
#[test]
#[ignore]
fn bench_passes() {
    use std::time::Instant;
    use terrain_core::{Grid, Params};
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let n = 1025u32;
    let spec = GridSpec::new(n, n, [0.0, 0.0], [8192.0, 8192.0]);
    let g = Grid::from_fn(spec, |x, y| ((x * 0.003).sin() * 300.0 + (y * 0.002).cos() * 400.0 + 1000.0) as f32);
    let len = spec.len();
    let p = Params::default().u(0, n).u(1, n).f(0, 8.0).f(1, 8.0).f(2, 11.3).f(3, 0.0005).f(4, 0.003).f(5, 0.65).f(7, 1.0).f(8, 0.002);
    let k = &terrain_nodes::kernels::MULTISCALE;
    let (z, a, b) = (gpu.upload(&g.data).unwrap(), gpu.upload(&vec![1.0; len]).unwrap(), gpu.upload(&vec![0.1; len]).unwrap());
    let w = gpu.upload(&vec![0.125; 8 * len]).unwrap();
    let d = gpu.dummy().unwrap();
    let out = gpu.alloc(len).unwrap();
    let w8 = gpu.alloc(8 * len).unwrap();
    for (pass, name) in [(9u32, "weights"), (0, "erosion flow"), (1, "erosion height"), (2, "thermal"), (3, "dep flow"), (4, "dep sediment"), (5, "dep height")] {
        let target = if pass == 9 { &w8 } else { &out };
        let run = || gpu.dispatch_grid(k, &[&z, &a, &b, &d, &w, &a, &d, target], &p.u(4, pass), spec).unwrap();
        run();
        gpu.flush().unwrap();
        let t = Instant::now();
        for _ in 0..200 {
            run();
        }
        gpu.flush().unwrap();
        println!("{name:>14}: {:.3} ms per pass", t.elapsed().as_secs_f64() * 1000.0 / 200.0);
    }
}

/// Full-length drift between GPU and CPU (`PARITY_DEP=0.05 cargo test ...
/// full_run -- --ignored --nocapture`).
#[test]
#[ignore]
fn full_run_drift() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "simulate.multiscale", [0.0, 0.0]).unwrap();
    let src = p.graph.add_node(&reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    p.graph.set_param(&reg, &src, "style", ParamValue::Text("classic".into())).unwrap();
    p.graph.connect(&reg, &src, "out", &id, "in").unwrap();
    let dep = std::env::var("PARITY_DEP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.05);
    p.graph.set_param(&reg, &id, "deposition", ParamValue::Float(dep)).unwrap();
    let spec = GridSpec::full_world(&p.world, 512).unwrap();
    let eval = |g: Option<&Gpu>| evaluate_node(&p.graph, &reg, &p.world, spec, &id, &EvalOptions { gpu: g, ..Default::default() }).unwrap();
    let (c, g) = (eval(None), eval(Some(&gpu)));
    for port in ["height", "flow", "wear", "deposition"] {
        let (a, b) = (&c[port].grid().data, &g[port].grid().data);
        let range = a.iter().copied().fold(f32::MIN, f32::max) - a.iter().copied().fold(f32::MAX, f32::min);
        let off = a.iter().zip(b.iter()).filter(|(x, y)| (*x - *y).abs() > 2e-3 * range.max(1e-3)).count();
        let worst = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!("dep {dep} {port}: {:.2}% beyond 0.2% of range, worst {worst} of {range}", off as f32 * 100.0 / a.len() as f32);
    }
}
