//! Transport erosion on a real device: deterministic despite atomics, and
//! close to the CPU reference over a short run.

use std::sync::Arc;

use terrain_core::{EvalOptions, Gpu, GridSpec, ParamValue, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn project(steps: i64) -> (Project, String) {
    let reg = terrain_nodes::registry();
    let mut p = Project::default();
    let id = p.graph.add_node(&reg, "simulate.transport", [0.0, 0.0]).unwrap();
    let src = p.graph.add_node(&reg, "terrain.mountain", [0.0, 0.0]).unwrap();
    p.graph.set_param(&reg, &src, "style", ParamValue::Text("classic".into())).unwrap();
    p.graph.connect(&reg, &src, "out", &id, "in").unwrap();
    p.graph.set_param(&reg, &id, "time_steps", ParamValue::Int(steps)).unwrap();
    p.graph
        .set_param(&reg, &id, "duration_kyr", ParamValue::Float(steps as f64 * 0.25))
        .unwrap();
    (p, id)
}

fn heights(p: &Project, id: &str, gpu: Option<&Gpu>) -> Vec<f32> {
    let reg = terrain_nodes::registry();
    let spec = GridSpec::full_world(&p.world, 128).unwrap();
    let out = evaluate_node(&p.graph, &reg, &p.world, spec, id, &EvalOptions { gpu, ..Default::default() }).unwrap();
    out["height"].grid().data.clone()
}

#[test]
fn gpu_runs_are_bit_identical() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let (p, id) = project(200);
    let a = heights(&p, &id, Some(&gpu));
    let b = heights(&p, &id, Some(&gpu));
    assert_eq!(gpu.stats().fallbacks, 0, "{:?}", gpu.stats().last_error);
    assert_eq!(a, b, "fixed-point atomics make the result independent of thread order");
}

#[test]
fn short_run_matches_the_cpu() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let (p, id) = project(40);
    let (cpu, on_gpu) = (heights(&p, &id, None), heights(&p, &id, Some(&gpu)));
    let range = cpu.iter().copied().fold(f32::MIN, f32::max) - cpu.iter().copied().fold(f32::MAX, f32::min);
    let off = cpu.iter().zip(&on_gpu).filter(|(a, b)| (*a - *b).abs() > 1e-3 * range).count();
    let share = off as f32 / cpu.len() as f32;
    println!("cells off by more than 0.1% of the range: {:.3}%", share * 100.0);
    assert!(share < 0.02, "{share}");
}

/// Low angle of repose so landslides and debris flows run almost everywhere.
fn debris_project(steps: i64) -> (Project, String) {
    let reg = terrain_nodes::registry();
    let (mut p, id) = project(steps);
    for (k, v) in [("repose_deg", 15.0), ("landslide", 0.02), ("debris_erosion", 0.01), ("yield_kpa", 5.0)] {
        p.graph.set_param(&reg, &id, k, ParamValue::Float(v)).unwrap();
    }
    (p, id)
}

fn output(p: &Project, id: &str, gpu: Option<&Gpu>, port: &str) -> Vec<f32> {
    let reg = terrain_nodes::registry();
    let spec = GridSpec::full_world(&p.world, 128).unwrap();
    let out = evaluate_node(&p.graph, &reg, &p.world, spec, id, &EvalOptions { gpu, ..Default::default() }).unwrap();
    out[port].grid().data.clone()
}

#[test]
fn debris_flows_match_the_cpu_and_are_deterministic() {
    let Ok(device) = WgpuDevice::new() else { return };
    let gpu = Gpu::new(Arc::new(device));
    let (p, id) = debris_project(40);
    let cpu = heights(&p, &id, None);
    let wear = output(&p, &id, None, "wear");
    let active = wear.iter().filter(|v| **v > 0.01).count();
    assert!(active > 500, "landslides should cut many cells, got {active}");
    let a = heights(&p, &id, Some(&gpu));
    let b = heights(&p, &id, Some(&gpu));
    assert_eq!(gpu.stats().fallbacks, 0, "{:?}", gpu.stats().last_error);
    assert_eq!(a, b, "bit-identical GPU runs");
    let range = cpu.iter().copied().fold(f32::MIN, f32::max) - cpu.iter().copied().fold(f32::MAX, f32::min);
    let off = cpu.iter().zip(&a).filter(|(x, y)| (*x - *y).abs() > 1e-3 * range).count();
    let share = off as f32 / cpu.len() as f32;
    let changed = cpu.iter().zip(&heights(&debris_project(0).0, &id, None)).filter(|(x, y)| x != y).count();
    println!("worn cells {active}, cells changed {changed}, off by >0.1% of range: {:.3}%", share * 100.0);
    // Looser than water alone: a debris slab settles all at once where it
    // runs out of energy, so a last-bit float difference near that threshold
    // moves a whole slab (metres) one cell over.
    assert!(share < 0.04, "{share}");
}
