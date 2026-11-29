//! How much `simulate.multiscale` depends on resolution: runs one node of a
//! project at several resolutions (GPU) and compares the change it makes.
//!
//! For each resolution it prints the mean depth eroded and deposited, and
//! how far the change, low-passed onto a common 257² grid, is from the
//! finest run's (RMS, and as a share of that run's mean change).
//!
//! ```bash
//! cargo run --release -p openterrain-cli --example multiscale_scale -- \
//!     assets/samples/mesa.jlterrain n_0005 256,512,1024,2048 [NODE.PARAM=VALUE ...]
//! ```
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use terrain_core::{EvalOptions, Gpu, Grid, GridSpec, ParamValue, Project, evaluate_node};
use terrain_sim::hydrology::drainage::resample;
use terrain_wgpu::WgpuDevice;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, node, res] = &args[..3] else {
        return Err("usage: multiscale_scale <project> <node> <res,res,...> [NODE.PARAM=VALUE ...]".into());
    };
    let registry = terrain_nodes::registry();
    let (mut project, _) = Project::load(Path::new(path), &registry).map_err(|e| e.to_string())?;
    for set in &args[3..] {
        let (target, v) = set.split_once('=').ok_or("expected NODE.PARAM=VALUE")?;
        let (n, p) = target.split_once('.').ok_or("expected NODE.PARAM")?;
        let v = ParamValue::Float(v.parse().map_err(|_| format!("{set}: bad value"))?);
        project
            .graph
            .set_param(&registry, n, p, v)
            .map_err(|e| e.to_string())?;
    }
    let input = project
        .graph
        .links()
        .iter()
        .find(|l| l.to.0.as_str() == node && l.to.1 == "in")
        .map(|l| (l.from.0.to_string(), l.from.1.clone()))
        .ok_or("node has no connected `in`")?;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU: {e}"))?;
    let desc = WgpuDevice::device_descriptor(&adapter);
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| e.to_string())?;
    let gpu = Gpu::new(Arc::new(WgpuDevice::from_device(
        device,
        queue,
        adapter.get_info().name,
    )));
    let options = EvalOptions {
        gpu: Some(&gpu),
        base_dir: Path::new(path).parent(),
        ..Default::default()
    };

    let common = GridSpec::full_world(&project.world, 257).map_err(|e| e.to_string())?;
    let mut runs = Vec::new();
    for r in res.split(',') {
        let r: u32 = r.parse().map_err(|_| "bad resolution")?;
        let spec = GridSpec::full_world(&project.world, r).map_err(|e| e.to_string())?;
        let eval = |n: &str, port: &str| -> Result<Grid, String> {
            let out = evaluate_node(&project.graph, &registry, &project.world, spec, n, &options)
                .map_err(|e| e.to_string())?;
            Ok(out.get(port).ok_or("missing port")?.grid().as_ref().clone())
        };
        let t = Instant::now();
        let before = eval(&input.0, &input.1)?;
        let after = eval(node, "height")?;
        let secs = t.elapsed().as_secs_f64();
        let change = Grid {
            spec,
            data: after.data.iter().zip(&before.data).map(|(a, b)| a - b).collect(),
        };
        let n = change.data.len() as f64;
        let eroded = change.data.iter().map(|v| (-v).max(0.0) as f64).sum::<f64>() / n;
        let deposited = change.data.iter().map(|v| v.max(0.0) as f64).sum::<f64>() / n;
        runs.push((r, eroded, deposited, resample(&change, common), secs));
    }
    let reference = runs.last().unwrap().3.clone();
    let ref_mean = reference.data.iter().map(|v| v.abs() as f64).sum::<f64>() / reference.data.len() as f64;
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>8} {:>7}",
        "res", "eroded m", "deposit m", "rms vs ref", "share", "secs"
    );
    for (r, e, d, c, secs) in &runs {
        let rms = (c
            .data
            .iter()
            .zip(&reference.data)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / c.data.len() as f64)
            .sqrt();
        println!(
            "{r:>6} {e:>10.2} {d:>10.2} {rms:>10.2} {:>7.0}% {secs:>7.1}",
            rms / ref_mean * 100.0
        );
    }
    Ok(())
}
