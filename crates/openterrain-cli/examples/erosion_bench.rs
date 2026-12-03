//! Times erosion nodes on the GPU and writes their heights for comparison
//! with other engines.
//!
//! `eval`: evaluates the input node, then each erosion node `runs` times
//! (first run warms up pipelines), and writes `<name>.f32` (raw little-endian
//! metres, row 0 first) and `<name>.png` (16-bit over the world height range).
//! `topng`: converts a raw f32 file (metres) to such a PNG.
//!
//! ```bash
//! cargo run --release -p openterrain-cli --example erosion_bench -- \
//!     eval P.jlterrain 1024 OUTDIR INPUT_NODE NODE[=name] ...
//! cargo run --release -p openterrain-cli --example erosion_bench -- \
//!     topng IN.f32 RES LO HI OUT.png
//! ```
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use terrain_core::{EvalOptions, Gpu, GridSpec, Project, evaluate_node};
use terrain_wgpu::WgpuDevice;

fn gpu() -> Result<Gpu, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| format!("no GPU: {e}"))?;
    let desc = WgpuDevice::device_descriptor(&adapter);
    let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| e.to_string())?;
    Ok(Gpu::new(Arc::new(WgpuDevice::from_device(device, queue, adapter.get_info().name))))
}

fn write_png(path: &Path, data: &[f32], res: u32, lo: f32, hi: f32) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), res, res);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Sixteen);
    let mut w = enc.write_header().map_err(|e| e.to_string())?;
    let bytes: Vec<u8> = data
        .iter()
        .flat_map(|v| {
            let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
            ((t * 65535.0).round() as u16).to_be_bytes()
        })
        .collect();
    w.write_image_data(&bytes).map_err(|e| e.to_string())
}

fn write_f32(path: &Path, data: &[f32]) -> Result<(), String> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("topng") => {
            let [_, input, res, lo, hi, out] = &args[..6] else { return Err("bad args".into()) };
            let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
            let data: Vec<f32> =
                bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let res: u32 = res.parse().map_err(|_| "res")?;
            if data.len() != (res * res) as usize {
                return Err(format!("{input}: {} values, expected {}", data.len(), res * res));
            }
            write_png(Path::new(out), &data, res, lo.parse().unwrap(), hi.parse().unwrap())
        }
        Some("eval") => {
            let [_, path, res, outdir, input, nodes @ ..] = &args[..] else { return Err("bad args".into()) };
            let res: u32 = res.parse().map_err(|_| "res")?;
            let runs: usize = std::env::var("RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
            let outdir = Path::new(outdir);
            std::fs::create_dir_all(outdir).map_err(|e| e.to_string())?;
            let registry = terrain_nodes::registry();
            let (project, _) = Project::load(Path::new(path), &registry).map_err(|e| e.to_string())?;
            let gpu = gpu()?;
            let options = EvalOptions { gpu: Some(&gpu), base_dir: Path::new(path).parent(), ..Default::default() };
            let spec = GridSpec::full_world(&project.world, res).map_err(|e| e.to_string())?;
            let [lo, hi] = project.world.height_range_m;
            let eval = |n: &str, port: &str| -> Result<(Vec<f32>, f64), String> {
                let t = Instant::now();
                let out = evaluate_node(&project.graph, &registry, &project.world, spec, n, &options)
                    .map_err(|e| e.to_string())?;
                let secs = t.elapsed().as_secs_f64();
                Ok((out.get(port).ok_or("missing port")?.grid().as_ref().data.clone(), secs))
            };
            let (base, _) = eval(input, "out")?;
            let mut base_secs = f64::MAX;
            for _ in 0..runs {
                base_secs = base_secs.min(eval(input, "out")?.1);
            }
            write_f32(&outdir.join("input.f32"), &base)?;
            write_png(&outdir.join("input.png"), &base, res, lo, hi)?;
            println!("input {input}: {:.3}s (subtracted below)", base_secs);
            for spec in nodes {
                let (node, name) = spec.split_once('=').unwrap_or((spec, spec));
                let mut best = f64::MAX;
                let mut data = Vec::new();
                for _ in 0..runs {
                    let (d, s) = eval(node, "height")?;
                    best = best.min(s);
                    data = d;
                }
                let secs = (best - base_secs).max(0.0);
                let n = data.len() as f64;
                let (mut cut, mut fill) = (0.0, 0.0);
                for (a, b) in data.iter().zip(&base) {
                    let d = (a - b) as f64;
                    if d < 0.0 { cut -= d } else { fill += d }
                }
                println!(
                    "{name:<14} {res}²  {secs:>8.3}s   mean cut {:>6.2} m  mean fill {:>6.2} m",
                    cut / n,
                    fill / n
                );
                write_f32(&outdir.join(format!("{name}.f32")), &data)?;
                write_png(&outdir.join(format!("{name}.png")), &data, res, lo, hi)?;
            }
            Ok(())
        }
        _ => Err("usage: erosion_bench eval|topng ...".into()),
    }
}
