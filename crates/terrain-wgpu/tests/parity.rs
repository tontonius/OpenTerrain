//! GPU-vs-CPU checks on a real wgpu device.
//!
//! Upstream runs `gpu_check::check_all` inside the Godot app; here it runs
//! under `cargo test`. Tests skip (pass with a note) on a machine without a
//! usable GPU adapter.

use std::sync::Arc;

use terrain_core::Gpu;
use terrain_wgpu::WgpuDevice;

fn device() -> Option<Arc<WgpuDevice>> {
    match WgpuDevice::new() {
        Ok(d) => Some(Arc::new(d)),
        Err(e) => {
            eprintln!("skipping: {e}");
            None
        }
    }
}

#[test]
fn every_kernel_compiles() {
    let Some(device) = device() else { return };
    for kernel in terrain_nodes::kernels::all() {
        device
            .prepare(&kernel)
            .unwrap_or_else(|e| panic!("{}: {e}", kernel.name));
    }
}

#[test]
fn upload_affine_download() {
    let Some(device) = device() else { return };
    let gpu = Gpu::new(device);
    let spec = terrain_core::GridSpec::new(37, 21, [0.0, 0.0], [100.0, 100.0]);
    let data: Vec<f32> = (0..spec.len()).map(|i| i as f32 * 0.5).collect();
    let src = gpu.upload(&data).unwrap();
    let out = gpu.affine(spec, &src, 2.0, 1.0).unwrap();
    let back = out.download().unwrap();
    assert_eq!(back.len(), data.len());
    for (a, b) in data.iter().zip(&back) {
        assert_eq!(a * 2.0 + 1.0, *b);
    }
}

#[test]
fn every_gpu_node_matches_the_cpu() {
    let Some(device) = device() else { return };
    let gpu = Gpu::new(device);
    let reports = terrain_nodes::gpu_check::check_all(&gpu, 512);
    let mut failed = 0;
    println!(
        "{:<58} {:<12} {:>10} {:>9} {:>9} {:>9}",
        "case", "port", "max err", "outliers", "cpu ms", "gpu ms"
    );
    for r in &reports {
        println!(
            "{} {:<56} {:<12} {:>10.2e} {:>9.2e} {:>9.1} {:>9.1}{}",
            if r.passed { "✓" } else { "✗" },
            r.case,
            r.port,
            r.max_error,
            r.outliers,
            r.cpu_ms,
            r.gpu_ms,
            r.error.as_ref().map(|e| format!("  ERROR: {e}")).unwrap_or_default()
        );
        if !r.passed {
            failed += 1;
            println!("    worst at {}", r.worst);
        }
    }
    println!("{} of {} outputs passed", reports.len() - failed, reports.len());
    assert_eq!(failed, 0, "{failed} GPU outputs differ from the CPU beyond tolerance");
}
