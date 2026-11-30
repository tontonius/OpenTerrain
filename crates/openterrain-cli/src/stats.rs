//! `openterrain stats`: numbers that describe an output, to read alongside a
//! render.
//!
//! - Heightfields: height distribution, how much of the world's height range
//!   is used, cells at or outside its ends, and slope distribution.
//! - Masks: mean and coverage.
//! - `--diff NODE[.PORT]`: what changed against another output, e.g. an
//!   erosion node against its input: mean and largest cut and fill, the share
//!   of cells changed, and the volume removed and deposited.

use serde_json::{Value as Json, json};
use terrain_core::{Grid, PortType};

use crate::{Evaluator, apply_set, load, resolve_output, split_port};

/// Fewer cells than this many metres of change count as unchanged.
const CHANGED_M: f32 = 0.5;

pub fn run(path: &str, flags: &[String]) -> Result<(), String> {
    let mut node = None;
    let mut port = None;
    let mut res = 512u32;
    let mut diff = None;
    let mut sets = Vec::new();
    let mut json_out = false;
    let mut cpu = false;
    let mut it = flags.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--node" => node = Some(value()?),
            "--port" => port = Some(value()?),
            "--res" => res = value()?.parse().map_err(|_| "--res must be a number".to_string())?,
            "--diff" => diff = Some(value()?),
            "--set" => sets.push(value()?),
            "--json" => json_out = true,
            "--cpu" => cpu = true,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    let mut p = load(path)?;
    for s in &sets {
        apply_set(&mut p, s)?;
    }
    let (node, port, ty) = resolve_output(&p, node, port)?;
    if ty == Some(PortType::ColorMap) {
        let port = port.unwrap_or_default();
        return Err(format!("{node}.{port} is a colour map; stats measure heights and masks (`render` shows colours)"));
    }
    let eval = Evaluator::new(!cpu);
    let (node, port, value) = eval.output(path, &p, Some(node), port, res)?;
    let ty = value.port_type();
    let grid = match ty {
        PortType::Heightfield | PortType::Mask | PortType::ScalarField => value.grid().clone(),
        PortType::PointSet => {
            let n = value.points().map_or(0, |p| p.len());
            let out = json!({"node": node, "port": port, "type": ty.key(), "points": n});
            return print(&out, json_out, |_| println!("{node}.{port} (point_set): {n} points"));
        }
        PortType::ColorMap => return Err(format!("{node}.{port} is a colour map; stats measure heights and masks")),
    };

    let [lo, hi] = p.world.height_range_m;
    let mut out = json!({
        "node": node,
        "port": port,
        "type": ty.key(),
        "res": res,
        "cell_size_m": grid.spec.cell_size_m()[0],
    });
    let s = summary(&grid.data);
    match ty {
        PortType::Heightfield => {
            let span = p.world.height_span();
            let n = grid.data.len() as f64;
            // Heights outside the world's range are flattened on export;
            // heights exactly at its ends (flat ground at 0 m) are not.
            let eps = span * 1e-4;
            let frac = |f: &dyn Fn(f32) -> bool| grid.data.iter().filter(|&&v| f(v)).count() as f64 / n;
            let below = frac(&|v| v < lo - eps);
            let above = frac(&|v| v > hi + eps);
            let at_floor = frac(&|v| (v - lo).abs() <= eps);
            let at_ceiling = frac(&|v| (v - hi).abs() <= eps);
            out["height_m"] = s.to_json();
            out["world_height_range_m"] = json!([lo, hi]);
            out["range_used"] = json!(round((s.max - s.min) as f64 / span as f64, 3));
            out["below_range"] = json!(round(below, 4));
            out["above_range"] = json!(round(above, 4));
            out["at_floor"] = json!(round(at_floor, 4));
            out["at_ceiling"] = json!(round(at_ceiling, 4));
            out["histogram"] = json!(histogram(&grid.data, lo, hi, 10));
            out["slope_deg"] = slopes(&grid);
        }
        _ => {
            let n = grid.data.len() as f64;
            out["value"] = s.to_json();
            if ty == PortType::Mask {
                out["coverage_over_0.5"] = json!(round(grid.data.iter().filter(|&&v| v > 0.5).count() as f64 / n, 4));
                out["coverage_over_0.05"] = json!(round(grid.data.iter().filter(|&&v| v > 0.05).count() as f64 / n, 4));
                out["histogram"] = json!(histogram(&grid.data, 0.0, 1.0, 10));
            }
        }
    }

    if let Some(d) = diff {
        let (dn, dp) = split_port(&d);
        let (dn, dp, other) = eval.output(path, &p, Some(dn), dp, res)?;
        let other = other.grid();
        let cell_area = {
            let [dx, dy] = grid.spec.cell_size_m();
            dx * dy
        };
        let delta: Vec<f32> = grid.data.iter().zip(&other.data).map(|(a, b)| a - b).collect();
        let n = delta.len() as f64;
        let removed: f64 = delta.iter().filter(|&&d| d < 0.0).map(|&d| -d as f64).sum::<f64>() * cell_area;
        let deposited: f64 = delta.iter().filter(|&&d| d > 0.0).map(|&d| d as f64).sum::<f64>() * cell_area;
        out["diff"] = json!({
            "against": format!("{dn}.{dp}"),
            "mean_abs_change_m": round(delta.iter().map(|d| d.abs() as f64).sum::<f64>() / n, 3),
            "max_cut_m": round(-delta.iter().cloned().fold(0.0f32, f32::min) as f64, 2),
            "max_fill_m": round(delta.iter().cloned().fold(0.0f32, f32::max) as f64, 2),
            "changed_fraction": round(delta.iter().filter(|d| d.abs() > CHANGED_M).count() as f64 / n, 4),
            "cut_fraction": round(delta.iter().filter(|&&d| d < -CHANGED_M).count() as f64 / n, 4),
            "fill_fraction": round(delta.iter().filter(|&&d| d > CHANGED_M).count() as f64 / n, 4),
            "volume_removed_m3": round(removed, 0),
            "volume_deposited_m3": round(deposited, 0),
        });
    }

    print(&out, json_out, print_text)
}

fn print(out: &Json, json_out: bool, text: impl Fn(&Json)) -> Result<(), String> {
    if json_out {
        println!("{}", serde_json::to_string_pretty(out).map_err(|e| e.to_string())?);
    } else {
        text(out);
    }
    Ok(())
}

fn print_text(o: &Json) {
    let f = |v: &Json| v.as_f64().unwrap_or(f64::NAN);
    let pct = |v: &Json| format!("{:.1}%", f(v) * 100.0);
    println!(
        "{}.{} ({}) at {}², {:.1} m cells",
        o["node"].as_str().unwrap_or(""),
        o["port"].as_str().unwrap_or(""),
        o["type"].as_str().unwrap_or(""),
        o["res"],
        f(&o["cell_size_m"])
    );
    let summary = |name: &str, s: &Json, unit: &str| {
        println!(
            "{name:<8} min {:.2}{unit}  p5 {:.2}  median {:.2}  mean {:.2}  p95 {:.2}  max {:.2}{unit}  std {:.2}",
            f(&s["min"]),
            f(&s["p5"]),
            f(&s["p50"]),
            f(&s["mean"]),
            f(&s["p95"]),
            f(&s["max"]),
            f(&s["std"])
        );
    };
    if o["height_m"].is_object() {
        summary("height", &o["height_m"], " m");
        let r = &o["world_height_range_m"];
        println!(
            "range    uses {} of the world's {}..{} m; at the floor {}, at the ceiling {}",
            pct(&o["range_used"]),
            r[0],
            r[1],
            pct(&o["at_floor"]),
            pct(&o["at_ceiling"])
        );
        let (below, above) = (f(&o["below_range"]), f(&o["above_range"]));
        if below > 0.0 || above > 0.0 {
            println!(
                "         OUTSIDE the range (flattened on export): below {}, above {}; widen it with `openterrain world --height`",
                pct(&o["below_range"]),
                pct(&o["above_range"])
            );
        }
        let s = &o["slope_deg"];
        println!(
            "slope    mean {:.1}°  median {:.1}°  p90 {:.1}°  max {:.1}°  flat(<2°) {}  steep(>35°) {}  cliff(>55°) {}",
            f(&s["mean"]),
            f(&s["p50"]),
            f(&s["p90"]),
            f(&s["max"]),
            pct(&s["flat_under_2"]),
            pct(&s["steep_over_35"]),
            pct(&s["cliff_over_55"])
        );
    } else {
        summary("value", &o["value"], "");
        if o["coverage_over_0.5"].is_number() {
            println!("coverage >0.5 {}  >0.05 {}", pct(&o["coverage_over_0.5"]), pct(&o["coverage_over_0.05"]));
        }
    }
    if let Some(h) = o["histogram"].as_array() {
        println!("histogram:");
        let max = h.iter().map(|b| f(&b["fraction"])).fold(0.0, f64::max).max(1e-9);
        for b in h {
            let bar = "#".repeat((f(&b["fraction"]) / max * 40.0).round() as usize);
            println!("  {:>9.2} .. {:<9.2} {:>6} {bar}", f(&b["from"]), f(&b["to"]), pct(&b["fraction"]));
        }
    }
    let d = &o["diff"];
    if d.is_object() {
        println!(
            "diff vs {}: mean |change| {:.2} m, max cut {:.1} m, max fill {:.1} m",
            d["against"].as_str().unwrap_or(""),
            f(&d["mean_abs_change_m"]),
            f(&d["max_cut_m"]),
            f(&d["max_fill_m"])
        );
        println!(
            "         changed (>{CHANGED_M} m) {}: cut {}, fill {}; removed {:.3e} m³, deposited {:.3e} m³",
            pct(&d["changed_fraction"]),
            pct(&d["cut_fraction"]),
            pct(&d["fill_fraction"]),
            f(&d["volume_removed_m3"]),
            f(&d["volume_deposited_m3"])
        );
    }
}

struct Summary {
    min: f32,
    max: f32,
    mean: f64,
    std: f64,
    p5: f32,
    p50: f32,
    p95: f32,
}

impl Summary {
    fn to_json(&self) -> Json {
        json!({
            "min": round(self.min as f64, 3),
            "max": round(self.max as f64, 3),
            "mean": round(self.mean, 3),
            "std": round(self.std, 3),
            "p5": round(self.p5 as f64, 3),
            "p50": round(self.p50 as f64, 3),
            "p95": round(self.p95 as f64, 3),
        })
    }
}

fn summary(data: &[f32]) -> Summary {
    let mut sorted: Vec<f32> = data.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len().max(1) as f64;
    let mean = sorted.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = sorted.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    Summary {
        min: sorted.first().copied().unwrap_or(0.0),
        max: sorted.last().copied().unwrap_or(0.0),
        mean,
        std: var.sqrt(),
        p5: percentile(&sorted, 0.05),
        p50: percentile(&sorted, 0.5),
        p95: percentile(&sorted, 0.95),
    }
}

fn percentile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

fn histogram(data: &[f32], lo: f32, hi: f32, bins: usize) -> Vec<Json> {
    let mut counts = vec![0usize; bins];
    let span = (hi - lo).max(f32::EPSILON);
    for &v in data {
        let b = (((v - lo) / span) * bins as f32).floor().clamp(0.0, bins as f32 - 1.0) as usize;
        counts[b] += 1;
    }
    let n = data.len().max(1) as f64;
    counts
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            json!({
                "from": round((lo + span * i as f32 / bins as f32) as f64, 3),
                "to": round((lo + span * (i + 1) as f32 / bins as f32) as f64, 3),
                "fraction": round(c as f64 / n, 4),
            })
        })
        .collect()
}

/// Slope in degrees from central differences, in metres per metre.
fn slopes(g: &Grid) -> Json {
    let (w, h) = (g.spec.width as usize, g.spec.height as usize);
    let [dx, dy] = g.spec.cell_size_m();
    let at = |x: usize, y: usize| g.data[y * w + x] as f64;
    let mut deg = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
            let gx = (at(x1, y) - at(x0, y)) / (dx * (x1 - x0).max(1) as f64);
            let gy = (at(x, y1) - at(x, y0)) / (dy * (y1 - y0).max(1) as f64);
            deg.push((gx.hypot(gy)).atan().to_degrees() as f32);
        }
    }
    let s = summary(&deg);
    let n = deg.len().max(1) as f64;
    let frac = |f: &dyn Fn(f32) -> bool| round(deg.iter().filter(|&&d| f(d)).count() as f64 / n, 4);
    json!({
        "mean": round(s.mean, 2),
        "p50": round(s.p50 as f64, 2),
        "p90": round(percentile(&{ let mut d = deg.clone(); d.sort_by(f32::total_cmp); d }, 0.9) as f64, 2),
        "max": round(s.max as f64, 2),
        "flat_under_2": frac(&|d| d < 2.0),
        "steep_over_35": frac(&|d| d > 35.0),
        "cliff_over_55": frac(&|d| d > 55.0),
    })
}

fn round(v: f64, places: i32) -> f64 {
    let m = 10f64.powi(places);
    (v * m).round() / m
}
