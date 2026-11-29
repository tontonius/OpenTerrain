//! Texture: one grayscale mask built from terrain features, to drive a
//! colour ramp (Colourise, later SatMaps). Like Gaea's TextureBase, the
//! combination lives in the mask, so a single 1-D ramp colours the terrain.
//!
//! The mask starts from height (Structure) and is then painted in layers:
//! steep ground, peaks and worn rock pull it towards white; flow channels
//! and soil (deposits, hollows) towards black; Patches and Chaos add
//! large and fine noise; Enhance stretches the result to use the whole ramp.

use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::ops::{gaussian_blur, slope_degrees, smoothstep};
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

use crate::common::{blur_reach, cell_m, lerp, seed_param};
use crate::noise::basis::{Basis, fbm};

/// Histogram bins for Autolevel and Equalize.
const BINS: usize = 4096;

pub struct Texture {
    schema: NodeSchema,
}

fn weight(key: &str, label: &str, default: f64, description: &str) -> ParamDef {
    ParamDef::float(key, label, default, 0.0, 1.0).describe(description).drivable()
}

impl Default for Texture {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "colour.texture".into(),
                type_version: 1,
                label: "Texture".into(),
                category: "Colour".into(),
                description: "One grayscale mask for a colour ramp, built from the terrain: height, \
                              slope, peaks, flow channels, worn rock, soil and noise patches. Light \
                              means high, steep, exposed ground; dark means channels, deposits and \
                              hollows. Connect an erosion node's Flow, Wear and Deposition for the \
                              best result; without them, flows and soil are estimated from the shape. \
                              Feed the output to Colourise."
                    .into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("flow", "Flow", PortType::Mask).optional(),
                    PortDef::new("wear", "Wear", PortType::Mask).optional(),
                    PortDef::new("deposition", "Deposition", PortType::Mask).optional(),
                ],
                outputs: vec![PortDef::new("out", "Out", PortType::Mask)],
                params: vec![
                    weight("structure", "Structure", 0.6, "How much height sets the base: high ground light, low ground dark."),
                    weight("slope", "Slope", 0.5, "Lightens steep ground (rock faces)."),
                    weight("peaks", "Peaks", 0.3, "Lightens ridges and peaks."),
                    weight("wear", "Wear", 0.3, "Lightens ground the erosion wore away (needs Wear)."),
                    weight("flows", "Flows", 0.4, "Darkens flow channels: from Flow, or from small valleys when Flow isn't connected."),
                    weight("soil", "Soil", 0.4, "Darkens deposits and flat hollows: from Deposition, or from hollows when it isn't connected."),
                    weight("patches", "Patches", 0.3, "Large noise patches, like patchy ground cover."),
                    weight("chaos", "Chaos", 0.15, "Fine noise that breaks up the edges between areas."),
                    ParamDef::metres("feature_m", "Feature size", 150.0, 5.0, 100_000.0)
                        .describe("Size of the peaks, valleys and hollows looked for, in metres."),
                    ParamDef::metres("patch_m", "Patch size", 800.0, 10.0, 100_000.0)
                        .describe("Size of the noise patches, in metres (Chaos is 20 times finer)."),
                    ParamDef::choice(
                        "enhance",
                        "Enhance",
                        "autolevel",
                        &[("none", "None"), ("autolevel", "Autolevel"), ("equalize", "Equalize")],
                    )
                    .describe(
                        "Autolevel stretches the mask so its darkest and lightest values (ignoring the \
                         extreme 0.5%) reach black and white; Equalize spreads values evenly over the \
                         ramp. Both look at the whole world.",
                    ),
                    ParamDef::bool("reverse", "Reverse", false).describe("Swap black and white."),
                    seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Texture {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        if ctx.choice("enhance") == "none" {
            terrain_core::Reach::Local(blur_reach(ctx.f64("feature_m")) + cell_m(ctx))
        } else {
            terrain_core::Reach::Global
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let h = ctx.input_grid("in")?;
        let mask = |key: &str| ctx.input(key).map(|v| v.grid().clone());
        let (flow_in, wear_in, deposition_in) = (mask("flow"), mask("wear"), mask("deposition"));

        let [lo, hi] = ctx.world.height_range_m;
        let span = (hi - lo).max(1e-3);
        let feature = ctx.f64("feature_m");
        let slope = slope_degrees(h);
        // Height relative to the mean around it: + on peaks, - in valleys,
        // in units of the feature size (a topographic position index, as in
        // Curvature), at the feature size and a quarter of it.
        let broad = gaussian_blur(h, feature * 0.5);
        let fine = gaussian_blur(h, feature * 0.125);
        let relief = feature as f32 * 0.1;

        let w = |k: &str| ctx.f32(k);
        let (w_structure, w_slope, w_peaks, w_wear) = (w("structure"), w("slope"), w("peaks"), w("wear"));
        let (w_flows, w_soil, w_patches, w_chaos) = (w("flows"), w("soil"), w("patches"), w("chaos"));
        let patch = ctx.f64("patch_m");
        let seed = ctx.seed;
        let (patch_seed, chaos_seed) = (terrain_core::seed::derive(seed, 1), terrain_core::seed::derive(seed, 2));

        let mut out = Grid::from_fn_indexed(ctx.spec, |i, x, y| {
            let v = h.data[i];
            let height01 = ((v - lo) / span).clamp(0.0, 1.0);
            let steep = smoothstep(20.0, 55.0, slope.data[i]);
            let tpi = (v - broad.data[i]) / relief;
            let peak = tpi.clamp(0.0, 1.0);
            let valley = ((fine.data[i] - v) / (relief * 0.25)).clamp(0.0, 1.0);
            let flows = match &flow_in {
                Some(f) => f.data[i],
                None => valley,
            };
            let soil = match &deposition_in {
                Some(d) => d.data[i],
                None => (-tpi).clamp(0.0, 1.0) * (1.0 - steep),
            };
            let wear = wear_in.as_ref().map_or(0.0, |g| g.data[i]);

            let mut m = lerp(0.5, height01, w_structure);
            m = lerp(m, 1.0, w_slope * steep);
            m = lerp(m, 1.0, w_peaks * peak);
            m = lerp(m, 1.0, w_wear * wear);
            m = lerp(m, 0.0, w_flows * flows);
            m = lerp(m, 0.0, w_soil * soil);
            let patches = fbm(Basis::Simplex, x / patch, y / patch, patch_seed, 4, 2.0, 0.5) as f32;
            let chaos = fbm(Basis::Simplex, x * 20.0 / patch, y * 20.0 / patch, chaos_seed, 3, 2.0, 0.5) as f32;
            m + 0.5 * w_patches * patches + 0.25 * w_chaos * chaos
        });

        match ctx.choice("enhance").as_str() {
            "autolevel" => autolevel(&mut out.data),
            "equalize" => equalize(&mut out.data),
            _ => {}
        }
        let reverse = ctx.bool("reverse");
        for v in &mut out.data {
            *v = v.clamp(0.0, 1.0);
            if reverse {
                *v = 1.0 - *v;
            }
        }
        Ok(Outputs::from([("out".to_string(), Value::Mask(Arc::new(out)))]))
    }
}

/// Histogram of `data` over its min..max: (counts, min, bin width).
fn histogram(data: &[f32]) -> Option<(Vec<u64>, f32, f32)> {
    let (min, max) = data.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    if max <= min || !max.is_finite() {
        return None;
    }
    let width = (max - min) / BINS as f32;
    let mut counts = vec![0u64; BINS];
    for &v in data {
        counts[(((v - min) / width) as usize).min(BINS - 1)] += 1;
    }
    Some((counts, min, width))
}

/// Stretch the 0.5th..99.5th percentiles to 0..1.
fn autolevel(data: &mut [f32]) {
    let Some((counts, min, width)) = histogram(data) else { return };
    let n = data.len() as u64;
    let at = |fraction: f64| {
        let target = (n as f64 * fraction) as u64;
        let mut sum = 0;
        for (i, c) in counts.iter().enumerate() {
            sum += c;
            if sum > target {
                return min + width * i as f32;
            }
        }
        min + width * BINS as f32
    };
    let (lo, hi) = (at(0.005), at(0.995) + width);
    let span = (hi - lo).max(1e-6);
    for v in data {
        *v = (*v - lo) / span;
    }
}

/// Map each value to its place in the distribution (histogram equalisation),
/// interpolating within a bin so the result stays smooth.
fn equalize(data: &mut [f32]) {
    let Some((counts, min, width)) = histogram(data) else { return };
    let n = data.len() as f64;
    let mut below = Vec::with_capacity(BINS);
    let mut sum = 0u64;
    for c in &counts {
        below.push(sum);
        sum += c;
    }
    for v in data {
        let pos = (*v - min) / width;
        let i = (pos as usize).min(BINS - 1);
        let within = (pos - i as f32).clamp(0.0, 1.0) as f64;
        *v = ((below[i] as f64 + within * counts[i] as f64) / n) as f32;
    }
}
