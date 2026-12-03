//! Sediment-inspired colour transport over the input heightfield.
use std::sync::Arc;

use rayon::prelude::*;
use terrain_core::error::{CoreError, Result};
use terrain_core::{
    ColorGrid, EvalContext, Grid, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType,
    Value, WorldPass,
};
use terrain_sim::hydrology::routing::{D8, d8_steps};

pub struct ColourTransport(NodeSchema);

// Keep the full drainage pass within the canonical world-pass cell limit.
const MAX_TRANSPORT_SIDE: u32 = 2000;

impl Default for ColourTransport {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "colour.downhill".into(),
            type_version: 1,
            label: "Colour Erosion".into(),
            category: "Colour".into(),
            description: "Carries upstream colours downhill, gathering them in channels and \
                          laying stronger colour on gentler ground."
                .into(),
            gpu: false,
            inputs: vec![
                PortDef::new("terrain", "Terrain", PortType::Heightfield),
                PortDef::new("color", "Source colour", PortType::ColorMap),
                PortDef::new("mask", "Application mask", PortType::Mask).optional(),
            ],
            outputs: vec![PortDef::new("out", "Colour", PortType::ColorMap)],
            params: vec![
                ParamDef::metres("distance_m", "Carry distance", 600.0, 1.0, 100_000.0).describe(
                    "Distance in metres over which carried colour fades. Higher values make longer streaks.",
                ),
                ParamDef::float("strength", "Strength", 0.8, 0.0, 1.0).describe(
                    "How strongly carried colour tints the original. Connect a mask, such as \
                         an erosion node’s Deposition output, to limit where the tint appears.",
                ),
            ],
        })
    }
}

/// Visit each cell after its uphill donors, then split its carried pigment
/// among lower neighbours. The slope weighting concentrates pigment in gullies
/// while letting it spread across adjacent flow paths on open slopes.
fn transport(
    height: &Grid,
    color: &ColorGrid,
    mask: Option<&Grid>,
    distance: f32,
    strength: f32,
    cancelled: impl Fn() -> bool,
) -> Result<ColorGrid> {
    if cancelled() {
        return Err(CoreError::Cancelled);
    }

    let spec = height.spec;
    let (width, height_count) = (spec.width as i64, spec.height as i64);
    let [dx, dy] = spec.cell_size_m();
    let steps = d8_steps(dx, dy).map(|d| d as f32);
    let retention = steps.map(|d| (-d / distance).exp());
    let mut order: Vec<usize> = (0..height.data.len()).collect();
    order.par_sort_unstable_by(|&a, &b| height.data[b].total_cmp(&height.data[a]).then(a.cmp(&b)));

    // RGB sums weighted by pigment amount, followed by the amount itself.
    let mut carried = vec![[0.0f32; 4]; order.len()];
    let mut output = color.clone();
    for (step, &i) in order.iter().enumerate() {
        if step % 65536 == 0 && cancelled() {
            return Err(CoreError::Cancelled);
        }

        let (x, y) = (i as i64 % width, i as i64 / width);
        let mut slopes = [0.0f32; 8];
        let mut neighbours = [i; 8];
        for (k, (ox, oy)) in D8.into_iter().enumerate() {
            let (xx, yy) = (x + ox, y + oy);
            if (0..width).contains(&xx) && (0..height_count).contains(&yy) {
                let j = (yy * width + xx) as usize;
                neighbours[k] = j;
                slopes[k] = ((height.data[i] - height.data[j]) / steps[k]).max(0.0);
            }
        }

        let steepest = slopes.iter().copied().fold(0.0f32, f32::max);
        let source = color.at(i);
        let alpha = source[3];
        let incoming = carried[i];
        if incoming[3] > 0.0 && alpha > 0.0 {
            // Colour settles more visibly in basins and on gentle slopes.
            let deposit = 1.0 / (1.0 + 4.0 * steepest);
            let coverage = incoming[3] * deposit / (alpha + incoming[3] * deposit);
            let blend = strength * coverage * mask.map_or(1.0, |m| m.data[i].clamp(0.0, 1.0));
            for c in 0..3 {
                output.data[4 * i + c] = source[c] + (incoming[c] / incoming[3] - source[c]) * blend;
            }
        }

        if steepest == 0.0 {
            continue;
        }
        let shares = slopes.map(|s| (s / steepest).powi(6));
        let total: f32 = shares.iter().sum();
        let pigment = [
            incoming[0] + alpha * source[0],
            incoming[1] + alpha * source[1],
            incoming[2] + alpha * source[2],
            incoming[3] + alpha,
        ];
        for (k, share) in shares.into_iter().enumerate().filter(|&(_, share)| share > 0.0) {
            let fraction = share / total * retention[k];
            for (dest, amount) in carried[neighbours[k]].iter_mut().zip(pigment) {
                *dest += amount * fraction;
            }
        }
    }
    Ok(output)
}

impl NodeKind for ColourTransport {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn canonical_world_pass(&self) -> bool {
        true
    }

    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        let spec = ctx.spec.whole();
        Some(GridSpec::new(
            spec.width.min(MAX_TRANSPORT_SIDE),
            spec.height.min(MAX_TRANSPORT_SIDE),
            spec.origin_m,
            spec.extent_m,
        ))
    }

    fn finish_tile(&self, ctx: &EvalContext, world: &WorldPass) -> Result<Outputs> {
        let eroded = world.outputs["out"].color().expect("colour erosion output");
        if eroded.spec == ctx.spec.whole() {
            return Ok(Outputs::from([(
                "out".into(),
                Value::ColorMap(Arc::new(eroded.crop(ctx.spec))),
            )]));
        }

        // Apply the world-pass colour change to the full-resolution input
        // to retain its fine detail and alpha.
        let fine = ctx.input_color("color")?;
        let coarse = world.inputs["color"].color().expect("colour erosion input");
        let mask = ctx.input("mask").map(|v| v.grid().as_ref());
        let output = ColorGrid::from_fn_indexed(ctx.spec, |i, x, y| {
            let mut original = fine.at(i);
            if original[3] > 0.0 && mask.is_none_or(|m| m.data[i] > 0.0) {
                let before = coarse.sample_bilinear_m(x, y);
                let after = eroded.sample_bilinear_m(x, y);
                for c in 0..3 {
                    original[c] = (original[c] + (after[c] - before[c])).clamp(0.0, 1.0);
                }
            }
            original
        });
        Ok(Outputs::from([("out".into(), Value::ColorMap(Arc::new(output)))]))
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let height = ctx.input_grid("terrain")?;
        let color = ctx.input_color("color")?;
        let strength = ctx.f32("strength");
        if strength == 0.0 {
            return Ok(Outputs::from([("out".into(), Value::ColorMap(color.clone()))]));
        }
        let mask = ctx.input("mask").map(|v| v.grid().as_ref());
        let out = transport(height, color, mask, ctx.f32("distance_m"), strength, || {
            ctx.is_cancelled()
        })?;
        Ok(Outputs::from([("out".into(), Value::ColorMap(Arc::new(out)))]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carries_colour_to_the_foot_of_a_slope_and_respects_mask() {
        let spec = GridSpec::new(3, 2, [0.0, 0.0], [2.0, 1.0]);
        let h = Grid::from_fn_indexed(spec, |_, x, _| (2.0 - x) as f32);
        let c = ColorGrid::from_fn_indexed(spec, |_, x, _| {
            if x == 0.0 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            }
        });
        let out = transport(&h, &c, None, 100.0, 1.0, || false).unwrap();
        assert!(out.at(1)[0] > 0.0 && out.at(2)[0] > out.at(1)[0]);
        assert_eq!(out.at(0), c.at(0));
        let shorter = transport(&h, &c, None, 1.0, 1.0, || false).unwrap();
        assert!(shorter.at(2)[0] < out.at(2)[0]);
        let foot_only = Grid::from_fn_indexed(spec, |_, x, _| if x == 2.0 { 1.0 } else { 0.0 });
        let masked = transport(&h, &c, Some(&foot_only), 100.0, 1.0, || false).unwrap();
        assert_eq!(masked.at(1), c.at(1));
        assert_eq!(masked.at(2), out.at(2));
        let zero = Grid::from_fn_indexed(spec, |_, _, _| 0.0);
        assert_eq!(
            transport(&h, &c, Some(&zero), 100.0, 1.0, || false).unwrap().data,
            c.data
        );
    }

    #[test]
    fn transparent_pixels_do_not_supply_pigment_and_output_keeps_alpha() {
        let spec = GridSpec::new(2, 2, [0.0, 0.0], [1.0, 1.0]);
        let h = Grid::from_fn_indexed(spec, |_, x, _| (1.0 - x) as f32);
        let c = ColorGrid::from_fn_indexed(spec, |_, x, y| match (x, y) {
            (0.0, 0.0) => [1.0, 0.0, 0.0, 0.0],
            (0.0, _) => [0.0, 1.0, 0.0, 1.0],
            _ => [0.0, 0.0, 1.0, 0.5],
        });
        let out = transport(&h, &c, None, 100.0, 1.0, || false).unwrap();
        assert_eq!(out.at(1)[0], 0.0);
        assert!(
            out.at(1)[1] > 0.0,
            "pigment reaches more than one lower neighbour"
        );
        assert!(
            out.at(3)[1] > out.at(1)[1],
            "the steeper path carries more pigment"
        );
        for i in 0..spec.len() {
            assert_eq!(out.at(i)[3], c.at(i)[3]);
        }
    }

    #[test]
    fn flat_ground_preserves_colours_and_cancellation_stops_work() {
        let spec = GridSpec::new(3, 2, [0.0, 0.0], [2.0, 1.0]);
        let h = Grid::from_fn_indexed(spec, |_, _, _| 1.0);
        let c = ColorGrid::from_fn_indexed(spec, |i, _, _| [i as f32 / 6.0, 0.0, 0.0, 0.5]);
        assert_eq!(
            transport(&h, &c, None, 100.0, 1.0, || false).unwrap().data,
            c.data
        );
        assert!(matches!(
            transport(&h, &c, None, 100.0, 1.0, || true),
            Err(CoreError::Cancelled)
        ));
    }
}
