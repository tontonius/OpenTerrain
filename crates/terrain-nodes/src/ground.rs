use crate::ecology::{mask, put_mask, scalar};
use terrain_core::error::{CoreError, Result};
use terrain_core::{EvalContext, FieldUnit, Grid, NodeKind, NodeSchema, Outputs, ParamDef, Reach};
pub struct Ground(NodeSchema);
impl Default for Ground {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "vegetation.ground_layers".into(),
            type_version: 1,
            label: "Vegetation Ground Layers".into(),
            category: "Vegetation".into(),
            description:
                "Artistic normalized undergrowth, litter, moss, wet, dry and bare-ground weights from \
final canopy/light/age and moisture. These visual layers do not feed back into \
ecology."
                    .into(),

            inputs: vec![
                mask("canopy", "Canopy cover").optional(),
                mask("light", "Ground light").optional(),
                mask("moisture", "Soil moisture").optional(),
                mask("undergrowth", "Undergrowth cover").optional(),
                scalar("age", "Age class", FieldUnit::UnitlessIndex).optional(),
            ],

            outputs: ["undergrowth", "litter", "moss", "wet", "dry", "bare"]
                .into_iter()
                .map(|k| mask(k, k))
                .collect(),
            params: vec![
                ParamDef::float("litter_strength", "Litter strength", 1., 0., 2.),
                ParamDef::float("moss_strength", "Moss strength", 1., 0., 2.),
            ],
            gpu: false,
        })
    }
}
impl NodeKind for Ground {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn reach(&self, _: &EvalContext) -> Reach {
        Reach::Local(0.)
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let at = |key: &str, i: usize, default: f32| {
            ctx.input(key).map_or(default, |v| v.grid().data[i]).clamp(0., 1.)
        };
        let mut grids: Vec<_> = (0..6).map(|_| Grid::filled(ctx.spec, 0.)).collect();
        for i in 0..ctx.spec.len() {
            if i.is_multiple_of(4096) && ctx.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            let canopy = at("canopy", i, 0.);
            let light = at("light", i, 1.);
            let wet = at("moisture", i, 0.5);
            let age = ctx
                .input("age")
                .map_or(0.5, |v| (v.grid().data[i] / 4.).clamp(0., 1.));
            let under = at("undergrowth", i, 0.);
            let mut weights = [
                under * light,
                canopy * (0.25 + 0.75 * age) * ctx.f32("litter_strength"),
                wet * (1. - light) * ctx.f32("moss_strength"),
                wet * (1. - canopy) * (1. - under),
                (1. - wet) * (1. - canopy) * (1. - under),
                (1. - canopy) * (1. - under) * 0.25,
            ];
            let total: f32 = weights.iter().sum();
            if total <= 0. {
                weights[5] = 1.;
            }
            let total = weights.iter().sum::<f32>();
            for (grid, v) in grids.iter_mut().zip(weights) {
                grid.data[i] = v / total;
            }
        }
        let mut out = Outputs::new();
        for (key, grid) in ["undergrowth", "litter", "moss", "wet", "dry", "bare"]
            .into_iter()
            .zip(grids)
        {
            put_mask(&mut out, key, grid);
        }
        Ok(out)
    }
}
