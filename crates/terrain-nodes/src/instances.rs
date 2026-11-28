use crate::ecology::{mask, put_mask, put_scalar, scalar};
use std::sync::Arc;
use terrain_core::error::{CoreError, Result};
use terrain_core::instances::InstanceSettings;
use terrain_core::points::{PlantAttributes, PointSet};
use terrain_core::{
    EvalContext, FieldUnit, Grid, GridSpec, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value,
};
pub struct Instances(NodeSchema);
impl Default for Instances {
    fn default() -> Self {
        Self(NodeSchema {
            type_id: "vegetation.instances".into(),
            type_version: 1,
            label: "Plant Instances and LOD".into(),
            category: "Vegetation".into(),
            description:
                "Derive reproducible wind and size classes from physical plants. LOD is presentation \
only and never moves or removes ecosystem points. Thresholds are artistic choices."
                    .into(),

            inputs: vec![PortDef::new("plants", "Plants", PortType::PointSet).optional()],
            outputs: vec![
                mask("density", "Point density"),
                PortDef::new("points", "Plants", PortType::PointSet),
                scalar("size_class", "Size class", FieldUnit::UnitlessIndex),
                mask("wind", "Wind response"),
            ],

            params: vec![
                ParamDef::metres("analysis_detail_m", "Analysis detail", 16., 1., 1024.),
                ParamDef::metres("small_height_m", "Small / medium boundary", 2., 0., 100.),
                ParamDef::metres("large_height_m", "Medium / large boundary", 10., 0.01, 150.),
                ParamDef::metres("lod_near_m", "Near LOD distance", 100., 0., 100000.),
                ParamDef::metres("lod_far_m", "Far LOD distance", 500., 0.1, 100000.),
                ParamDef::float("wind_strength", "Wind response", 0.5, 0., 1.),
            ],
            gpu: false,
        })
    }
}
impl NodeKind for Instances {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn canonical_world_pass(&self) -> bool {
        true
    }
    fn world_spec(&self, ctx: &EvalContext) -> Option<GridSpec> {
        GridSpec::analysis_world(ctx.world, ctx.f64("analysis_detail_m")).ok()
    }
    fn upsample(&self, port: &PortDef) -> terrain_core::Upsample {
        if port.key == "size_class" {
            terrain_core::Upsample::Nearest
        } else {
            terrain_core::Upsample::Bilinear
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let settings = InstanceSettings {
            small_height_m: ctx.f32("small_height_m"),
            large_height_m: ctx.f32("large_height_m"),
            lod_near_m: ctx.f32("lod_near_m"),
            lod_far_m: ctx.f32("lod_far_m"),
            wind_strength: ctx.f32("wind_strength"),
        };
        settings.validate()?;
        let mut points = ctx
            .input("plants")
            .and_then(Value::points)
            .map_or_else(|| PointSet::new(ctx.spec, ""), |p| p.as_ref().clone());
        let mut classes = Grid::filled(ctx.spec, 0.);
        let mut wind = Grid::filled(ctx.spec, 0.);
        for i in 0..points.len() {
            if i.is_multiple_of(256) && ctx.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            let id = points.stable_id_at(i);
            let mut a = points.attributes_at(i).copied().unwrap_or(PlantAttributes {
                stable_id: id,
                ..Default::default()
            });
            a.wind_stiffness = Some(
                settings.wind_strength * ((terrain_core::seed::mix64(id) >> 40) as f32 / (1u32 << 24) as f32),
            );
            let p = points.get(i);
            let x = ctx
                .spec
                .column_at(f64::from(p.x_m))
                .round()
                .clamp(0., f64::from(ctx.spec.width - 1)) as usize;
            let y = ctx
                .spec
                .row_at(f64::from(p.y_m))
                .round()
                .clamp(0., f64::from(ctx.spec.height - 1)) as usize;
            let index = y * ctx.spec.width as usize + x;
            classes.data[index] = f32::from(settings.size_class(a.height_m));
            wind.data[index] = a.wind_stiffness.unwrap();
            if points.attributes.is_none() {
                points.attributes = Some(vec![None; points.len()]);
            }
            points.attributes.as_mut().unwrap()[i] = Some(a);
        }
        let mut out = Outputs::new();
        put_mask(
            &mut out,
            "density",
            points.rasterise(ctx.spec).map(|v| v.clamp(0., 1.)),
        );
        put_mask(&mut out, "wind", wind);
        put_scalar(&mut out, "size_class", classes, FieldUnit::UnitlessIndex);
        out.insert("points".into(), Value::Points(Arc::new(points)));
        Ok(out)
    }
}
