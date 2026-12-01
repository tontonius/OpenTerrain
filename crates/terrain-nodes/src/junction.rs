//! Junction: a pass-through point that downstream wires gather at, so their
//! common source can be swapped in one place.

use terrain_core::error::{CoreError, Result};
use terrain_core::graph::junction_type;
use terrain_core::{EvalContext, FieldUnit, NodeKind, NodeSchema, Outputs, PortDef, PortType};

/// One junction type per port type (and per unit for scalar fields). The
/// editor picks the one matching the source, so users never choose.
pub struct Junction {
    schema: NodeSchema,
}

impl Junction {
    pub fn new(ty: PortType) -> Self {
        let id = junction_type(ty, None).expect("grid types have junctions");
        Self::build(id, PortDef::new("in", "Source", ty), PortDef::new("out", "Out", ty))
    }

    pub fn scalar(unit: FieldUnit) -> Self {
        Self::build(
            junction_type(PortType::ScalarField, Some(unit)).expect("units have junctions"),
            PortDef::new("in", "Source", PortType::ScalarField).with_unit(unit),
            PortDef::new("out", "Out", PortType::ScalarField).with_unit(unit),
        )
    }

    fn build(type_id: String, input: PortDef, output: PortDef) -> Self {
        Self {
            schema: NodeSchema {
                type_id,
                type_version: 1,
                label: "Junction".into(),
                category: "Utility".into(),
                description: "Passes its input through unchanged. Gather several wires here, then drop \
                              a different source onto the junction to swap it for all of them at once."
                    .into(),
                inputs: vec![input],
                outputs: vec![output],
                params: vec![],
                gpu: false,
            },
        }
    }
}

impl NodeKind for Junction {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        // Values are shared, so passing one through copies nothing, even on the GPU.
        let v = ctx.input("in").cloned().ok_or_else(|| CoreError::MissingInput {
            node: ctx.node_id.into(),
            port: "in".into(),
        })?;
        Ok(Outputs::from([("out".to_string(), v)]))
    }
}
