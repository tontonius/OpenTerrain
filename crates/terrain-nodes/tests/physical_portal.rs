use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::{
    EvalContext, EvalOptions, FieldUnit, Grid, GridSpec, NodeKind, NodeSchema, Outputs, PortDef, PortType,
    Project, Reach, ScalarGrid, Tab, Value, evaluate_node,
};

struct Temperature(NodeSchema);

impl Temperature {
    fn new() -> Self {
        Self(NodeSchema {
            type_id: "test.temperature".into(),
            type_version: 1,
            label: "Temperature".into(),
            category: "Test".into(),
            description: String::new(),
            inputs: vec![],
            outputs: vec![
                PortDef::new("out", "Temperature", PortType::ScalarField).with_unit(FieldUnit::Celsius),
            ],
            params: vec![],
            gpu: false,
        })
    }
}

impl NodeKind for Temperature {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        Ok(Outputs::from([(
            "out".into(),
            Value::Scalar(Arc::new(ScalarGrid::new(
                Grid::from_fn(ctx.spec, |x, _| x as f32 - 20.0),
                FieldUnit::Celsius,
            ))),
        )]))
    }

    fn reach(&self, _ctx: &EvalContext) -> Reach {
        Reach::Local(0.0)
    }
}

#[test]
fn physical_portal_preserves_raw_samples_and_unit() {
    let mut registry = terrain_nodes::registry();
    registry.register(Temperature::new());
    let mut project = Project::default();
    let source = project
        .graph
        .add_node(&registry, "test.temperature", [0.0, 0.0])
        .unwrap();
    let portal = project
        .graph
        .add_portal(&registry, &source, "out", Tab::Vegetation, [100.0, 0.0])
        .unwrap();
    assert_eq!(
        project.graph.node(&portal).unwrap().type_id,
        "portal.scalar.celsius"
    );
    let spec = GridSpec::new(5, 5, [0.0, 0.0], [40.0, 40.0]);
    let direct = evaluate_node(
        &project.graph,
        &registry,
        &project.world,
        spec,
        &source,
        &EvalOptions::default(),
    )
    .unwrap();
    let through = evaluate_node(
        &project.graph,
        &registry,
        &project.world,
        spec,
        &portal,
        &EvalOptions::default(),
    )
    .unwrap();
    assert_eq!(through["out"].scalar().unwrap().unit, FieldUnit::Celsius);
    assert_eq!(direct["out"].samples(), through["out"].samples());
    assert_eq!(through["out"].samples()[0], -20.0);
}
