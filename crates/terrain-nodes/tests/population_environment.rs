mod support;

use std::collections::BTreeMap;
use support::registry;
use terrain_core::{EvalOptions, FieldUnit, GridSpec, ParamValue, Project, Value, evaluate_node};

fn setup() -> (Project, String, String) {
    let reg = registry();
    let mut p = Project::default();
    p.world.size_m = [512.0, 512.0];
    let terrain = p.graph.add_node(&reg, "primitive.cone", [0.0, 0.0]).unwrap();
    let population = p.graph.add_node(&reg, "vegetation.trees", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &population, "in").unwrap();
    p.graph
        .set_param(&reg, &population, "spacing_m", ParamValue::Float(40.0))
        .unwrap();
    (p, terrain, population)
}
fn out(p: &Project, id: &str) -> BTreeMap<String, Value> {
    evaluate_node(
        &p.graph,
        &registry(),
        &p.world,
        GridSpec::full_world(&p.world, 65).unwrap(),
        id,
        &EvalOptions::default(),
    )
    .unwrap()
}
fn response(p: &mut Project, id: &str, factor: &str) {
    let reg = registry();
    for (key, value) in [
        (
            format!("response_{factor}_mode"),
            ParamValue::Text("gaussian".into()),
        ),
        (format!("response_{factor}_optimum"), ParamValue::Float(0.0)),
        (format!("response_{factor}_tolerance"), ParamValue::Float(1.0)),
    ] {
        p.graph.set_param(&reg, id, &key, value).unwrap();
    }
}
fn scalar(p: &mut Project, id: &str, port: &str, unit: FieldUnit) {
    let reg = registry();
    let source = p
        .graph
        .add_node(&reg, &format!("test.scalar.{}", unit.key()), [0.0, 0.0])
        .unwrap();
    p.graph.connect(&reg, &source, "out", id, port).unwrap();
}
fn sample(o: &BTreeMap<String, Value>, port: &str) -> f32 {
    o[port].samples()[32 * 65 + 32]
}

#[test]
fn each_physical_factor_is_neutral_until_connected_then_affects_suitability() {
    for (port, factor, unit) in [
        ("temperature", "temperature", FieldUnit::Celsius),
        ("precipitation", "precipitation", FieldUnit::MillimetresPerYear),
        ("soil_depth", "soil_depth", FieldUnit::Metres),
        ("light", "light", FieldUnit::WattsPerSquareMetre),
        ("aspect", "aspect", FieldUnit::Degrees),
    ] {
        let (mut p, _, id) = setup();
        response(&mut p, &id, factor);
        let debug = format!("suitability_{factor}");
        let before = out(&p, &id);
        assert_eq!(sample(&before, &debug), 1.0, "{port} absent");
        scalar(&mut p, &id, port, unit);
        let after = out(&p, &id);
        let expected = (-0.125f32).exp();
        assert!((sample(&after, &debug) - expected).abs() < 1e-6, "{port}");
        assert_ne!(before["density"].samples(), after["density"].samples(), "{port}");
    }
}

#[test]
fn soil_moisture_precedes_water_only_in_opted_in_moisture_response() {
    let reg = registry();
    let (mut p, terrain, id) = setup();
    let soil = p.graph.add_node(&reg, "data.soil", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &soil, "in").unwrap();
    p.graph
        .set_param(&reg, &soil, "analysis_detail_m", ParamValue::Float(16.0))
        .unwrap();
    p.graph
        .connect(&reg, &soil, "soil_moisture", &id, "soil_moisture")
        .unwrap();
    let legacy = out(&p, &id);
    response(&mut p, &id, "moisture");
    let soil_only = out(&p, &id);
    let wet = p.graph.add_node(&reg, "data.wetness", [0.0, 0.0]).unwrap();
    p.graph.connect(&reg, &terrain, "out", &wet, "in").unwrap();
    p.graph.connect(&reg, &wet, "wetness", &id, "water").unwrap();
    let both = out(&p, &id);
    assert_eq!(
        soil_only["suitability_moisture"].samples(),
        both["suitability_moisture"].samples()
    );
    assert_eq!(soil_only["density"].samples(), both["density"].samples());
    assert_ne!(soil_only["water"].samples(), both["water"].samples());
    assert_ne!(legacy["density"].samples(), soil_only["density"].samples());
    // Disabling the soil response restores the legacy Water calculation.
    p.graph
        .set_param(
            &reg,
            &id,
            "response_moisture_mode",
            ParamValue::Text("legacy".into()),
        )
        .unwrap();
    let water_legacy = out(&p, &id);
    assert_ne!(water_legacy["density"].samples(), legacy["density"].samples());
}

#[test]
fn annual_insolation_converts_to_light_and_direct_light_has_precedence() {
    let (mut p, _, id) = setup();
    response(&mut p, &id, "light");
    scalar(
        &mut p,
        &id,
        "insolation",
        FieldUnit::MegajoulesPerSquareMetrePerYear,
    );
    let solar = out(&p, &id);
    let watts = 0.5f32 / 31.536;
    assert!((sample(&solar, "suitability_light") - (-0.5 * watts * watts).exp()).abs() < 1e-6);
    scalar(&mut p, &id, "light", FieldUnit::WattsPerSquareMetre);
    let direct = out(&p, &id);
    assert!((sample(&direct, "suitability_light") - (-0.125f32).exp()).abs() < 1e-6);
}

#[test]
fn combined_factors_identify_the_limiting_response() {
    let (mut p, _, id) = setup();
    let reg = registry();
    p.graph
        .set_param(&reg, &id, "height_max_m", ParamValue::Float(10000.0))
        .unwrap();
    p.graph
        .set_param(&reg, &id, "slope_max_deg", ParamValue::Float(90.0))
        .unwrap();
    p.graph
        .set_param(&reg, &id, "water_preference", ParamValue::Float(0.0))
        .unwrap();
    response(&mut p, &id, "temperature");
    response(&mut p, &id, "precipitation");
    scalar(&mut p, &id, "temperature", FieldUnit::Celsius);
    scalar(&mut p, &id, "precipitation", FieldUnit::MillimetresPerYear);
    let both = out(&p, &id);
    assert_eq!(sample(&both, "limiting_factor"), 4.0);
    assert!((sample(&both, "suitability_temperature") - (-0.125f32).exp()).abs() < 1e-6);
    assert!((sample(&both, "suitability_precipitation") - (-0.125f32).exp()).abs() < 1e-6);
}

#[test]
fn climate_soil_and_sun_feed_population_together() {
    let reg = registry();
    let (mut p, terrain, id) = setup();
    let climate = p.graph.add_node(&reg, "data.climate", [0.0, 0.0]).unwrap();
    let soil = p.graph.add_node(&reg, "data.soil", [0.0, 0.0]).unwrap();
    let sun = p.graph.add_node(&reg, "data.sun_aspect", [0.0, 0.0]).unwrap();
    for node in [&climate, &soil, &sun] {
        p.graph.connect(&reg, &terrain, "out", node, "in").unwrap();
    }
    p.graph
        .connect(&reg, &climate, "precipitation", &soil, "precipitation")
        .unwrap();
    for (from, source_port, input) in [
        (&climate, "temperature", "temperature"),
        (&climate, "precipitation", "precipitation"),
        (&soil, "soil_depth", "soil_depth"),
        (&soil, "soil_moisture", "soil_moisture"),
        (&sun, "potential_radiation", "insolation"),
        (&sun, "aspect", "aspect"),
    ] {
        p.graph.connect(&reg, from, source_port, &id, input).unwrap();
    }
    for factor in [
        "temperature",
        "precipitation",
        "soil_depth",
        "moisture",
        "light",
        "aspect",
    ] {
        p.graph
            .set_param(
                &reg,
                &id,
                &format!("response_{factor}_mode"),
                ParamValue::Text("gaussian".into()),
            )
            .unwrap();
    }
    let a = out(&p, &id);
    assert!(
        a.values().all(|v| v.samples().iter().all(|n| n.is_finite())),
        "all environmental outputs finite"
    );
    for factor in ["temperature", "precipitation", "soil_depth", "moisture", "light"] {
        assert!(
            a[&format!("suitability_{factor}")]
                .samples()
                .iter()
                .any(|&n| n < 1.0),
            "{factor} responds"
        );
    }
    assert!(
        a["suitability_aspect"].samples().iter().any(|&n| n < 1.0),
        "aspect responds on slopes"
    );
    let b = out(&p, &id);
    for key in ["density", "points", "suitability_light", "limiting_factor"] {
        assert_eq!(a[key].samples(), b[key].samples(), "{key} deterministic");
    }
}
