//! Reproducible, modest ecological workflow shared by the example and MCP.
use terrain_core::error::Result;
use terrain_core::{NodeRegistry, ParamValue, Project, Tab};
use terrain_sim::growth::Species;

pub fn ecological_valley(registry: &NodeRegistry) -> Result<Project> {
    let mut p = Project::default();
    p.world.size_m = [1024., 1024.];
    p.world.height_range_m = [-50., 1400.];
    p.world.seed = 202603;
    let hill = p.graph.add_node(registry, "terrain.mountain", [0., 0.])?;
    for (key, value) in [("height_m", 900.), ("radius_m", 450.), ("roughness", 0.35)] {
        p.graph
            .set_param(registry, &hill, key, ParamValue::Float(value))?;
    }
    let ids = crate::biome::insert_bundle(
        &mut p,
        registry,
        &hill,
        "out",
        "temperate_deciduous",
        crate::biome::bundled_preset,
    )?;
    let (climate, soil) = (&ids[0], &ids[2]);
    let populations = &ids[ids.len() - 3..];
    for (index, id) in populations.iter().enumerate() {
        p.graph.set_param(
            registry,
            id,
            "spacing_m",
            ParamValue::Float([24., 18., 14.][index]),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_temperature_mode",
            ParamValue::Text("gaussian".into()),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_temperature_optimum",
            ParamValue::Float([12., 10., 14.][index]),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_temperature_tolerance",
            ParamValue::Float(12.),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_moisture_mode",
            ParamValue::Text("gaussian".into()),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_moisture_optimum",
            ParamValue::Float([0.65, 0.6, 0.5][index]),
        )?;
        p.graph.set_param(
            registry,
            id,
            "response_moisture_tolerance",
            ParamValue::Float(0.4),
        )?;
    }
    let merge = p
        .graph
        .add_node(registry, "vegetation.merge_plants", [1900., 300.])?;
    p.graph.set_tab(&merge, Tab::Vegetation)?;
    for (id, port) in populations.iter().zip(["a", "b", "c"]) {
        p.graph.connect(registry, id, "points", &merge, port)?;
    }
    let sim = p
        .graph
        .add_node(registry, "vegetation.ecosystem", [2250., 300.])?;
    p.graph.set_tab(&sim, Tab::Vegetation)?;
    p.graph.connect(registry, &hill, "out", &sim, "in")?;
    p.graph.connect(registry, &merge, "points", &sim, "initial")?;
    p.graph
        .connect(registry, climate, "temperature", &sim, "temperature")?;
    p.graph
        .connect(registry, climate, "growing_season", &sim, "growing_season")?;
    p.graph
        .connect(registry, soil, "soil_moisture", &sim, "moisture")?;
    let config: Vec<_> = populations
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let node = p.graph.node(id).expect("created population");
            let schema = registry.schema(&node.type_id).expect("population schema");
            let name = node
                .params
                .get("species")
                .unwrap_or(&schema.param("species").unwrap().default)
                .as_str()
                .unwrap()
                .to_string();
            Species {
                name,
                maximum_height_m: [25., 3., 1.][i],
                canopy_radius_m: [5., 1.2, 0.4][i],
                lifespan_yr: [120., 35., 15.][i],
                growth_rate_m_per_yr: [0.65, 0.4, 0.25][i],
                maturity_yr: [15., 5., 2.][i],
                shade_tolerance: [0.5, 0.85, 0.65][i],
                drought_tolerance: [0.4, 0.5, 0.6][i],
                optimum_temperature_c: [12., 10., 14.][i],
                temperature_tolerance_c: 12.,
                source: String::new(),
                estimated: true,
            }
        })
        .collect();
    p.graph.set_param(
        registry,
        &sim,
        "species_config",
        ParamValue::Text(serde_json::to_string(&config)?),
    )?;
    p.graph.set_param(registry, &sim, "years", ParamValue::Int(8))?;
    p.graph
        .set_param(registry, &sim, "seeds_per_parent", ParamValue::Int(1))?;
    p.graph
        .set_param(registry, &sim, "dispersal_m", ParamValue::Float(20.))?;
    p.graph
        .set_param(registry, &sim, "treeline", ParamValue::Bool(true))?;
    p.graph
        .set_param(registry, &sim, "max_plants", ParamValue::Int(50_000))?;
    let ignition = p.graph.add_node(registry, "primitive.shape", [1500., 1000.])?;
    for (key, value) in [
        ("size_m", 140.),
        ("height_m", 1400.),
        ("base_m", -50.),
        ("falloff_m", 30.),
    ] {
        p.graph
            .set_param(registry, &ignition, key, ParamValue::Float(value))?;
    }
    let fire = p.graph.add_node(registry, "simulate.fire", [1900., 1000.])?;
    p.graph.connect(registry, &hill, "out", &fire, "in")?;
    p.graph.connect(registry, &ignition, "out", &fire, "trigger")?;
    p.graph
        .connect(registry, &populations[0], "density", &fire, "fuel")?;
    p.graph.set_param(registry, &fire, "steps", ParamValue::Int(4))?;
    p.graph
        .set_param(registry, &fire, "event_year", ParamValue::Int(5))?;
    p.graph
        .connect(registry, &fire, "severity", &sim, "disturbance")?;
    p.graph
        .set_param(registry, &fire, "observation_year", ParamValue::Int(8))?;
    let event_date = p.graph.add_node(registry, "portal.scalar.years", [2200., 900.])?;
    p.graph.set_tab(&event_date, Tab::Vegetation)?;
    p.graph
        .connect(registry, &fire, "event_year", &event_date, "in")?;
    p.graph
        .connect(registry, &event_date, "out", &sim, "event_year")?;
    let instances = p
        .graph
        .add_node(registry, "vegetation.instances", [2600., 300.])?;
    p.graph.set_tab(&instances, Tab::Vegetation)?;
    p.graph.connect(registry, &sim, "points", &instances, "plants")?;
    let ground = p
        .graph
        .add_node(registry, "vegetation.ground_layers", [2600., 800.])?;
    p.graph.set_tab(&ground, Tab::Vegetation)?;
    for (from, port, input) in [
        (&sim, "canopy_cover", "canopy"),
        (&sim, "light_at_ground", "light"),
        (&sim, "age_class", "age"),
        (soil, "soil_moisture", "moisture"),
        (&populations[2], "density", "undergrowth"),
    ] {
        p.graph.connect(registry, from, port, &ground, input)?;
    }
    let base = p.graph.add_node(registry, "colour.colourise", [400., 0.])?;
    p.graph.set_tab(&base, Tab::Colour)?;
    p.graph.connect(registry, &hill, "out", &base, "in")?;
    let moss = p.graph.add_node(registry, "colour.colourise", [400., 400.])?;
    p.graph.set_tab(&moss, Tab::Colour)?;
    p.graph
        .set_param(registry, &moss, "preset", ParamValue::Text("grass".into()))?;
    p.graph.connect(registry, &ground, "moss", &moss, "in")?;
    let colour = p.graph.add_node(registry, "colour.layers", [800., 0.])?;
    p.graph.set_tab(&colour, Tab::Colour)?;
    p.graph.connect(registry, &base, "out", &colour, "base")?;
    p.graph.connect(registry, &moss, "out", &colour, "color_1")?;
    p.graph.connect(registry, &ground, "moss", &colour, "mask_1")?;
    let splat = p.graph.add_node(registry, "output.splat", [800., 400.])?;
    p.graph.set_tab(&splat, Tab::Colour)?;
    for (key, port) in ["undergrowth", "litter", "moss", "wet", "dry", "bare"]
        .iter()
        .zip(1..)
    {
        p.graph
            .connect(registry, &ground, key, &splat, &format!("layer_{port}"))?;
    }
    for (node, port, format) in [
        (&hill, "out", "exr32"),
        (&instances, "points", "json_attributed"),
        (&instances, "points", "exr_points"),
        (&sim, "canopy_height", "exr32"),
        (&sim, "light_at_ground", "png16"),
        (soil, "soil_moisture", "png16"),
        (&colour, "out", "png8"),
        (&splat, "weights_1_4", "png8"),
    ] {
        p.set_export(node, port, format, true)?;
    }
    p.build.resolution = 513;
    p.ui = serde_json::json!({"viewed_node":instances,"viewed_port":"points","graph_tab":"vegetation","preview_resolution":512});
    let vegetation: Vec<_> = p
        .graph
        .nodes()
        .filter(|n| n.tab == Tab::Vegetation)
        .map(|n| n.id.clone())
        .collect();
    let members: Vec<_> = vegetation.iter().map(String::as_str).collect();
    p.graph.add_frame(
        Tab::Vegetation,
        "Ecological valley v1 — numeric plant traits are illustrative estimates",
        [-50., -70.],
        [3100., 1400.],
        &members,
    );
    Ok(p)
}
