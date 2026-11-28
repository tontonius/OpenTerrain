//! Climate classification and transactional layered biome graph insertion.
use std::sync::Arc;
use terrain_core::error::{CoreError, Result};
use terrain_core::preset::SpeciesPreset;
use terrain_core::{
    EvalContext, FieldUnit, Grid, NodeKind, NodeRegistry, NodeSchema, Outputs, ParamValue, PortDef, PortType,
    Project, Reach, ScalarGrid, Tab, Value,
};
use terrain_sim::biome::BIOMES;

pub struct Biome(NodeSchema);
impl Default for Biome {
    fn default() -> Self {
        let mut outputs = vec![
            PortDef::new("biome", "Biome ID", PortType::ScalarField).with_unit(FieldUnit::UnitlessIndex),
        ];
        outputs.extend(BIOMES.iter().map(|name| PortDef::new(name, name, PortType::Mask)));
        Self(NodeSchema {
            type_id: "vegetation.biome".into(),
            type_version: 1,
            label: "Biome Classification".into(),
            category: "Vegetation".into(),

            description:
                "Approximate Whittaker climate zones. Boundary values are artistic estimates. Explicit \
Wetland overrides Alpine; climate alone cannot identify either habitat reliably."
                    .into(),

            inputs: vec![
                PortDef::new("temperature", "Annual temperature", PortType::ScalarField)
                    .with_unit(FieldUnit::Celsius),
                PortDef::new("precipitation", "Annual precipitation", PortType::ScalarField)
                    .with_unit(FieldUnit::MillimetresPerYear),
                PortDef::new("wetland", "Wetland override", PortType::Mask).optional(),
                PortDef::new("alpine", "Alpine override", PortType::Mask).optional(),
            ],
            outputs,
            params: vec![],
            gpu: false,
        })
    }
}
impl NodeKind for Biome {
    fn schema(&self) -> &NodeSchema {
        &self.0
    }
    fn reach(&self, _: &EvalContext) -> Reach {
        Reach::Local(0.)
    }
    fn upsample(&self, _: &PortDef) -> terrain_core::Upsample {
        terrain_core::Upsample::Nearest
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let t = ctx.input_scalar("temperature")?;
        let p = ctx.input_scalar("precipitation")?;
        let override_at = |key: &str, i: usize| ctx.input(key).is_some_and(|v| v.grid().data[i] >= 0.5);
        let mut ids = Grid::filled(ctx.spec, 0.);
        for (i, v) in ids.data.iter_mut().enumerate() {
            if i % 4096 == 0 && ctx.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            *v = terrain_sim::biome::classify(
                t.grid.data[i],
                p.grid.data[i],
                override_at("wetland", i),
                override_at("alpine", i),
            ) as f32;
        }
        let mut out = Outputs::new();
        for (i, name) in BIOMES.iter().enumerate() {
            out.insert(
                (*name).into(),
                Value::Mask(Arc::new(ids.map(|v| f32::from(v == (i + 1) as f32)))),
            );
        }
        out.insert(
            "biome".into(),
            Value::Scalar(Arc::new(ScalarGrid::new(ids, FieldUnit::UnitlessIndex))),
        );
        Ok(out)
    }
}

/// Preset filenames are part of bundle v1. Existing graph values are never
/// replaced; validation happens against a cloned graph before commit.
pub fn bundle_presets(climate: &str) -> Result<[&'static str; 3]> {
    Ok(match climate {
        "boreal" => [
            "black_spruce_boreal",
            "boreal_understory_group",
            "boreal_groundcover_group",
        ],
        "temperate_deciduous" => [
            "sugar_maple_deciduous",
            "temperate_deciduous_understory_group",
            "temperate_deciduous_groundcover_group",
        ],
        "mediterranean" => [
            "mediterranean_canopy_group",
            "california_sagebrush",
            "mediterranean_groundcover_group",
        ],
        "tropical_rainforest" => [
            "tropical_rainforest_canopy_group",
            "cacao_rainforest",
            "tropical_rainforest_groundcover_group",
        ],
        "savanna" => [
            "longleaf_pine_savanna",
            "savanna_understory_group",
            "savanna_groundcover_group",
        ],
        "desert" => [
            "honey_mesquite",
            "desert_understory_group",
            "desert_groundcover_group",
        ],
        "alpine" => [
            "alpine_canopy_group",
            "grayleaf_willow_alpine",
            "alpine_groundcover_group",
        ],
        "wetland" => [
            "wetland_canopy_group",
            "wetland_understory_group",
            "water_sedge_wetland",
        ],
        _ => return Err(CoreError::Preset(format!("unknown biome '{climate}'"))),
    })
}

pub fn insert_bundle(
    project: &mut Project,
    registry: &NodeRegistry,
    terrain: &str,
    port: &str,
    climate: &str,
    load: impl Fn(&str) -> Result<SpeciesPreset>,
) -> Result<Vec<String>> {
    let names = bundle_presets(climate)?;
    let presets = names.map(load);
    let mut graph = project.graph.clone();
    let offset = graph
        .nodes()
        .filter(|n| n.tab == Tab::Vegetation)
        .map(|n| n.pos[0] + 350.)
        .fold(0f32, f32::max);
    let mut ids = Vec::new();
    let mut add = |kind: &str, x: f32, y: f32| -> Result<String> {
        let id = graph.add_node(registry, kind, [x + offset, y])?;
        graph.set_tab(&id, Tab::Vegetation)?;
        Ok(id)
    };
    let climate_node = add("data.climate", 0., 0.)?;
    let sun = add("data.sun_aspect", 0., 400.)?;
    let soil = add("data.soil", 350., 400.)?;
    let classifier = add("vegetation.biome", 350., 0.)?;
    let (temperature, rain) = match climate {
        "boreal" => (2., 800.),
        "temperate_deciduous" => (12., 1200.),
        "mediterranean" => (16., 500.),
        "tropical_rainforest" => (26., 2200.),
        "savanna" => (25., 900.),
        "desert" => (25., 150.),
        "alpine" => (-2., 800.),
        _ => (12., 1200.),
    };
    graph.set_param(
        registry,
        &climate_node,
        "sea_level_temp_c",
        ParamValue::Float(temperature),
    )?;
    graph.set_param(registry, &climate_node, "base_precip_mm", ParamValue::Float(rain))?;
    for id in [&climate_node, &sun, &soil] {
        graph.connect(registry, terrain, port, id, "in")?;
    }
    graph.connect(registry, &climate_node, "temperature", &classifier, "temperature")?;
    graph.connect(
        registry,
        &climate_node,
        "precipitation",
        &classifier,
        "precipitation",
    )?;
    graph.connect(registry, &climate_node, "precipitation", &soil, "precipitation")?;
    ids.extend([
        climate_node.clone(),
        sun.clone(),
        soil.clone(),
        classifier.clone(),
    ]);
    if climate == "wetland" || climate == "alpine" {
        let wetland = graph.add_node(registry, "primitive.constant", [offset, 800.])?;
        graph.set_param(
            registry,
            &wetland,
            "height_m",
            ParamValue::Float(project.world.denormalise(1.) as f64),
        )?;
        graph.connect(registry, &wetland, "out", &classifier, climate)?;
        graph.set_tab(&wetland, Tab::Vegetation)?;
        ids.push(wetland);
    }
    let mut previous: Option<String> = None;
    for (i, preset) in presets.into_iter().enumerate() {
        let preset = preset?;
        let schema = registry
            .schema(&preset.node)
            .ok_or_else(|| CoreError::UnknownNodeType(preset.node.clone()))?;
        let (values, warnings) = preset.values_for(schema);
        if !warnings.is_empty() {
            return Err(CoreError::Preset(warnings.join("; ")));
        }
        let id = graph.add_node(
            registry,
            &preset.node,
            [offset + 750. + i as f32 * 350., i as f32 * 100.],
        )?;
        graph.set_tab(&id, Tab::Vegetation)?;
        for (key, value) in values {
            graph.set_param(registry, &id, &key, value)?;
        }
        graph.set_species_traits(&id, preset.traits)?;
        graph.connect(registry, terrain, port, &id, "in")?;
        graph.connect(registry, &classifier, climate, &id, "area")?;
        for (from, output, input) in [
            (&climate_node, "temperature", "temperature"),
            (&climate_node, "precipitation", "precipitation"),
            (&sun, "potential_radiation", "insolation"),
            (&soil, "soil_depth", "soil_depth"),
            (&soil, "soil_moisture", "soil_moisture"),
        ] {
            graph.connect(registry, from, output, &id, input)?;
        }
        if let Some(prev) = previous {
            graph.connect(registry, &prev, "occupied", &id, "occupied")?;
        }
        // No guessed biological response coefficients: saved preset values
        // remain authoritative; users can opt into the physical response UI.
        previous = Some(id.clone());
        ids.push(id);
    }
    // A saved graph contains the fully resolved preset values and source traits;
    // no library lookup during evaluation can silently alter a saved result.
    let members: Vec<_> = ids.iter().map(String::as_str).collect();
    graph.add_frame(
        Tab::Vegetation,
        &format!("{climate} biome bundle v1: {}", names.join(", ")),
        [offset - 30., -60.],
        [1850., 1100.],
        &members,
    );
    project.graph = graph;
    Ok(ids)
}

/// Bundled sources are compiled into the engine so headless clients and the editor agree.
pub fn bundled_preset(name: &str) -> Result<SpeciesPreset> {
    let text = match name {
        "alpine_canopy_group" => include_str!("../../../assets/examples/species/alpine_canopy_group.yaml"),
        "alpine_groundcover_group" => {
            include_str!("../../../assets/examples/species/alpine_groundcover_group.yaml")
        }
        "alpine_meadow" => include_str!("../../../assets/examples/species/alpine_meadow.yaml"),
        "alpine_rose" => include_str!("../../../assets/examples/species/alpine_rose.yaml"),
        "black_spruce_boreal" => include_str!("../../../assets/examples/species/black_spruce_boreal.yaml"),
        "boreal_groundcover_group" => {
            include_str!("../../../assets/examples/species/boreal_groundcover_group.yaml")
        }
        "boreal_understory_group" => {
            include_str!("../../../assets/examples/species/boreal_understory_group.yaml")
        }
        "cacao_rainforest" => include_str!("../../../assets/examples/species/cacao_rainforest.yaml"),
        "california_sagebrush" => include_str!("../../../assets/examples/species/california_sagebrush.yaml"),
        "coconut_palm" => include_str!("../../../assets/examples/species/coconut_palm.yaml"),
        "creosote_bush" => include_str!("../../../assets/examples/species/creosote_bush.yaml"),
        "desert_bunchgrass" => include_str!("../../../assets/examples/species/desert_bunchgrass.yaml"),
        "desert_groundcover_group" => {
            include_str!("../../../assets/examples/species/desert_groundcover_group.yaml")
        }
        "desert_understory_group" => {
            include_str!("../../../assets/examples/species/desert_understory_group.yaml")
        }
        "dwarf_mountain_pine" => include_str!("../../../assets/examples/species/dwarf_mountain_pine.yaml"),
        "european_beech" => include_str!("../../../assets/examples/species/european_beech.yaml"),
        "grayleaf_willow_alpine" => include_str!("../../../assets/examples/species/grayleaf_willow_alpine.yaml"),
        "hazel" => include_str!("../../../assets/examples/species/hazel.yaml"),
        "heather" => include_str!("../../../assets/examples/species/heather.yaml"),
        "honey_mesquite" => include_str!("../../../assets/examples/species/honey_mesquite.yaml"),
        "kapok" => include_str!("../../../assets/examples/species/kapok.yaml"),
        "longleaf_pine_savanna" => include_str!("../../../assets/examples/species/longleaf_pine_savanna.yaml"),
        "meadow_grass" => include_str!("../../../assets/examples/species/meadow_grass.yaml"),
        "mediterranean_canopy_group" => {
            include_str!("../../../assets/examples/species/mediterranean_canopy_group.yaml")
        }
        "mediterranean_groundcover_group" => {
            include_str!("../../../assets/examples/species/mediterranean_groundcover_group.yaml")
        }
        "norway_spruce" => include_str!("../../../assets/examples/species/norway_spruce.yaml"),
        "saguaro" => include_str!("../../../assets/examples/species/saguaro.yaml"),
        "savanna_groundcover_group" => {
            include_str!("../../../assets/examples/species/savanna_groundcover_group.yaml")
        }
        "savanna_understory_group" => {
            include_str!("../../../assets/examples/species/savanna_understory_group.yaml")
        }
        "scots_pine" => include_str!("../../../assets/examples/species/scots_pine.yaml"),
        "scree_boulders" => include_str!("../../../assets/examples/species/scree_boulders.yaml"),
        "silver_birch" => include_str!("../../../assets/examples/species/silver_birch.yaml"),
        "sugar_maple_deciduous" => include_str!("../../../assets/examples/species/sugar_maple_deciduous.yaml"),
        "swiss_stone_pine" => include_str!("../../../assets/examples/species/swiss_stone_pine.yaml"),
        "temperate_deciduous_groundcover_group" => {
            include_str!("../../../assets/examples/species/temperate_deciduous_groundcover_group.yaml")
        }
        "temperate_deciduous_understory_group" => {
            include_str!("../../../assets/examples/species/temperate_deciduous_understory_group.yaml")
        }
        "tropical_fern" => include_str!("../../../assets/examples/species/tropical_fern.yaml"),
        "tropical_rainforest_canopy_group" => {
            include_str!("../../../assets/examples/species/tropical_rainforest_canopy_group.yaml")
        }
        "tropical_rainforest_groundcover_group" => {
            include_str!("../../../assets/examples/species/tropical_rainforest_groundcover_group.yaml")
        }
        "water_sedge_wetland" => include_str!("../../../assets/examples/species/water_sedge_wetland.yaml"),
        "wetland_canopy_group" => include_str!("../../../assets/examples/species/wetland_canopy_group.yaml"),
        "wetland_understory_group" => {
            include_str!("../../../assets/examples/species/wetland_understory_group.yaml")
        }
        _ => {
            return Err(CoreError::Preset(format!(
                "unknown bundled species preset {name}"
            )));
        }
    };
    SpeciesPreset::parse(text)
}
