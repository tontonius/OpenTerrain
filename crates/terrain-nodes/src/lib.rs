//! # terrain-nodes
//!
//! The LibreTerrain node library. Each node is one type implementing
//! [`terrain_core::NodeKind`]; [`registry`] lists them all.
//!
//! ## Adding a node
//!
//! 1. Write a struct with a `NodeSchema` (ports + parameters, sizes in metres).
//! 2. Implement `NodeKind::evaluate` using world positions from `ctx.spec`.
//! 3. Register it in [`registry`] and add a test. The editor UI is generated
//!    from the schema, so no Godot code is needed.
//!
//! A simulation (erosion, hydrology, ecosystems…) belongs in `terrain_sim`
//! as a function of grids and a settings struct; the node then only reads
//! its settings, calls it and wraps the results. Grid maths and noise shared
//! by nodes and simulations belong in `terrain_field`.

pub mod adjust;
pub mod aperture;
pub mod basic;
pub mod biome;
pub mod bomber;
pub mod climate;
pub mod colour;
pub mod colour_transport;
pub mod common;
pub mod data;
pub mod disturbance;
pub mod ecology;
pub mod erosion;
pub mod gpu_check;
pub mod ground;
pub mod insert;
pub mod instances;
pub mod island;
pub mod junction;
pub mod kernels;
pub mod lines;
pub mod noise;
pub mod primitives;
pub mod rocks;
pub mod rocky;
pub mod satmap;
pub mod soil;
pub mod stratify;
pub mod sun;
pub mod mountain;
pub mod terrain;
pub mod texture;
pub mod vegetation;
pub mod water;
pub mod workflow;

use terrain_core::NodeRegistry;

/// Every built-in node type.
pub fn registry() -> NodeRegistry {
    let mut r = NodeRegistry::new();
    r.register(biome::Biome::default());
    r.register(ecology::Simulation::default());
    r.register(ecology::MergePlants::default());
    r.register(ecology::Canopy::default());
    r.register(instances::Instances::default());
    r.register(ground::Ground::default());
    for cause in [
        terrain_sim::disturbance::Cause::Fire,
        terrain_sim::disturbance::Cause::Flood,
        terrain_sim::disturbance::Cause::Avalanche,
        terrain_sim::disturbance::Cause::Landslide,
        terrain_sim::disturbance::Cause::Grazing,
    ] {
        r.register(disturbance::Disturbance::new(cause));
    }
    // Primitives
    r.register(basic::Constant::default());
    r.register(primitives::Gradient::default());
    r.register(primitives::Cone::default());
    r.register(primitives::Hemisphere::default());
    r.register(primitives::Shape::default());
    r.register(primitives::Polygons::default());
    r.register(primitives::File::default());
    // Noise
    r.register(noise::Perlin::default());
    r.register(noise::Simplex::default());
    r.register(noise::ValueNoise::default());
    r.register(noise::Fbm::default());
    r.register(noise::Ridged::default());
    r.register(noise::Billow::default());
    r.register(noise::DomainWarp::default());
    r.register(noise::Voronoi::default());
    r.register(lines::LineNoise::default());
    // Terrain
    r.register(mountain::Mountain::default());
    r.register(terrain::Ridge::default());
    r.register(terrain::Canyon::default());
    r.register(terrain::Crater::default());
    r.register(terrain::Plateau::default());
    r.register(terrain::Dunes::default());
    // Adjust
    r.register(basic::Levels::default());
    r.register(adjust::CurveNode::default());
    r.register(adjust::Clamp::default());
    r.register(adjust::Invert::default());
    r.register(adjust::Terrace::default());
    r.register(stratify::FractalTerraces::default());
    r.register(stratify::Stratify::default());
    r.register(aperture::Aperture::default());
    // Surface
    r.register(rocks::RockNoise::default());
    r.register(rocky::Rocky::default());
    r.register(island::Island::default());
    r.register(bomber::Bomber::default());
    r.register(adjust::Blur::default());
    r.register(adjust::Sharpen::default());
    r.register(adjust::Transform::default());
    r.register(adjust::Warp::default());
    // Combine
    r.register(basic::Combine::default());
    r.register(insert::Insert::default());
    // Data
    r.register(data::HeightMask::default());
    r.register(data::Slope::default());
    r.register(data::Curvature::default());
    r.register(data::Aspect::default());
    r.register(sun::SunAspect::default());
    r.register(data::SelectRange::default());
    r.register(data::MaskCombine::default());
    r.register(data::Distance::default());
    r.register(climate::Climate::default());
    r.register(soil::Soil::default());
    r.register(water::Flow::default());
    r.register(water::Wetness::default());
    r.register(colour::Occlusion::default());
    r.register(erosion::RockHardness::default());
    // Simulate
    r.register(erosion::Hydraulic::default());
    r.register(erosion::Thermal::default());
    r.register(erosion::Sediments::default());
    r.register(erosion::Fluvial::default());
    r.register(erosion::Transport::default());
    r.register(erosion::Multiscale::default());
    r.register(erosion::Stream::default());
    r.register(water::Lakes::default());
    r.register(water::Rivers::default());
    r.register(water::Sea::default());
    r.register(water::Snow::default());
    r.register(water::Snowfield::default());
    // Colour
    r.register(texture::Texture::default());
    r.register(colour::Colourise::default());
    r.register(colour_transport::ColourTransport::default());
    r.register(satmap::SatMapNode::default());
    r.register(colour::Blend::default());
    r.register(colour::Layers::default());
    r.register(colour::Image::default());
    // Vegetation
    r.register(vegetation::Population::trees());
    r.register(vegetation::Population::shrubs());
    r.register(vegetation::Population::grass());
    r.register(vegetation::Debris::default());
    // Output
    r.register(colour::NormalMap::default());
    r.register(colour::Splat::default());
    r.register(vegetation::PackMasks::default());
    // Junctions
    for ty in [
        terrain_core::PortType::Heightfield,
        terrain_core::PortType::Mask,
        terrain_core::PortType::ColorMap,
    ] {
        r.register(junction::Junction::new(ty));
    }
    for unit in terrain_core::FieldUnit::ALL {
        r.register(junction::Junction::scalar(unit));
    }
    // Portals (between editor tabs)
    r.register(colour::Portal::new(terrain_core::PortType::Heightfield));
    r.register(colour::Portal::new(terrain_core::PortType::Mask));
    for unit in terrain_core::FieldUnit::ALL {
        r.register(colour::Portal::scalar(unit));
    }
    r
}
