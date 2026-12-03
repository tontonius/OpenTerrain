//! # terrain-core
//!
//! The LibreTerrain terrain engine. This crate has **no Godot dependency**:
//! it owns the node graph, evaluation, caching and tiling, project files and
//! export writers. The Godot app is only a view onto it.
//!
//! Grids, point sets, the world definition, grid operations and seeds come
//! from `terrain-field` and are re-exported here under their usual paths.

pub mod assemble;
pub mod cache;
pub mod custom;
pub mod ecosystem;
pub mod error;
pub mod eval;
pub mod export;
pub mod gpu;
pub mod graph_fragment;
pub mod graph;
pub mod history;
pub mod import;
pub mod instances;
pub mod node;
pub mod params;
pub mod plant_export;
pub mod preset;
pub mod preview;
pub mod project;
pub mod search;
pub mod session;
pub mod snow;
pub mod species;
pub mod tiled;
pub mod water;

pub use terrain_field::{FieldUnit, ScalarGrid, grid, ops, points, scalar, seed, world};

pub use cache::{CacheStats, EvalCache};
pub use custom::{CustomNodeDef, Flattened};
pub use error::CoreError;
pub use eval::{EvalOptions, evaluate_node};
pub use gpu::{Gpu, GpuBuffer, GpuDevice, GpuField, GpuGrid, GpuStats, Kernel, Params};
pub use graph::{Frame, Graph, Link, NodeId, NodeInstance, Tab};
pub use graph_fragment::GraphFragment;
pub use grid::{ColorGrid, Grid, GridSpec};
pub use history::{EditState, History};
pub use node::{
    EvalContext, Field, NodeKind, NodeRegistry, NodeSchema, Outputs, PortDef, PortType, Reach, Upsample,
    Value, WorldPass,
};
pub use params::{Curve, Gradient, ParamDef, ParamKind, ParamValue, Polygon, Polygons, ShownWhen};
pub use points::{PlantAttributes, Point, PointSet};
pub use preview::ProjectPreview;
pub use project::Project;
pub use session::ProjectSession;
pub use tiled::evaluate_analysis_tiled;
pub use snow::{Snow, snow_over};
pub use water::{Water, WaterAppearance, water_over};
pub use world::World;

/// Version of the application/engine, written into project and build files.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
