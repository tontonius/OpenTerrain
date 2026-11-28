//! # terrain-field
//!
//! The foundations every LibreTerrain crate shares: the world definition,
//! grids of samples tied to world extents (heightfields, masks, colour maps),
//! point sets, grid operations (blur, gradients, distance), seed hashing and
//! noise. No graph, no evaluator, no I/O.
//!
//! Every grid covers a fixed region of the world in metres, so the same
//! computation gives the same landscape at any resolution.

pub mod error;
pub mod grid;
pub mod noise;
pub mod ops;
pub mod points;
pub mod scalar;
pub mod seed;
pub mod world;

pub use error::FieldError;
pub use grid::{ColorGrid, Grid, GridSpec};
pub use points::{PlantAttributes, Point, PointSet};
pub use scalar::{FieldUnit, ScalarGrid};
pub use world::World;
