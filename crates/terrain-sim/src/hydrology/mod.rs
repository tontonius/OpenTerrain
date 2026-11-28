//! Hydrology: flow routing and the fixed drainage grid, and what is built on
//! them: flow accumulation, wetness, lakes and rivers.
//!
//! Drainage is computed on the fixed grid of [`drainage`], so it is the same
//! at every resolution; results are drawn back at full resolution.

pub mod drainage;
pub mod flow;
pub mod lakes;
pub mod rivers;
pub mod routing;
pub mod wetness;
