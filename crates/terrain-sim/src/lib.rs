//! # terrain-sim
//!
//! LibreTerrain's simulations: the process models behind the Simulate,
//! Data and Vegetation nodes. Each works on `terrain-field` grids and a
//! settings struct and knows nothing about nodes, schemas or the evaluator;
//! `terrain-nodes` wraps each one in a node.
//!
//! - [`erosion`]: hydraulic (stream power) and thermal erosion, rock hardness.
//! - [`hydrology`]: flow routing, drainage, flow, wetness, lakes and rivers.
//! - [`coast`]: sea level and beaches.
//! - [`climate`]: idealized annual temperature, growing degree-days and orographic precipitation.
//! - [`snow`]: snow cover.
//! - [`snowfield`]: thick snow built up in cascades: it flows, settles and buries the terrain.
//! - [`ecosystem`]: plant populations, debris and point scattering.
//!
//! Every simulation is deterministic: the same inputs give bit-identical
//! results on every machine and for any number of threads. Long ones report
//! progress and check for cancellation through a [`Monitor`].

pub mod biome;
pub mod climate;
pub mod coast;
mod common;
pub mod disturbance;
pub mod ecosystem;
pub mod erosion;
pub mod growth;
pub mod habitat;
pub mod hydrology;
pub mod insolation;
pub mod snow;
pub mod snowfield;
pub mod soil;
pub mod sun;

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

/// Why a simulation stopped.
#[derive(Debug, thiserror::Error)]
pub enum SimError {
    /// The [`Monitor`] asked to stop.
    #[error("cancelled")]
    Cancelled,
    /// The inputs can't be simulated (mismatched grids, non-finite values…).
    #[error("{0}")]
    Invalid(String),
    /// A setting is out of the range this simulation can handle.
    #[error("invalid value for parameter '{param}': {reason}")]
    InvalidParam { param: String, reason: String },
}

pub type Result<T> = std::result::Result<T, SimError>;

/// Progress reporting and cancellation for long simulations.
pub trait Monitor {
    /// True when the simulation should stop as soon as it can.
    fn is_cancelled(&self) -> bool {
        false
    }
    /// Progress of this simulation, 0..1.
    fn report(&self, _fraction: f32) {}
}

/// A [`Monitor`] that never cancels and ignores progress.
pub struct Unmonitored;

impl Monitor for Unmonitored {}

/// `Err(Cancelled)` once the monitor asks to stop.
pub(crate) fn check(monitor: &dyn Monitor) -> Result<()> {
    if monitor.is_cancelled() {
        Err(SimError::Cancelled)
    } else {
        Ok(())
    }
}

pub(crate) fn invalid(message: &str) -> SimError {
    SimError::Invalid(message.into())
}

/// Check the terrain is finite and matches `spec`.
pub fn check_terrain(spec: GridSpec, terrain: &Grid) -> Result<()> {
    if terrain.spec != spec || terrain.data.par_iter().any(|v| !v.is_finite() || v.abs() > 1.0e8) {
        return Err(invalid(
            "the terrain must be finite and match the evaluation grid",
        ));
    }
    Ok(())
}
