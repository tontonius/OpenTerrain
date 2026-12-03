//! Erosion: hydraulic (stream power on Priority-Flood routing), thermal
//! (talus diffusion) and rock hardness, with fixed-order, deterministic passes.

pub mod fluvial;
pub mod hardness;
pub mod hydraulic;
pub mod multiscale;
pub mod sediments;
pub mod stream;
pub mod thermal;
pub mod transport;

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use crate::{Result, invalid};

/// Fixed order: west, east, north, south, then the diagonals north-west,
/// north-east, south-west, south-east. Missing neighbours refer to self; the
/// corresponding flux is always zero (closed boundaries).
#[inline]
pub(crate) fn neighbours(i: usize, width: usize, len: usize) -> [usize; 8] {
    let x = i % width;
    let (w, e) = (x > 0, x + 1 < width);
    let (n, s) = (i >= width, i + width < len);
    [
        if w { i - 1 } else { i },
        if e { i + 1 } else { i },
        if n { i - width } else { i },
        if s { i + width } else { i },
        if n && w { i - width - 1 } else { i },
        if n && e { i - width + 1 } else { i },
        if s && w { i + width - 1 } else { i },
        if s && e { i + width + 1 } else { i },
    ]
}
pub(crate) const OPPOSITE: [usize; 8] = [1, 0, 3, 2, 7, 6, 5, 4];

/// The terrain an erosion simulation works on, with its optional Strength and
/// Rock hardness masks, checked against the grid being computed.
pub struct Inputs<'a> {
    pub terrain: &'a Grid,
    pub strength: Option<&'a Grid>,
    pub hardness: Option<&'a Grid>,
    /// Distance to each of the [`neighbours`], metres.
    pub(crate) distance: [f32; 8],
    pub(crate) width: usize,
    pub(crate) len: usize,
}

impl<'a> Inputs<'a> {
    /// Check that every grid matches `spec` and holds finite values.
    pub fn new(
        spec: GridSpec,
        terrain: &'a Grid,
        strength: Option<&'a Grid>,
        hardness: Option<&'a Grid>,
    ) -> Result<Self> {
        if spec.width < 2
            || spec.height < 2
            || spec.width > 16384
            || spec.height > 16384
            || spec.origin_m.iter().any(|v| !v.is_finite())
            || spec.extent_m.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(invalid(
                "erosion needs a finite grid with at least two samples per axis",
            ));
        }
        for grid in [Some(terrain), strength, hardness].into_iter().flatten() {
            if grid.spec != spec || grid.data.len() != spec.len() {
                return Err(invalid("erosion input grids must match the evaluation grid"));
            }
            if grid.data.par_iter().any(|v| !v.is_finite() || v.abs() > 1.0e8) {
                return Err(invalid("erosion inputs must be finite and within +/-100 million"));
            }
        }
        let [dx, dy] = spec.cell_size_m().map(|v| v as f32);
        if !dx.is_finite() || !dy.is_finite() || dx < 0.01 || dy < 0.01 || dx > 1.0e8 || dy > 1.0e8 {
            return Err(invalid(
                "erosion cell spacing must be between 0.01 and 100 million metres",
            ));
        }
        Ok(Self {
            terrain,
            strength,
            hardness,
            distance: {
                let diag = (dx * dx + dy * dy).sqrt();
                [dx, dx, dy, dy, diag, diag, diag, diag]
            },
            width: spec.width as usize,
            len: spec.len(),
        })
    }
    #[inline]
    pub(crate) fn strength(&self, i: usize) -> f32 {
        self.strength.map_or(1.0, |g| g.data[i].clamp(0.0, 1.0))
    }
    #[inline]
    pub(crate) fn softness(&self, i: usize) -> f32 {
        1.0 - self.hardness.map_or(0.0, |g| g.data[i].clamp(0.0, 1.0))
    }
}

/// Number and length of time steps no longer than `max_dt`.
pub(crate) fn time_steps(duration: f64, max_dt: f32) -> Result<(usize, f32)> {
    let steps = (duration / max_dt as f64).ceil().max(1.0);
    if steps > 100_000.0 {
        return Err(invalid(
            "erosion needs more than 100,000 steps; reduce duration or increase world extent",
        ));
    }
    Ok((steps as usize, (duration / steps) as f32))
}

/// Stable physical scale, not per-image min/max: output does not change contrast
/// when an unrelated region or resolution changes. Half saturation at `scale`.
pub(crate) fn depth_mask(spec: GridSpec, data: Vec<f32>, scale: f32) -> Grid {
    Grid { spec, data }.map(|v| v.max(0.0) / (scale + v.max(0.0)))
}
