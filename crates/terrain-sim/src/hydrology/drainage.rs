//! The fixed drainage grid that keeps river-scale results the same at every
//! resolution: the terrain is low-pass filtered and resampled onto cells of
//! a fixed size in metres, simulated there, and brought back.

use terrain_field::{Grid, GridSpec};

use crate::hydrology::routing::{Routing, flat_jitter, route};

/// The simulation grid: the canonical grid with `detail_m` cells over the
/// region, so every resolution finer than twice the detail size computes
/// exactly the same drainage. Much coarser grids (quick previews) compute on
/// themselves.
pub fn simulation_spec(spec: GridSpec, detail_m: f64) -> GridSpec {
    let cell = spec.cell_size_m();
    if cell[0] >= 2.0 * detail_m && cell[1] >= 2.0 * detail_m {
        return spec;
    }
    let samples =
        |extent: f64| ((extent / detail_m).round() as u32 + 1).clamp(2, terrain_field::grid::MAX_RESOLUTION);
    let canonical = GridSpec::new(
        samples(spec.extent_m[0]),
        samples(spec.extent_m[1]),
        spec.origin_m,
        spec.extent_m,
    );
    if canonical.width == spec.width && canonical.height == spec.height {
        spec
    } else {
        canonical
    }
}

/// Resample onto `to` after a low-pass filter of half a `to` cell (in
/// metres), whatever the source resolution, so every resolution feeds the
/// simulation the same band-limited terrain.
pub fn resample(grid: &Grid, to: GridSpec) -> Grid {
    let smooth = terrain_field::ops::gaussian_blur(grid, 0.5 * to.cell_size_m()[0]);
    Grid::from_fn(to, |x, y| smooth.sample_bilinear_m(x, y))
}

/// Value of the nearest sample of `grid` to world position (x, y), for
/// categories and angles that must not be blended.
#[inline]
pub fn sample_nearest_m(grid: &Grid, x: f64, y: f64) -> f32 {
    let s = grid.spec;
    let [cx, cy] = s.cell_size_m();
    let i = libm::round((x - s.origin_m[0]) / cx).clamp(0.0, (s.width - 1) as f64) as usize;
    let j = libm::round((y - s.origin_m[1]) / cy).clamp(0.0, (s.height - 1) as f64) as usize;
    grid.data[j * s.width as usize + i]
}

/// Resampled 0..1 masks: snap values within rounding of 0 or 1, so a
/// uniform "fully hard" or "fully protected" map stays exactly that.
#[inline]
pub fn snap01(v: f32) -> f32 {
    if v < 1.0e-6 {
        0.0
    } else if v > 1.0 - 1.0e-6 {
        1.0
    } else {
        v
    }
}

/// The terrain on the drainage grid for `detail_m`, as f64 heights.
pub struct Drainage {
    pub spec: GridSpec,
    /// The drainage grid is the terrain's own grid.
    pub same: bool,
    pub heights: Vec<f64>,
}

impl Drainage {
    pub fn new(terrain: &Grid, detail_m: f64) -> Self {
        let spec = simulation_spec(terrain.spec, detail_m);
        let same = spec == terrain.spec;
        let grid = if same {
            terrain.clone()
        } else {
            resample(terrain, spec)
        };
        Self {
            spec,
            same,
            heights: grid.data.iter().map(|&v| v as f64).collect(),
        }
    }

    /// The drainage grid of a world pass: its terrain as it is.
    pub fn whole(terrain: &Grid) -> Self {
        Self {
            spec: terrain.spec,
            same: true,
            heights: terrain.data.iter().map(|&v| v as f64).collect(),
        }
    }

    pub fn size(&self) -> (usize, usize) {
        (self.spec.width as usize, self.spec.height as usize)
    }

    pub fn route(&self) -> Routing {
        let (w, h) = self.size();
        let [dx, dy] = self.spec.cell_size_m();
        route(&self.heights, &flat_jitter(self.heights.len()), w, h, dx, dy)
    }

    /// Back to the output grid `to`: bilinear for smooth values, nearest for
    /// categories and angles.
    pub fn to_output(&self, to: GridSpec, data: Vec<f32>, smooth: bool) -> Grid {
        let grid = Grid {
            spec: self.spec,
            data,
        };
        if self.same {
            return grid;
        }
        if smooth {
            Grid::from_fn(to, |x, y| grid.sample_bilinear_m(x, y))
        } else {
            Grid::from_fn(to, |x, y| sample_nearest_m(&grid, x, y))
        }
    }
}
