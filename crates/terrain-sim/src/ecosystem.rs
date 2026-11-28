//! Vegetation: Trees, Shrubs and Grass populations, and Debris / Rocks.
//!
//! A population turns the terrain (and optional water, snow, allowed-area and
//! Occupied masks) into a density mask using three factors: growth /
//! health, inhibitors and dead zones. Multiplying per-factor suitabilities
//! (slope, altitude, moisture, relative height) is the habitat model of
//! Hammes 2001, "Modeling of ecosystems as a data source for real-time
//! terrain rendering" (see also Deussen et al. 1998, "Realistic modeling and
//! rendering of plant ecosystems", SIGGRAPH). Points are then sampled from the density
//! with a minimum spacing in metres. Candidate points sit on a grid of cells
//! fixed in the world, and every random choice is seeded from a cell's world
//! coordinates, so points don't move when the resolution changes.

use crate::habitat::{self, Combination, HabitatResponses, ResponseMode};
use rayon::prelude::*;
use terrain_field::ops::{gaussian_blur, slope_degrees, smoothstep, soft_range};
use terrain_field::seed::{derive, mix64};
use terrain_field::{Grid, Point, PointSet, ScalarGrid};

use crate::{Monitor, Result, SimError, check};
use terrain_field::noise::{self as basis, Basis};

/// Most candidate cells a population may sample (one per `spacing / √2`
/// square of the world): keeps memory for the points pass under ~350 MB.
pub const MAX_POINT_CELLS: u64 = 40_000_000;

/// Scale over which the terrain is compared with its surroundings to find
/// valleys (wetter) and peaks and ridges, in metres.
pub const RELIEF_SIGMA_M: f64 = 120.0;
/// Blur (metres) spreading steep ground into its dead-zone run-out.
pub const DEAD_RUNOUT_SIGMA_M: f64 = 25.0;
/// Blur (metres) of an earlier population for "grow near".
pub const NEAR_SIGMA_M: f64 = 40.0;
/// Height below (or above) the surroundings that counts as fully a valley
/// (or a ridge), in metres.
const RELIEF_RANGE_M: f32 = 40.0;

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// A random number in 0..1 for candidate cell `(ci, cj)`, stream `k`.
#[inline]
fn cell_random(seed: u64, ci: i64, cj: i64, k: u64) -> f64 {
    let h = mix64(
        mix64(seed ^ (ci as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ (cj as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
            ^ k.wrapping_mul(0xd6e8_feb8_6659_fd93),
    );
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// Perlin fBm remapped to about 0..1.
#[inline]
fn noise01(x: f64, y: f64, size_m: f64, seed: u64, octaves: u32) -> f32 {
    let n = basis::fbm(Basis::Perlin, x / size_m, y / size_m, seed, octaves, 2.0, 0.5);
    (0.5 + 0.5 * n).clamp(0.0, 1.0) as f32
}

/// Patch factor: 1 with `patches` = 0, clumps and clearings as it rises.
fn patch_factor(amount: f32, x: f64, y: f64, size_m: f64, seed: u64) -> f32 {
    if amount <= 0.0 {
        return 1.0;
    }
    let n = noise01(x, y, size_m, derive(seed, 1), 3);
    lerp(1.0, smoothstep(0.35, 0.65, n), amount)
}

/// Height relative to the surroundings: > 0 on peaks and ridges, < 0 in
/// valleys, in units of [`RELIEF_RANGE_M`].
fn relief(height: &Grid) -> Grid {
    let blurred = gaussian_blur(height, RELIEF_SIGMA_M);
    height.map_indexed(|i, h| (h - blurred.data[i]) / RELIEF_RANGE_M)
}

// ---- point sampling -----------------------------------------------------------

/// Settings for [`scatter`].
pub struct Scatter<'a> {
    pub spacing_m: f64,
    pub rotation_deg: (f32, f32),
    pub scale: (f32, f32),
    pub species: &'a str,
    pub seed: u64,
}

/// Poisson-disk style points from a density mask: at most one point per
/// world-fixed cell of `spacing / √2` (the background grid of Bridson 2007,
/// "Fast Poisson disk sampling in arbitrary dimensions"), kept with probability equal to the
/// density there and moved (up to three tries) to stay `spacing` metres
/// from every other point. Cells are handled in nine interleaved phases (the
/// phase groups of Wei 2008, "Parallel Poisson disk sampling") so
/// cells handled together are too far apart to conflict: the result is the
/// same for any number of threads. Heights come from `height`.
pub fn scatter(density: &Grid, height: &Grid, s: &Scatter, monitor: &dyn Monitor) -> Result<PointSet> {
    let spec = density.spec;
    let r = s.spacing_m.max(0.01);
    let cell = r / std::f64::consts::SQRT_2;
    let x_end = spec.origin_m[0] + spec.extent_m[0];
    let y_end = spec.origin_m[1] + spec.extent_m[1];
    let (ci0, cj0) = (
        (spec.origin_m[0] / cell).floor() as i64,
        (spec.origin_m[1] / cell).floor() as i64,
    );
    let (ci1, cj1) = ((x_end / cell).floor() as i64, (y_end / cell).floor() as i64);
    let (nx, ny) = ((ci1 - ci0 + 1) as usize, (cj1 - cj0 + 1) as usize);
    if nx as u64 * ny as u64 > MAX_POINT_CELLS {
        return Err(SimError::InvalidParam {
            param: "spacing_m".into(),
            reason: format!(
                "a spacing of {r} m needs {:.0} million candidate points over this world; the most is {} \
                 million. Raise the spacing.",
                (nx * ny) as f64 / 1.0e6,
                MAX_POINT_CELLS / 1_000_000
            ),
        });
    }
    // Offset of each cell's point inside the cell (0..1 each way); NaN = none.
    let mut slots = vec![[f32::NAN; 2]; nx * ny];
    let r2 = r * r;
    for phase in 0..9usize {
        check(monitor)?;
        // Phases by world cell, so a tile of the world gives the same points.
        let (px, py) = (phase as i64 % 3, phase as i64 / 3);
        let (px, py) = (
            (px - ci0).rem_euclid(3) as usize,
            (py - cj0).rem_euclid(3) as usize,
        );
        let slots_ref = &slots;
        let placed: Vec<(usize, [f32; 2])> = (py..ny)
            .step_by(3)
            .collect::<Vec<_>>()
            .par_iter()
            .flat_map_iter(|&ly| {
                (px..nx).step_by(3).filter_map(move |lx| {
                    let (ci, cj) = (ci0 + lx as i64, cj0 + ly as i64);
                    let (cx, cy) = ((ci as f64 + 0.5) * cell, (cj as f64 + 0.5) * cell);
                    let d = density.sample_bilinear_m(
                        cx.clamp(spec.origin_m[0], x_end),
                        cy.clamp(spec.origin_m[1], y_end),
                    );
                    if cell_random(s.seed, ci, cj, 0) >= d as f64 {
                        return None;
                    }
                    for attempt in 0..3u64 {
                        let fx = cell_random(s.seed, ci, cj, 1 + 2 * attempt);
                        let fy = cell_random(s.seed, ci, cj, 2 + 2 * attempt);
                        let (x, y) = ((ci as f64 + fx) * cell, (cj as f64 + fy) * cell);
                        if x < spec.origin_m[0] || x > x_end || y < spec.origin_m[1] || y > y_end {
                            continue;
                        }
                        let clear = (-2i64..=2).all(|dj| {
                            (-2i64..=2).all(|di| {
                                if (di == 0 && dj == 0) || (di.abs() == 2 && dj.abs() == 2) {
                                    return true;
                                }
                                let (ni, nj) = (lx as i64 + di, ly as i64 + dj);
                                if ni < 0 || nj < 0 || ni >= nx as i64 || nj >= ny as i64 {
                                    return true;
                                }
                                let o = slots_ref[nj as usize * nx + ni as usize];
                                if o[0].is_nan() {
                                    return true;
                                }
                                let ox = ((ci + di) as f64 + o[0] as f64) * cell;
                                let oy = ((cj + dj) as f64 + o[1] as f64) * cell;
                                (ox - x) * (ox - x) + (oy - y) * (oy - y) >= r2
                            })
                        });
                        if clear {
                            return Some((ly * nx + lx, [fx as f32, fy as f32]));
                        }
                    }
                    None
                })
            })
            .collect();
        for (i, o) in placed {
            slots[i] = o;
        }
    }

    let mut points = PointSet::new(spec, s.species);
    let (rot0, rot1) = s.rotation_deg;
    let (sc0, sc1) = s.scale;
    for (idx, o) in slots.iter().enumerate() {
        if o[0].is_nan() {
            continue;
        }
        let (ci, cj) = (ci0 + (idx % nx) as i64, cj0 + (idx / nx) as i64);
        let x = (ci as f64 + o[0] as f64) * cell;
        let y = (cj as f64 + o[1] as f64) * cell;
        let rotation = lerp(rot0, rot1, cell_random(s.seed, ci, cj, 10) as f32).rem_euclid(360.0);
        points.push(Point {
            x_m: x as f32,
            y_m: y as f32,
            z_m: height.sample_bilinear_m(x, y),
            rotation_deg: rotation,
            scale: lerp(sc0, sc1, cell_random(s.seed, ci, cj, 11) as f32),
            species: 0,
        });
    }
    Ok(points)
}

/// How far [`scatter`] reads: each of its nine phases looks two background
/// cells (of `spacing / √2`) further, and a point may move within its cell.
pub fn scatter_reach(spacing_m: f64) -> f64 {
    let cell = spacing_m.max(0.01) / std::f64::consts::SQRT_2;
    (9.0 * 2.0 + 2.0) * cell
}

/// Point settings shared by populations and debris.
pub struct PointSettings {
    /// Minimum distance between two points.
    pub spacing_m: f64,
    pub rotation_min_deg: f32,
    pub rotation_max_deg: f32,
    pub scale_min: f32,
    pub scale_max: f32,
    /// Species name written with every point ("plant" if empty).
    pub species: String,
}

/// Points for `density` with `p`; `seed` is the node's seed.
fn points(
    density: &Grid,
    height: &Grid,
    p: &PointSettings,
    seed: u64,
    monitor: &dyn Monitor,
) -> Result<PointSet> {
    let species = if p.species.is_empty() {
        "plant".to_string()
    } else {
        p.species.clone()
    };
    let (s0, s1) = (p.scale_min, p.scale_max);
    scatter(
        density,
        height,
        &Scatter {
            spacing_m: p.spacing_m,
            rotation_deg: (p.rotation_min_deg, p.rotation_max_deg),
            scale: (s0.min(s1), s0.max(s1)),
            species: &species,
            seed: derive(seed, 7),
        },
        monitor,
    )
}

// ---- populations: Trees, Shrubs, Grass -------------------------------------------

/// How a population treats ground taken by earlier ones.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Occupied {
    Avoid,
    Intermingle,
    Near,
}

/// Settings, as on the Trees, Shrubs and Grass nodes (Coverage is passed
/// per cell to [`population`]).
pub struct PopulationSettings {
    pub health: f32,
    pub water_preference: f32,
    pub spread_m: f64,
    pub patches: f32,
    pub patch_size_m: f64,
    pub randomness: f32,
    pub slope_min_deg: f32,
    pub slope_max_deg: f32,
    pub slope_falloff_deg: f32,
    pub height_min_m: f32,
    pub height_max_m: f32,
    pub height_falloff_m: f32,
    pub avoid_peaks: f32,
    pub snow_tolerance: f32,
    pub occupied_mode: Occupied,
    pub occupied_strength: f32,
    pub dead_zones: f32,
    pub dead_slope_deg: f32,
    pub points: PointSettings,
    pub responses: HabitatResponses,
}

/// A population's optional input masks.
pub struct Masks<'a> {
    pub water: Option<&'a Grid>,
    pub snow: Option<&'a Grid>,
    pub area: Option<&'a Grid>,
    pub occupied: Option<&'a Grid>,
    pub temperature: Option<&'a ScalarGrid>,
    pub precipitation: Option<&'a ScalarGrid>,
    pub soil_depth: Option<&'a ScalarGrid>,
    pub soil_moisture: Option<&'a Grid>,
    pub light: Option<&'a ScalarGrid>,
    pub insolation: Option<&'a ScalarGrid>,
    pub aspect: Option<&'a ScalarGrid>,
}

/// A population's outputs.
pub struct Population {
    pub density: Grid,
    pub points: PointSet,
    pub dead_zones: Grid,
    /// Ground taken, including earlier populations, for chaining.
    pub occupied: Grid,
    /// The water signal the population responded to.
    pub water: Grid,
    /// Factor suitability in stable `habitat::FACTORS` order; 1 for missing.
    pub factors: [Grid; 8],
    /// Limiting factor id: 0 = none, k for factor k (1..8).
    pub limiting_factor: Grid,
}

/// One population on `height`. `coverage(i)` is the Coverage setting at
/// cell `i`; `seed` is the node's seed.
pub fn population(
    height: &Grid,
    masks: Masks,
    coverage: &(dyn Fn(usize) -> f32 + Sync),
    s: &PopulationSettings,
    seed: u64,
    monitor: &dyn Monitor,
) -> Result<Population> {
    let spec = height.spec;
    let slope = slope_degrees(height);
    let relief = relief(height);
    let Masks {
        water: water_in,
        snow,
        area,
        occupied,
        temperature,
        precipitation,
        soil_depth,
        soil_moisture,
        light,
        insolation,
        aspect,
    } = masks;
    monitor.report(0.1);

    // Water the plants respond to: the input, or valleys.
    let water = match &water_in {
        Some(w) => w.map(|v| v.clamp(0.0, 1.0)),
        None => relief.map(|r| (0.5 - 0.5 * r).clamp(0.0, 1.0)),
    };

    // Inhibitors and water preference on the terrain, softened by Spread.
    let (smin, smax, sf) = (s.slope_min_deg, s.slope_max_deg, s.slope_falloff_deg);
    let (hmin, hmax, hf) = (s.height_min_m, s.height_max_m, s.height_falloff_m);
    let pref = s.water_preference;
    let peaks = s.avoid_peaks;
    let snow_tol = s.snow_tolerance;
    let response_at = |factor: usize, i: usize| -> Option<f32> {
        let w = water.data[i];
        let raw = match factor {
            0 => Some(slope.data[i]),
            1 => Some(height.data[i]),
            // In opted-in moisture mode, soil storage takes precedence over
            // legacy Water. The Water output remains the legacy signal.
            2 => Some(soil_moisture.map_or(w, |g| g.data[i].clamp(0.0, 1.0))),
            3 => temperature.map(|g| g.grid.data[i]),
            4 => precipitation.map(|g| g.grid.data[i]),
            5 => soil_depth.map(|g| g.grid.data[i]),
            // Annual MJ/m² converted to mean W/m² (365-day year). An
            // explicitly connected W/m² light field has precedence.
            6 => light
                .map(|g| g.grid.data[i])
                .or_else(|| insolation.map(|g| g.grid.data[i] * (1_000_000.0 / 31_536_000.0))),
            7 => aspect.map(|g| g.grid.data[i]),
            _ => unreachable!(),
        };
        let legacy = match factor {
            0 => Some(soft_range(slope.data[i], smin, smax, sf)),
            1 => Some(soft_range(height.data[i], hmin, hmax, hf)),
            2 => Some(if pref >= 0.0 {
                lerp(1.0, w, pref)
            } else {
                lerp(1.0, 1.0 - w, -pref)
            }),
            _ => None,
        };
        s.responses.factors[factor].eval(raw, legacy)
    };
    let legacy_mode = s.responses.combination == Combination::Product
        && s.responses.factors.iter().all(|r| r.mode == ResponseMode::Legacy);
    let habitat = Grid::from_fn_indexed(spec, |i, _, _| {
        let w = water.data[i];
        let water_factor = if pref >= 0.0 {
            lerp(1.0, w, pref)
        } else {
            lerp(1.0, 1.0 - w, -pref)
        };
        let snow_factor = snow
            .as_ref()
            .map_or(1.0, |sn| 1.0 - sn.data[i].clamp(0.0, 1.0) * (1.0 - snow_tol));
        soft_range(slope.data[i], smin, smax, sf)
            * soft_range(height.data[i], hmin, hmax, hf)
            * water_factor
            * snow_factor
            * (1.0 - peaks * relief.data[i].clamp(0.0, 1.0))
    });
    let habitat = if legacy_mode {
        habitat
    } else {
        Grid::from_fn_indexed(spec, |i, _, _| {
            let values = std::array::from_fn(|factor| response_at(factor, i));
            let combined = habitat::combine(&values, s.responses.combination).0;
            let snow_factor = snow
                .as_ref()
                .map_or(1.0, |sn| 1.0 - sn.data[i].clamp(0.0, 1.0) * (1.0 - snow_tol));
            combined * snow_factor * (1.0 - peaks * relief.data[i].clamp(0.0, 1.0))
        })
    };
    let factors = std::array::from_fn(|factor| {
        Grid::from_fn_indexed(spec, |i, _, _| response_at(factor, i).unwrap_or(1.0))
    });
    let limiting_factor = Grid::from_fn_indexed(spec, |i, _, _| {
        let values = std::array::from_fn(|factor| response_at(factor, i));
        habitat::combine(&values, s.responses.combination).1 as f32
    });
    let spread = s.spread_m;
    let habitat = if spread > 0.0 {
        gaussian_blur(&habitat, spread * 0.5)
    } else {
        habitat
    };
    monitor.report(0.3);

    // Dead zones: steep scree, its run-out below, and snow-slide paths.
    let dead_amount = s.dead_zones;
    let dead_slope = s.dead_slope_deg;
    let dead = if dead_amount > 0.0 {
        let steep = slope.map(|v| smoothstep(dead_slope - 6.0, dead_slope + 6.0, v));
        let runout = gaussian_blur(&steep, DEAD_RUNOUT_SIGMA_M);
        Grid::from_fn_indexed(spec, |i, x, y| {
            let slide = snow.as_ref().map_or(0.0, |sn| {
                sn.data[i].clamp(0.0, 1.0) * smoothstep(25.0, 40.0, slope.data[i])
            });
            let raw = steep.data[i]
                .max((runout.data[i] * 1.6).min(1.0) * 0.8)
                .max(slide);
            let ragged = noise01(x, y, 80.0, derive(seed, 3), 2);
            (dead_amount * raw * lerp(0.8, 1.5, ragged)).clamp(0.0, 1.0)
        })
    } else {
        Grid::filled(spec, 0.0)
    };

    // Earlier populations.
    let mode = s.occupied_mode;
    let strength = s.occupied_strength;
    let near = match (&occupied, mode) {
        (Some(o), Occupied::Near) => Some(gaussian_blur(o, NEAR_SIGMA_M)),
        _ => None,
    };
    monitor.report(0.5);

    // Growth / health, patches, randomness, allowed area.
    let health = s.health;
    let patches = s.patches;
    let patch_size = s.patch_size_m;
    let randomness = s.randomness;
    let fine_size = (s.points.spacing_m * 4.0).max(4.0);
    let density = Grid::from_fn_indexed(spec, |i, x, y| {
        let h = habitat.data[i];
        let healthy = if health >= 1.0 {
            h
        } else {
            ((h - (1.0 - health)) / health.max(0.05)).clamp(0.0, 1.0)
        };
        let fine = if randomness > 0.0 {
            lerp(1.0, noise01(x, y, fine_size, derive(seed, 2), 2), randomness)
        } else {
            1.0
        };
        let occ = occupied.as_ref().map_or(1.0, |o| {
            let o = o.data[i].clamp(0.0, 1.0);
            match mode {
                Occupied::Intermingle => 1.0 - 0.5 * strength * o,
                Occupied::Near => {
                    let around = near.as_ref().map_or(0.0, |g| g.data[i]);
                    lerp(1.0, ((around * 2.0).min(1.0)) * (1.0 - o), strength)
                }
                Occupied::Avoid => 1.0 - strength * o,
            }
        });
        let allowed = area.as_ref().map_or(1.0, |a| a.data[i].clamp(0.0, 1.0));
        (coverage(i)
            * healthy
            * patch_factor(patches, x, y, patch_size, seed)
            * fine
            * allowed
            * occ
            * (1.0 - dead.data[i]))
            .clamp(0.0, 1.0)
    });
    monitor.report(0.6);

    let points = points(&density, height, &s.points, seed, monitor)?;
    let occupied_out = density.map_indexed(|i, d| {
        let o = occupied.as_ref().map_or(0.0, |o| o.data[i].clamp(0.0, 1.0));
        // Ground counts as fully taken from a density of 0.5.
        1.0 - (1.0 - o) * (1.0 - (d * 2.0).min(1.0))
    });
    Ok(Population {
        density,
        points,
        dead_zones: dead,
        occupied: occupied_out,
        water,
        factors,
        limiting_factor,
    })
}

// ---- Debris / Rocks ---------------------------------------------------------------

/// Settings, as on the Debris / Rocks node (Coverage is passed per cell).
pub struct DebrisSettings {
    /// Slopes steeper than this shed rocks (without a Talus input).
    pub slope_min_deg: f32,
    /// How far rocks roll out from steep ground (without a Talus input).
    pub reach_m: f64,
    pub talus_weight: f32,
    pub dead_zone_weight: f32,
    pub patches: f32,
    pub patch_size_m: f64,
    pub points: PointSettings,
}

/// Debris density and one point per rock.
pub struct Debris {
    pub density: Grid,
    pub points: PointSet,
}

/// Rocks where they collect on `height`: on `talus` (or below steep ground
/// when there is none) and in `dead` zones, within the allowed `area`.
#[allow(clippy::too_many_arguments)]
pub fn debris(
    height: &Grid,
    talus: Option<&Grid>,
    dead: Option<&Grid>,
    area: Option<&Grid>,
    coverage: &(dyn Fn(usize) -> f32 + Sync),
    s: &DebrisSettings,
    seed: u64,
    monitor: &dyn Monitor,
) -> Result<Debris> {
    let spec = height.spec;
    let talus = match talus {
        Some(t) => t.map(|v| v.clamp(0.0, 1.0)),
        None => {
            let smin = s.slope_min_deg;
            let steep = slope_degrees(height).map(|v| smoothstep(smin - 4.0, smin + 10.0, v));
            let reach = s.reach_m;
            let rolled = if reach > 0.0 {
                gaussian_blur(&steep, reach * 0.5)
            } else {
                steep.clone()
            };
            // Mostly at the foot of steep ground, a little on it.
            rolled.map_indexed(|i, r| ((r * 1.8).min(1.0) * (1.0 - 0.7 * steep.data[i])).clamp(0.0, 1.0))
        }
    };
    let (tw, dw) = (s.talus_weight, s.dead_zone_weight);
    let (patches, patch_size) = (s.patches, s.patch_size_m);
    let density = Grid::from_fn_indexed(spec, |i, x, y| {
        let d = dead.map_or(0.0, |g| g.data[i].clamp(0.0, 1.0));
        let allowed = area.map_or(1.0, |a| a.data[i].clamp(0.0, 1.0));
        ((talus.data[i] * tw).max(d * dw)
            * coverage(i)
            * patch_factor(patches, x, y, patch_size, seed)
            * allowed)
            .clamp(0.0, 1.0)
    });
    let points = points(&density, height, &s.points, seed, monitor)?;
    Ok(Debris { density, points })
}
