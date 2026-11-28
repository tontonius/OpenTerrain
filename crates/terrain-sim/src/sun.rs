//! Compass aspect and potential clear-sky topographic radiation.
//!
//! McCune & Keon's 2002 regression estimates annual potential direct incident
//! radiation from latitude, slope and aspect. It does not include clouds or
//! shading by neighbouring terrain. The published coefficient erratum and
//! southern-hemisphere aspect transforms are applied here.

use terrain_field::Grid;

use crate::{Monitor, Result, SimError, check, check_terrain};

/// Settings for the topographic calculation.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Geographic latitude. The regression is documented for 0–60° latitude.
    pub latitude_deg: f64,
    /// Clockwise rotation of true north from the top of the 2D terrain view.
    pub north_orientation_deg: f64,
}

/// Physical outputs and an explicit validity mask for aspect on flat ground.
pub struct Output {
    /// Degrees clockwise from true north, with NaN on flat ground.
    pub aspect_deg: Grid,
    /// One where aspect is defined, zero on flat ground.
    pub aspect_defined: Grid,
    /// Potential annual direct incident radiation, MJ/m²/year.
    pub radiation_mj_m2_year: Grid,
    /// McCune–Keon heat-load index, dimensionless.
    pub heat_load: Grid,
}

/// Compute compass aspect and McCune–Keon annual topographic indices.
///
/// Input heights are metres. The caller supplies terrain evaluated at its
/// canonical analysis spacing; this function does not resample preview grids.
pub fn solve(terrain: &Grid, settings: Settings, monitor: &dyn Monitor) -> Result<Output> {
    let spec = terrain.spec;
    check_terrain(spec, terrain)?;
    if !settings.latitude_deg.is_finite() || settings.latitude_deg.abs() > 60.0 {
        return Err(SimError::InvalidParam {
            param: "latitude_deg".into(),
            reason: "must be finite and between -60 and 60 degrees for the published regression".into(),
        });
    }
    if !settings.north_orientation_deg.is_finite() {
        return Err(SimError::InvalidParam {
            param: "north_orientation_deg".into(),
            reason: "must be finite".into(),
        });
    }
    let cell = spec.cell_size_m();
    if cell.iter().any(|step| !step.is_finite() || *step <= 0.0) || spec.width < 2 || spec.height < 2 {
        return Err(SimError::Invalid(
            "terrain must have positive cell spacing and at least 2×2 samples".into(),
        ));
    }

    let mut aspect = Grid::filled(spec, 0.0);
    let mut defined = Grid::filled(spec, 0.0);
    let mut radiation = Grid::filled(spec, 0.0);
    let mut heat = Grid::filled(spec, 0.0);
    let north = settings.north_orientation_deg.to_radians();
    let (sin_n, cos_n) = (libm::sin(north), libm::cos(north));
    for j in 0..spec.height {
        check(monitor)?;
        for i in 0..spec.width {
            let (dx, dy) = derivative(terrain, i, j, cell);
            let slope = libm::atan(libm::hypot(dx, dy));
            let index = j as usize * spec.width as usize + i as usize;
            let a = if slope > 1.0e-8 {
                // Downhill vector projected onto true east and north axes.
                let east = -dx * cos_n - dy * sin_n;
                let north = -dx * sin_n + dy * cos_n;
                defined.data[index] = 1.0;
                libm::atan2(east, north).to_degrees().rem_euclid(360.0)
            } else {
                0.0 // Undefined; callers inspect aspect_defined.
            };
            aspect.data[index] = if defined.data[index] == 0.0 {
                f32::NAN
            } else {
                a as f32
            };
            let (r, h) = mccune_keon(settings.latitude_deg, slope, a);
            radiation.data[index] = r as f32;
            heat.data[index] = h as f32;
        }
        monitor.report((j + 1) as f32 / spec.height as f32);
    }
    Ok(Output {
        aspect_deg: aspect,
        aspect_defined: defined,
        radiation_mj_m2_year: radiation,
        heat_load: heat,
    })
}

fn derivative(terrain: &Grid, i: u32, j: u32, cell: [f64; 2]) -> (f64, f64) {
    let (left, right) = (i.saturating_sub(1), (i + 1).min(terrain.spec.width - 1));
    let (top, bottom) = (j.saturating_sub(1), (j + 1).min(terrain.spec.height - 1));
    let at = |x: u32, y: u32| terrain.data[y as usize * terrain.spec.width as usize + x as usize] as f64;
    (
        (at(right, j) - at(left, j)) / ((right - left) as f64 * cell[0]),
        (at(i, bottom) - at(i, top)) / ((bottom - top) as f64 * cell[1]),
    )
}

/// Eq. 1 of McCune & Keon (2002), including the corrected −1.5 coefficient.
/// Returns (MJ/m²/year, dimensionless heat-load index).
fn mccune_keon(latitude_deg: f64, slope_rad: f64, aspect_deg: f64) -> (f64, f64) {
    let lat = latitude_deg.abs().to_radians();
    let incident_fold = if latitude_deg < 0.0 {
        (aspect_deg - 180.0).abs()
    } else {
        180.0 - (aspect_deg - 180.0).abs()
    };
    let heat_fold = if latitude_deg < 0.0 {
        (180.0 - (aspect_deg - 315.0).abs()).abs()
    } else {
        (180.0 - (aspect_deg - 225.0).abs()).abs()
    };
    let regression = |fold_deg: f64| {
        let a = fold_deg.to_radians();
        libm::exp(
            -1.467 + 1.582 * libm::cos(lat) * libm::cos(slope_rad)
                - 1.5 * libm::cos(a) * libm::sin(slope_rad) * libm::sin(lat)
                - 0.262 * libm::sin(lat) * libm::sin(slope_rad)
                + 0.607 * libm::sin(a) * libm::sin(slope_rad),
        )
    };
    // 1 MJ/cm² = 10,000 MJ/m². The heat result retains only the numeric
    // regression output because the paper treats it as a unitless index.
    (regression(incident_fold) * 10_000.0, regression(heat_fold))
}

/// Unit vector toward the sun in local east/north/up coordinates.
///
/// `solar_hour` is local apparent solar time; 12 is solar noon. The
/// declination series follows NOAA's General Solar Position Calculations.
/// Longitude and civil time are deliberately outside this physical model.
pub fn solar_direction(latitude_deg: f64, day_of_year: u16, solar_hour: f64) -> [f64; 3] {
    let gamma = std::f64::consts::TAU / 365.0 * (day_of_year as f64 - 1.0 + (solar_hour - 12.0) / 24.0);
    let decl = 0.006918 - 0.399912 * libm::cos(gamma) + 0.070257 * libm::sin(gamma)
        - 0.006758 * libm::cos(2.0 * gamma)
        + 0.000907 * libm::sin(2.0 * gamma)
        - 0.002697 * libm::cos(3.0 * gamma)
        + 0.00148 * libm::sin(3.0 * gamma);
    let lat = latitude_deg.to_radians();
    let hour_angle = (solar_hour - 12.0) * std::f64::consts::TAU / 24.0;
    let (sd, cd) = (libm::sin(decl), libm::cos(decl));
    let (sl, cl) = (libm::sin(lat), libm::cos(lat));
    let (sh, ch) = (libm::sin(hour_angle), libm::cos(hour_angle));
    [-cd * sh, cl * sd - sl * cd * ch, sl * sd + cl * cd * ch]
}

/// Shortest circular distance between compass angles in degrees.
pub fn angular_distance_deg(a: f64, b: f64) -> f64 {
    ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs()
}

/// Unit-vector interpolation across the compass wrap, returning degrees.
pub fn interpolate_aspect_deg(a: f64, b: f64, fraction: f64) -> f64 {
    let (sa, ca) = (libm::sin(a.to_radians()), libm::cos(a.to_radians()));
    let (sb, cb) = (libm::sin(b.to_radians()), libm::cos(b.to_radians()));
    let x = ca * (1.0 - fraction) + cb * fraction;
    let y = sa * (1.0 - fraction) + sb * fraction;
    libm::atan2(y, x).to_degrees().rem_euclid(360.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unmonitored;
    use terrain_field::GridSpec;

    fn plane(dx: f64, dy: f64) -> Grid {
        let spec = GridSpec::new(9, 9, [0.0, 0.0], [80.0, 80.0]);
        Grid::from_fn(spec, |x, y| (dx * x + dy * y) as f32)
    }

    #[test]
    fn flat_and_cardinal_slopes() {
        let settings = Settings {
            latitude_deg: 40.0,
            north_orientation_deg: 0.0,
        };
        let flat = solve(&plane(0.0, 0.0), settings, &Unmonitored).unwrap();
        assert!(flat.aspect_defined.data.iter().all(|&v| v == 0.0));
        assert!(flat.aspect_deg.data.iter().all(|v| v.is_nan()));
        let cases = [
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 270.0),
            (0.0, -1.0, 180.0),
            (-1.0, 0.0, 90.0),
        ];
        for (dx, dy, expected) in cases {
            let out = solve(&plane(dx, dy), settings, &Unmonitored).unwrap();
            assert!(
                out.aspect_deg
                    .data
                    .iter()
                    .all(|&v| angular_distance_deg(v as f64, expected) < 1.0e-5)
            );
        }
    }

    #[test]
    fn published_regression_and_hemisphere_reversal() {
        let slope = 30.0_f64.to_radians();
        let (north_rad, _) = mccune_keon(40.0, slope, 0.0);
        let (south_rad, _) = mccune_keon(40.0, slope, 180.0);
        // Paper Table 2, Eq. 1: corrected north log-radiation is −0.984;
        // south log-radiation is approximately −0.020.
        assert!(((north_rad / 10_000.0).ln() + 0.984).abs() < 0.002);
        assert!(((south_rad / 10_000.0).ln() + 0.020).abs() < 0.002);
        assert!(south_rad > north_rad);
        let (south_hemi_north, _) = mccune_keon(-40.0, slope, 0.0);
        assert!((south_hemi_north - south_rad).abs() < 1.0e-9);
    }

    #[test]
    fn angles_interpolate_across_north() {
        assert!((angular_distance_deg(359.0, 1.0) - 2.0).abs() < 1.0e-12);
        assert!(angular_distance_deg(interpolate_aspect_deg(359.0, 1.0, 0.5), 0.0) < 1.0e-10);
    }

    #[test]
    fn rotation_and_haloed_window_match_full_grid() {
        let spec = GridSpec::new(11, 11, [120.0, -80.0], [100.0, 100.0]);
        let surface = |x: f64, y: f64| (0.01 * x * x + 0.02 * y * y) as f32;
        let full = solve(
            &Grid::from_fn(spec, surface),
            Settings {
                latitude_deg: -40.0,
                north_orientation_deg: 90.0,
            },
            &Unmonitored,
        )
        .unwrap();
        let window_spec = spec.window(2, 2, 7, 7);
        let window = solve(
            &Grid::from_fn(window_spec, surface),
            Settings {
                latitude_deg: -40.0,
                north_orientation_deg: 90.0,
            },
            &Unmonitored,
        )
        .unwrap();
        for j in 1..6 {
            for i in 1..6 {
                let full_i = (j + 2) * 11 + i + 2;
                let window_i = j * 7 + i;
                assert_eq!(full.aspect_deg.data[full_i], window.aspect_deg.data[window_i]);
                assert_eq!(
                    full.radiation_mj_m2_year.data[full_i],
                    window.radiation_mj_m2_year.data[window_i]
                );
                assert_eq!(full.heat_load.data[full_i], window.heat_load.data[window_i]);
            }
        }
        // A surface falling toward +X faces east when north points right.
        let rotated = solve(
            &plane(-1.0, 0.0),
            Settings {
                latitude_deg: 40.0,
                north_orientation_deg: 90.0,
            },
            &Unmonitored,
        )
        .unwrap();
        assert!(angular_distance_deg(rotated.aspect_deg.data[40] as f64, 0.0) < 1.0e-5);
    }

    #[test]
    fn cancellation_is_observed() {
        struct Cancel;
        impl Monitor for Cancel {
            fn is_cancelled(&self) -> bool {
                true
            }
        }
        assert!(matches!(
            solve(
                &plane(0.0, 0.0),
                Settings {
                    latitude_deg: 40.0,
                    north_orientation_deg: 0.0
                },
                &Cancel
            ),
            Err(SimError::Cancelled)
        ));
    }

    #[test]
    fn solar_geometry_tracks_equinox_and_polar_night() {
        let noon = solar_direction(0.0, 80, 12.0);
        assert!(noon[2] > 0.999);
        let morning = solar_direction(0.0, 80, 9.0);
        let afternoon = solar_direction(0.0, 80, 15.0);
        assert!(morning[0] > 0.0 && afternoon[0] < 0.0);
        assert!(solar_direction(60.0, 355, 12.0)[2] < solar_direction(60.0, 172, 12.0)[2]);
    }
}
