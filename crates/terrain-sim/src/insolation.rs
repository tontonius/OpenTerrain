//! Bounded clear-sky direct insolation for a selected part of the year.
//!
//! This is a potential-energy estimate, not observed sunlight: it excludes
//! clouds, diffuse light, reflected light, and atmospheric composition. Sun
//! position follows NOAA's declination series, with a fixed two-hour solar
//! time step and at most 15 days per date sample. Extraterrestrial irradiance
//! is 1361 W/m² (NASA); the caller supplies a clear-air transmissivity.

use terrain_field::Grid;

use crate::sun::{Settings as AspectSettings, solar_direction};
use crate::{Monitor, Result, SimError, check, check_terrain};

const SOLAR_W_M2: f64 = 1361.0;
const DAY_STEP: u32 = 15;
const HOURS_PER_STEP: f64 = 2.0;
const MAX_HORIZON_WORK: usize = 100_000_000;
const MAX_SOLAR_WORK: usize = 1_000_000_000;

/// Optional terrain shadow search, bounded in world metres and ray samples.
#[derive(Clone, Copy, Debug)]
pub struct Horizon {
    pub distance_m: f64,
    pub step_m: f64,
    pub azimuth_samples: u8,
}

/// A selected period of a non-leap year, inclusive and allowed to wrap.
#[derive(Clone, Copy, Debug)]
pub struct Period {
    pub first_day: u16,
    pub last_day: u16,
}

impl Period {
    pub const ANNUAL: Self = Self {
        first_day: 1,
        last_day: 365,
    };

    fn days(self) -> u32 {
        if self.last_day >= self.first_day {
            u32::from(self.last_day - self.first_day) + 1
        } else {
            u32::from(366 - self.first_day) + u32::from(self.last_day)
        }
    }
}

/// Settings for direct insolation on a terrain surface.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub aspect: AspectSettings,
    pub period: Period,
    /// Per-unit-air-mass clear-air transmission, 0..1. The McCune–Keon
    /// reference used 0.9 for a clear mountain site; it is not a climate fit.
    pub transmissivity: f64,
    pub horizon: Option<Horizon>,
}

/// MJ/m² accumulated over `settings.period` on each terrain surface sample.
pub fn solve(terrain: &Grid, settings: Settings, monitor: &dyn Monitor) -> Result<Grid> {
    check_terrain(terrain.spec, terrain)?;
    let spec = terrain.spec;
    let cell = spec.cell_size_m();
    if spec.width < 2 || spec.height < 2 || cell.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(SimError::Invalid(
            "terrain must have positive cell spacing and at least 2×2 samples".into(),
        ));
    }
    if !settings.aspect.latitude_deg.is_finite() || settings.aspect.latitude_deg.abs() > 90.0 {
        return Err(invalid_param(
            "latitude_deg",
            "must be finite and between -90 and 90 degrees",
        ));
    }
    if !settings.aspect.north_orientation_deg.is_finite() {
        return Err(invalid_param("north_orientation_deg", "must be finite"));
    }
    if !(1..=365).contains(&settings.period.first_day) || !(1..=365).contains(&settings.period.last_day) {
        return Err(invalid_param("period", "days must be between 1 and 365"));
    }
    if !settings.transmissivity.is_finite() || !(0.0..=1.0).contains(&settings.transmissivity) {
        return Err(invalid_param(
            "transmissivity",
            "must be finite and between 0 and 1",
        ));
    }
    if let Some(h) = settings.horizon {
        if !h.distance_m.is_finite()
            || !(0.0..=20_000.0).contains(&h.distance_m)
            || !h.step_m.is_finite()
            || h.step_m <= 0.0
            || !(8..=64).contains(&h.azimuth_samples)
        {
            return Err(invalid_param(
                "horizon",
                "distance must be 0–20,000 m, step positive, and azimuth samples 8–64",
            ));
        }
        let steps = libm::ceil(h.distance_m / h.step_m) as usize;
        let work = spec
            .len()
            .saturating_mul(usize::from(h.azimuth_samples))
            .saturating_mul(steps);
        if steps > 256 || work > MAX_HORIZON_WORK {
            return Err(invalid_param(
                "horizon",
                "ray or tile work exceeds the bounded CPU budget",
            ));
        }
    }

    let north = settings.aspect.north_orientation_deg.to_radians();
    let (sn, cn) = (libm::sin(north), libm::cos(north));
    let samples = solar_samples(settings);
    if spec.len().saturating_mul(samples.len()) > MAX_SOLAR_WORK {
        return Err(invalid_param(
            "period",
            "tile solar-integration work exceeds the bounded CPU budget; use smaller tiles",
        ));
    }
    let mut output = Grid::filled(spec, 0.0);
    for j in 0..spec.height {
        check(monitor)?;
        for i in 0..spec.width {
            let (dx, dy) = derivative(terrain, i, j, cell);
            let normal_len = libm::sqrt(1.0 + dx * dx + dy * dy);
            let normal = [
                (-dx * cn - dy * sn) / normal_len,
                (-dx * sn + dy * cn) / normal_len,
                1.0 / normal_len,
            ];
            let horizon = settings.horizon.map(|h| horizon_angles(terrain, i, j, h, sn, cn));
            let mut total_mj_m2 = 0.0;
            for sample in &samples {
                let sun = sample.direction;
                let incidence = normal[0] * sun[0] + normal[1] * sun[1] + normal[2] * sun[2];
                if incidence <= 0.0 {
                    continue;
                }
                if let (Some(h), Some(angles)) = (settings.horizon, &horizon) {
                    let bucket = sample.azimuth / std::f64::consts::TAU * f64::from(h.azimuth_samples);
                    let left = libm::floor(bucket) as usize % usize::from(h.azimuth_samples);
                    let right = (left + 1) % usize::from(h.azimuth_samples);
                    let blend = bucket - libm::floor(bucket);
                    let skyline = angles[left] * (1.0 - blend) + angles[right] * blend;
                    if sample.altitude <= skyline {
                        continue;
                    }
                }
                total_mj_m2 += sample.energy_mj_m2 * incidence;
            }
            output.data[j as usize * spec.width as usize + i as usize] = total_mj_m2 as f32;
        }
        monitor.report((j + 1) as f32 / spec.height as f32);
    }
    Ok(output)
}

struct SolarSample {
    direction: [f64; 3],
    energy_mj_m2: f64,
    azimuth: f64,
    altitude: f64,
}

fn solar_samples(settings: Settings) -> Vec<SolarSample> {
    let mut samples = Vec::new();
    let mut offset = 0;
    while offset < settings.period.days() {
        let span = DAY_STEP.min(settings.period.days() - offset);
        let day = (u32::from(settings.period.first_day) - 1 + offset + span / 2) % 365 + 1;
        for hour_slot in 0..12 {
            let hour = 1.0 + hour_slot as f64 * HOURS_PER_STEP;
            let direction = solar_direction(settings.aspect.latitude_deg, day as u16, hour);
            let up = direction[2];
            if up <= 0.0 {
                continue;
            }
            let air_mass = (1.0 / up).min(20.0);
            let transmission = libm::pow(settings.transmissivity, air_mass);
            samples.push(SolarSample {
                direction,
                energy_mj_m2: SOLAR_W_M2 * transmission * HOURS_PER_STEP * 3600.0 * f64::from(span)
                    / 1_000_000.0,
                azimuth: libm::atan2(direction[0], direction[1]).rem_euclid(std::f64::consts::TAU),
                altitude: libm::asin(up),
            });
        }
        offset += span;
    }
    samples
}

fn invalid_param(param: &str, reason: &str) -> SimError {
    SimError::InvalidParam {
        param: param.into(),
        reason: reason.into(),
    }
}

fn derivative(terrain: &Grid, i: u32, j: u32, cell: [f64; 2]) -> (f64, f64) {
    let (left, right) = (i.saturating_sub(1), (i + 1).min(terrain.spec.width - 1));
    let (top, bottom) = (j.saturating_sub(1), (j + 1).min(terrain.spec.height - 1));
    let at = |x: u32, y: u32| terrain.data[y as usize * terrain.spec.width as usize + x as usize] as f64;
    (
        (at(right, j) - at(left, j)) / (f64::from(right - left) * cell[0]),
        (at(i, bottom) - at(i, top)) / (f64::from(bottom - top) * cell[1]),
    )
}

fn horizon_angles(terrain: &Grid, i: u32, j: u32, h: Horizon, sn: f64, cn: f64) -> [f64; 64] {
    let mut result = [0.0_f64; 64];
    let x = terrain.spec.x_m(i);
    let y = terrain.spec.y_m(j);
    let base = terrain.data[j as usize * terrain.spec.width as usize + i as usize] as f64;
    for (az, slot) in result.iter_mut().enumerate().take(usize::from(h.azimuth_samples)) {
        let true_az = az as f64 * std::f64::consts::TAU / f64::from(h.azimuth_samples);
        let (s, c) = (libm::sin(true_az), libm::cos(true_az));
        let dir = [cn * s + sn * c, sn * s - cn * c];
        let count = libm::ceil(h.distance_m / h.step_m) as u32;
        for step in 1..=count {
            let distance = (f64::from(step) * h.step_m).min(h.distance_m);
            let height = f64::from(terrain.sample_bilinear_m(x + dir[0] * distance, y + dir[1] * distance));
            *slot = (*slot).max(libm::atan2(height - base, distance));
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unmonitored;
    use terrain_field::GridSpec;

    fn settings(latitude_deg: f64, period: Period) -> Settings {
        Settings {
            aspect: AspectSettings {
                latitude_deg,
                north_orientation_deg: 0.0,
            },
            period,
            transmissivity: 0.9,
            horizon: None,
        }
    }

    #[test]
    fn flat_surface_summer_follows_hemisphere() {
        let grid = Grid::filled(GridSpec::new(5, 5, [0.0, 0.0], [40.0, 40.0]), 0.0);
        let june = Period {
            first_day: 152,
            last_day: 181,
        };
        let december = Period {
            first_day: 335,
            last_day: 364,
        };
        let north_june = solve(&grid, settings(40.0, june), &Unmonitored).unwrap().data[12];
        let north_dec = solve(&grid, settings(40.0, december), &Unmonitored).unwrap().data[12];
        let south_june = solve(&grid, settings(-40.0, june), &Unmonitored).unwrap().data[12];
        let south_dec = solve(&grid, settings(-40.0, december), &Unmonitored)
            .unwrap()
            .data[12];
        assert!(north_june > north_dec * 2.0);
        assert!(south_dec > south_june * 2.0);
    }

    #[test]
    fn ridge_horizon_reduces_energy_and_window_is_exact_with_halo() {
        let spec = GridSpec::new(17, 17, [0.0, 0.0], [160.0, 160.0]);
        let height = |x: f64, _y: f64| if x > 80.0 { 100.0 } else { 0.0 };
        let whole = Grid::from_fn(spec, |x, y| height(x, y) as f32);
        let mut s = settings(
            0.0,
            Period {
                first_day: 80,
                last_day: 80,
            },
        );
        let unshadowed = solve(&whole, s, &Unmonitored).unwrap();
        s.horizon = Some(Horizon {
            distance_m: 60.0,
            step_m: 10.0,
            azimuth_samples: 16,
        });
        let shadowed = solve(&whole, s, &Unmonitored).unwrap();
        assert!(shadowed.data[8 * 17 + 6] < unshadowed.data[8 * 17 + 6]);
        let tile_spec = spec.window(2, 2, 13, 13);
        let tile = solve(
            &Grid::from_fn(tile_spec, |x, y| height(x, y) as f32),
            s,
            &Unmonitored,
        )
        .unwrap();
        assert_eq!(tile.data[6 * 13 + 6], shadowed.data[8 * 17 + 8]);
    }
}
