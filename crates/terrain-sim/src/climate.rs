//! Idealized annual climate for authored terrain, not a weather forecast.
//!
//! Temperature uses a configurable environmental lapse rate. A 365-day cosine
//! cycle supplies daily means for growing degree-days. Precipitation follows a
//! finite upwind transect at fixed metre spacing: ascent enhances local rain
//! and removes moisture available farther downwind. The calculation is
//! deterministic and its reach is exactly `transport_distance_m + detail_m`.

use terrain_field::Grid;

use crate::{Monitor, Result, SimError, check, check_terrain};

/// Maximum number of upwind samples for one output location.
pub const MAX_TRANSPORT_STEPS: usize = 512;
/// Bound worst-case work before allocation or computation.
pub const MAX_TRANSPORT_WORK: usize = 50_000_000;

/// Climate controls. Angles are compass degrees clockwise from world north.
pub struct Settings {
    /// Annual mean at sea level, at the reference latitude of 45°.
    pub sea_level_temp_c: f32,
    /// Latitude at the centre of the world, degrees north (negative south).
    pub latitude_deg: f32,
    /// Direction of world north, clockwise from positive world Y.
    pub north_deg: f32,
    /// Cooling with elevation, °C/km; 6.5 is a useful temperate default.
    pub lapse_rate_c_per_km: f32,
    /// `physical_height_m = terrain_height * height_scale + height_offset_m`.
    pub height_scale: f32,
    pub height_offset_m: f32,
    /// Flat-ground annual precipitation before orographic transport, mm/yr.
    pub base_precip_mm: f32,
    /// Direction air travels toward, clockwise from world north.
    pub wind_to_deg: f32,
    /// Strength of uplift enhancement and moisture depletion, 0..4.
    pub orographic_strength: f32,
    /// Maximum upwind distance influencing one output, metres.
    pub transport_distance_m: f64,
    /// Spacing of upwind samples, metres, independent of display pixels.
    pub transport_detail_m: f64,
    /// Amplitude of the sinusoidal daily mean cycle, °C.
    pub seasonal_amplitude_c: f32,
    /// Temperature above which degree-days accumulate, °C.
    pub gdd_base_c: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sea_level_temp_c: 15.0,
            latitude_deg: 45.0,
            north_deg: 0.0,
            lapse_rate_c_per_km: 6.5,
            height_scale: 1.0,
            height_offset_m: 0.0,
            base_precip_mm: 1000.0,
            wind_to_deg: 90.0,
            orographic_strength: 1.0,
            transport_distance_m: 4000.0,
            transport_detail_m: 64.0,
            seasonal_amplitude_c: 10.0,
            gdd_base_c: 5.0,
        }
    }
}

/// Raw annual fields in °C, mm/year and °C·days/year.
pub struct Output {
    pub temperature: Grid,
    pub precipitation: Grid,
    pub growing_season: Grid,
}

fn validate(height: &Grid, temp: Option<&Grid>, precip: Option<&Grid>, s: &Settings) -> Result<usize> {
    check_terrain(height.spec, height)?;
    for (name, input) in [("baseline_temperature", temp), ("baseline_precipitation", precip)] {
        if let Some(grid) = input
            && (grid.spec != height.spec || grid.data.iter().any(|v| !v.is_finite()))
        {
            return Err(SimError::Invalid(format!(
                "{name} must be finite and match the terrain grid"
            )));
        }
    }
    let finite = [
        s.sea_level_temp_c,
        s.latitude_deg,
        s.north_deg,
        s.lapse_rate_c_per_km,
        s.height_scale,
        s.height_offset_m,
        s.base_precip_mm,
        s.wind_to_deg,
        s.orographic_strength,
        s.seasonal_amplitude_c,
        s.gdd_base_c,
    ];
    if finite.iter().any(|v| !v.is_finite())
        || !s.transport_distance_m.is_finite()
        || !s.transport_detail_m.is_finite()
    {
        return Err(SimError::Invalid("climate settings must be finite".into()));
    }
    if !(-90.0..=90.0).contains(&s.latitude_deg)
        || !(0.0..=20.0).contains(&s.lapse_rate_c_per_km)
        || !(0.0..=4.0).contains(&s.orographic_strength)
        || s.height_scale <= 0.0
        || s.base_precip_mm < 0.0
        || s.seasonal_amplitude_c < 0.0
        || s.transport_distance_m < 0.0
        || s.transport_detail_m <= 0.0
    {
        return Err(SimError::Invalid(
            "climate settings are outside their physical ranges".into(),
        ));
    }
    if precip.is_some_and(|g| g.data.iter().any(|v| *v < 0.0)) {
        return Err(SimError::Invalid(
            "baseline precipitation must be non-negative".into(),
        ));
    }
    let steps = (s.transport_distance_m / s.transport_detail_m).ceil() as usize;
    if steps > MAX_TRANSPORT_STEPS || height.spec.len().saturating_mul(steps) > MAX_TRANSPORT_WORK {
        return Err(SimError::InvalidParam {
            param: "transport_detail_m".into(),
            reason: format!(
                "transport needs {steps} samples per cell; increase detail spacing or reduce distance/world size"
            ),
        });
    }
    Ok(steps)
}

/// Annual growing degree-days from a sinusoidal daily mean cycle.
/// Integrating the positive part of
/// `annual_mean + amplitude*cos(2π*d/365) - base` over one year gives the
/// result without looping over days for every terrain sample.
pub fn growing_degree_days(annual_mean_c: f32, amplitude_c: f32, base_c: f32) -> f32 {
    let d = f64::from(annual_mean_c - base_c);
    let a = f64::from(amplitude_c);
    if a <= 0.0 || d >= a {
        return (365.0 * d.max(0.0)) as f32;
    }
    if d <= -a {
        return 0.0;
    }
    let theta = libm::acos(-d / a);
    (365.0 / std::f64::consts::PI * (d * theta + a * libm::sin(theta))) as f32
}

/// Compute climate on the provided grid. Callers should supply the canonical
/// [`terrain_field::GridSpec::analysis_world`] grid for resolution-independent
/// ecological decisions; a node world pass can then resample for display.
pub fn solve(
    height: &Grid,
    baseline_temperature: Option<&Grid>,
    baseline_precipitation: Option<&Grid>,
    s: &Settings,
    monitor: &dyn Monitor,
) -> Result<Output> {
    let steps = validate(height, baseline_temperature, baseline_precipitation, s)?;
    check(monitor)?;
    let spec = height.spec;
    let mut temperature = Vec::with_capacity(spec.len());
    let mut precipitation = Vec::with_capacity(spec.len());
    let mut growing_season = Vec::with_capacity(spec.len());
    let north = f64::from(s.north_deg).to_radians();
    let (north_x, north_y) = (libm::sin(north), libm::cos(north));
    let wind = (f64::from(s.north_deg) + f64::from(s.wind_to_deg)).to_radians();
    let (wind_x, wind_y) = (libm::sin(wind), libm::cos(wind));
    let centre = [spec.whole().extent_m[0] * 0.5, spec.whole().extent_m[1] * 0.5];
    for j in 0..spec.height {
        check(monitor)?;
        let y = spec.y_m(j);
        for i in 0..spec.width {
            if i % 64 == 0 {
                check(monitor)?;
            }
            let x = spec.x_m(i);
            let index = j as usize * spec.width as usize + i as usize;
            let h = height.data[index] * s.height_scale + s.height_offset_m;
            let northing = (x - centre[0]) * north_x + (y - centre[1]) * north_y;
            let latitude = (f64::from(s.latitude_deg) + northing / 111_200.0).clamp(-90.0, 90.0);
            // A deliberately simple 0.35 °C/degree poleward trend, anchored
            // to the 45° reference latitude.
            let baseline_t = baseline_temperature.map_or(s.sea_level_temp_c, |g| g.data[index]);
            let t = baseline_t - 0.35 * (latitude.abs() as f32 - 45.0) - s.lapse_rate_c_per_km * h / 1000.0;
            temperature.push(t);
            growing_season.push(growing_degree_days(t, s.seasonal_amplitude_c, s.gdd_base_c));
            let base_p = baseline_precipitation.map_or(s.base_precip_mm, |g| g.data[index]);
            if steps == 0 || s.orographic_strength == 0.0 || base_p == 0.0 {
                precipitation.push(base_p);
                continue;
            }
            let physical = |distance: f64| {
                let sx = x - distance * wind_x;
                let sy = y - distance * wind_y;
                height.sample_bilinear_m(sx, sy) * s.height_scale + s.height_offset_m
            };
            let mut previous = physical(s.transport_distance_m);
            let mut moisture = 1.0_f64;
            let mut local_lift = 0.0_f64;
            let mut local_moisture = 1.0_f64;
            for k in (0..steps).rev() {
                if k % 64 == 0 {
                    check(monitor)?;
                }
                let distance = (k as f64 * s.transport_detail_m).min(s.transport_distance_m);
                let current = physical(distance);
                let lift = f64::from((current - previous).max(0.0));
                if k == 0 {
                    local_lift = lift;
                    local_moisture = moisture;
                }
                moisture *= libm::exp(-f64::from(s.orographic_strength) * lift / 1000.0);
                previous = current;
            }
            let uplift =
                (1.0 + f64::from(s.orographic_strength) * 2.0 * local_lift / s.transport_detail_m).min(4.0);
            precipitation.push((f64::from(base_p) * local_moisture * uplift).max(0.0) as f32);
        }
        monitor.report((j + 1) as f32 / spec.height as f32);
    }
    Ok(Output {
        temperature: Grid {
            spec,
            data: temperature,
        },
        precipitation: Grid {
            spec,
            data: precipitation,
        },
        growing_season: Grid {
            spec,
            data: growing_season,
        },
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use terrain_field::GridSpec;

    use super::*;
    use crate::Unmonitored;

    fn flat(spec: GridSpec, value: f32) -> Grid {
        Grid::filled(spec, value)
    }

    #[test]
    fn analytic_lapse_calibration_and_degree_days() {
        let spec = GridSpec::new(3, 2, [0.0, 0.0], [200.0, 100.0]);
        let terrain = Grid::from_fn(spec, |x, _| (x / 200.0) as f32);
        let settings = Settings {
            latitude_deg: 45.0,
            north_deg: 0.0,
            sea_level_temp_c: 20.0,
            lapse_rate_c_per_km: 6.5,
            height_scale: 2000.0,
            seasonal_amplitude_c: 0.0,
            orographic_strength: 0.0,
            gdd_base_c: 5.0,
            ..Settings::default()
        };
        let out = solve(&terrain, None, None, &settings, &Unmonitored).unwrap();
        assert!((out.temperature.get(0, 0) - 20.0).abs() < 0.001);
        assert!((out.temperature.get(2, 0) - 7.0).abs() < 0.001);
        assert!((out.growing_season.get(2, 0) - 365.0 * (out.temperature.get(2, 0) - 5.0)).abs() < 0.01);
        assert_eq!(out.precipitation.data, vec![1000.0; 6]);
        assert_eq!(growing_degree_days(4.0, 0.0, 5.0), 0.0);
        assert!(growing_degree_days(4.0, 10.0, 5.0) > 0.0);
        for mean in [-8.0, 0.0, 4.0, 8.0, 18.0] {
            let daily: f64 = (0..365)
                .map(|day| {
                    (mean + 10.0 * libm::cos(std::f64::consts::TAU * f64::from(day) / 365.0) - 5.0).max(0.0)
                })
                .sum();
            assert!((f64::from(growing_degree_days(mean as f32, 10.0, 5.0)) - daily).abs() < 0.1);
        }
    }

    #[test]
    fn poleward_latitude_is_cooler_and_north_orientation_reverses_gradient() {
        let spec = GridSpec::new(3, 3, [0.0, 0.0], [1000.0, 1000.0]);
        let terrain = flat(spec, 0.0);
        let mut settings = Settings {
            orographic_strength: 0.0,
            seasonal_amplitude_c: 0.0,
            ..Settings::default()
        };
        let mid = solve(&terrain, None, None, &settings, &Unmonitored).unwrap();
        assert!(mid.temperature.get(1, 2) < mid.temperature.get(1, 0));
        settings.north_deg = 180.0;
        let reversed = solve(&terrain, None, None, &settings, &Unmonitored).unwrap();
        assert!(reversed.temperature.get(1, 2) > reversed.temperature.get(1, 0));
        settings.latitude_deg = 60.0;
        let polar = solve(&terrain, None, None, &settings, &Unmonitored).unwrap();
        assert!(polar.temperature.get(1, 1) < reversed.temperature.get(1, 1) - 5.0);
    }

    #[test]
    fn ridge_makes_windward_rain_and_finite_lee_shadow_in_either_direction() {
        let spec = GridSpec::new(101, 3, [0.0, 0.0], [1000.0, 20.0]);
        let ridge = Grid::from_fn(spec, |x, _| {
            (1000.0 * (1.0 - (x - 500.0).abs() / 200.0).max(0.0)) as f32
        });
        let mut settings = Settings {
            lapse_rate_c_per_km: 0.0,
            transport_detail_m: 10.0,
            transport_distance_m: 800.0,
            ..Settings::default()
        };
        let east = solve(&ridge, None, None, &settings, &Unmonitored).unwrap();
        assert!(east.precipitation.get(40, 1) > 1300.0);
        assert!(east.precipitation.get(65, 1) < 500.0);
        settings.wind_to_deg = 270.0;
        let west = solve(&ridge, None, None, &settings, &Unmonitored).unwrap();
        assert!(west.precipitation.get(60, 1) > 1300.0);
        assert!(west.precipitation.get(35, 1) < 500.0);
        assert_eq!(east.precipitation.get(0, 1), 1000.0);
        assert!(east.precipitation.data.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn authored_baselines_and_thread_count_preserve_raw_values() {
        let spec = GridSpec::new(256, 256, [0.0, 0.0], [1024.0, 1024.0]);
        let terrain = flat(spec, 1000.0);
        let temp = flat(spec, 12.0);
        let precip = flat(spec, 300.0);
        let settings = Settings {
            transport_distance_m: 256.0,
            ..Settings::default()
        };
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let four = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let a = one.install(|| solve(&terrain, Some(&temp), Some(&precip), &settings, &Unmonitored).unwrap());
        let b =
            four.install(|| solve(&terrain, Some(&temp), Some(&precip), &settings, &Unmonitored).unwrap());
        assert_eq!(a.temperature.data, b.temperature.data);
        assert_eq!(a.precipitation.data, b.precipitation.data);
        assert_eq!(a.growing_season.data, b.growing_season.data);
        assert!((a.temperature.get(128, 128) - 5.5).abs() < 0.01);
        assert_eq!(a.precipitation.get(128, 128), 300.0);
    }

    struct StopAfter(Cell<usize>);

    impl Monitor for StopAfter {
        fn is_cancelled(&self) -> bool {
            self.0.set(self.0.get() + 1);
            self.0.get() > 20
        }
    }

    #[test]
    fn transport_can_cancel_and_excessive_work_is_rejected() {
        let spec = GridSpec::new(65, 65, [0.0, 0.0], [1000.0, 1000.0]);
        let terrain = flat(spec, 0.0);
        let settings = Settings {
            transport_distance_m: 1000.0,
            transport_detail_m: 10.0,
            ..Settings::default()
        };
        assert!(matches!(
            solve(&terrain, None, None, &settings, &StopAfter(Cell::new(0))),
            Err(SimError::Cancelled)
        ));
        let excessive = Settings {
            transport_distance_m: 10_000.0,
            transport_detail_m: 1.0,
            ..Settings::default()
        };
        assert!(matches!(
            solve(&terrain, None, None, &excessive, &Unmonitored),
            Err(SimError::InvalidParam { .. })
        ));
    }

    struct Progress(Cell<f32>);

    impl Monitor for Progress {
        fn report(&self, fraction: f32) {
            assert!(fraction >= self.0.get());
            self.0.set(fraction);
        }
    }

    #[test]
    fn transport_reports_completion() {
        let terrain = flat(GridSpec::new(9, 9, [0.0, 0.0], [128.0, 128.0]), 0.0);
        let monitor = Progress(Cell::new(0.0));
        solve(&terrain, None, None, &Settings::default(), &monitor).unwrap();
        assert_eq!(monitor.0.get(), 1.0);
    }
}
