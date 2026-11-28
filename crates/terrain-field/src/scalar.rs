//! Raw physical fields used by ecological nodes.

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::grid::{Grid, GridSpec};

/// Physical unit and the fixed range used only for preview/PNG encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldUnit {
    Celsius,
    MillimetresPerYear,
    DegreeDays,
    Metres,
    WattsPerSquareMetre,
    MegajoulesPerSquareMetre,
    MegajoulesPerSquareMetrePerYear,
    UnitlessIndex,
    Degrees,
    Years,
}

impl FieldUnit {
    pub const ALL: [Self; 10] = [
        Self::Celsius,
        Self::MillimetresPerYear,
        Self::DegreeDays,
        Self::Metres,
        Self::WattsPerSquareMetre,
        Self::MegajoulesPerSquareMetre,
        Self::MegajoulesPerSquareMetrePerYear,
        Self::UnitlessIndex,
        Self::Degrees,
        Self::Years,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Celsius => "celsius",
            Self::MillimetresPerYear => "millimetres_per_year",
            Self::DegreeDays => "degree_days",
            Self::Metres => "metres",
            Self::WattsPerSquareMetre => "watts_per_square_metre",
            Self::MegajoulesPerSquareMetre => "megajoules_per_square_metre",
            Self::MegajoulesPerSquareMetrePerYear => "megajoules_per_square_metre_per_year",
            Self::UnitlessIndex => "unitless_index",
            Self::Degrees => "degrees",
            Self::Years => "years",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Celsius => "°C",
            Self::MillimetresPerYear => "mm/yr",
            Self::DegreeDays => "degree-days",
            Self::Metres => "m",
            Self::WattsPerSquareMetre => "W/m²",
            Self::MegajoulesPerSquareMetre => "MJ/m²",
            Self::MegajoulesPerSquareMetrePerYear => "MJ/m²/year",
            Self::UnitlessIndex => "index",
            Self::Degrees => "degrees",
            Self::Years => "yr",
        }
    }

    /// Stable physical range for visual encodings, never derived from samples.
    pub fn preview_range(self) -> [f32; 2] {
        match self {
            Self::Celsius => [-50.0, 50.0],
            Self::MillimetresPerYear => [0.0, 5000.0],
            Self::DegreeDays => [0.0, 10000.0],
            Self::Metres => [0.0, 10000.0],
            Self::WattsPerSquareMetre => [0.0, 1400.0],
            Self::MegajoulesPerSquareMetre => [0.0, 12000.0],
            Self::MegajoulesPerSquareMetrePerYear => [0.0, 12000.0],
            Self::UnitlessIndex => [0.0, 10.0],
            Self::Degrees => [0.0, 360.0],
            Self::Years => [0.0, 256.0],
        }
    }

    pub fn normalize_preview(self, value: f32) -> f32 {
        if !value.is_finite() {
            return 0.0;
        }
        let [lo, hi] = self.preview_range();
        ((value - lo) / (hi - lo)).clamp(0.0, 1.0)
    }

    /// Valid raw sample, excluding `NaN` (the explicit no-data value).
    /// Physical magnitudes have no artificial upper cap.
    pub fn is_valid(self, value: f32) -> bool {
        if !value.is_finite() {
            return false;
        }
        match self {
            Self::Celsius => value >= -273.15,
            Self::MillimetresPerYear
            | Self::DegreeDays
            | Self::WattsPerSquareMetre
            | Self::MegajoulesPerSquareMetre
            | Self::MegajoulesPerSquareMetrePerYear
            | Self::UnitlessIndex
            | Self::Years => value >= 0.0,
            Self::Metres => true,
            Self::Degrees => (0.0..360.0).contains(&value),
        }
    }
}

/// A raw single-channel field with an immutable unit.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarGrid {
    pub grid: Arc<Grid>,
    pub unit: FieldUnit,
}

impl ScalarGrid {
    pub fn new(grid: Grid, unit: FieldUnit) -> Self {
        Self {
            grid: Arc::new(grid),
            unit,
        }
    }

    pub fn spec(&self) -> GridSpec {
        self.grid.spec
    }

    pub fn crop(&self, to: GridSpec) -> Self {
        Self::new(self.grid.crop(to), self.unit)
    }

    pub fn preview(&self) -> Grid {
        self.grid.map(|v| self.unit.normalize_preview(v))
    }

    /// Circular interpolation of compass directions. `NaN` marks flat aspect.
    pub fn sample_angle_m(&self, x_m: f64, y_m: f64) -> f32 {
        assert_eq!(self.unit, FieldUnit::Degrees);
        let spec = self.grid.spec;
        let fx = spec.column_at(x_m);
        let fy = spec.row_at(y_m);
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = (fx - fx.floor()) as f32;
        let ty = (fy - fy.floor()) as f32;
        let corners = [
            (self.grid.get_clamped(x0, y0), (1.0 - tx) * (1.0 - ty)),
            (self.grid.get_clamped(x0 + 1, y0), tx * (1.0 - ty)),
            (self.grid.get_clamped(x0, y0 + 1), (1.0 - tx) * ty),
            (self.grid.get_clamped(x0 + 1, y0 + 1), tx * ty),
        ];
        let (sin, cos) = corners
            .iter()
            .filter(|(v, _)| v.is_finite())
            .fold((0.0, 0.0), |(s, c), (v, w)| {
                let radians = v.to_radians();
                (s + radians.sin() * w, c + radians.cos() * w)
            });
        if sin == 0.0 && cos == 0.0 {
            f32::NAN
        } else {
            sin.atan2(cos).to_degrees().rem_euclid(360.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_values_survive_crop_and_fixed_preview() {
        let whole = GridSpec::new(5, 5, [0.0, 0.0], [40.0, 40.0]);
        let field = ScalarGrid::new(Grid::from_fn(whole, |x, _| x as f32 - 20.0), FieldUnit::Celsius);
        let cropped = field.crop(whole.window(1, 1, 3, 3));
        assert_eq!(cropped.unit, FieldUnit::Celsius);
        assert_eq!(
            cropped.grid.data,
            vec![-10.0, 0.0, 10.0, -10.0, 0.0, 10.0, -10.0, 0.0, 10.0]
        );
        assert_eq!(cropped.preview().get(1, 1), 0.5);
        assert_eq!(FieldUnit::MillimetresPerYear.normalize_preview(6000.0), 1.0);
    }

    #[test]
    fn angles_wrap_and_flat_is_missing() {
        let spec = GridSpec::new(2, 2, [0.0, 0.0], [1.0, 1.0]);
        let field = ScalarGrid::new(
            Grid {
                spec,
                data: vec![359.0, 1.0, 359.0, 1.0],
            },
            FieldUnit::Degrees,
        );
        let middle = field.sample_angle_m(0.5, 0.5);
        assert!(!(2.0..=358.0).contains(&middle), "{middle}");
        let flat = ScalarGrid::new(Grid::filled(spec, f32::NAN), FieldUnit::Degrees);
        assert!(flat.sample_angle_m(0.5, 0.5).is_nan());
    }

    #[test]
    fn unit_ranges_allow_raw_physical_magnitudes() {
        assert!(FieldUnit::Celsius.is_valid(-20.0));
        assert!(FieldUnit::MillimetresPerYear.is_valid(2000.0));
        assert!(FieldUnit::Metres.is_valid(-200.0));
        assert!(!FieldUnit::Celsius.is_valid(-300.0));
        assert!(!FieldUnit::Degrees.is_valid(360.0));
        assert!(!FieldUnit::UnitlessIndex.is_valid(f32::INFINITY));
    }
}
