//! An artistic, pointwise approximation of Whittaker climate zones. Thresholds
//! are explicit authoring estimates, not measured vegetation boundaries.

pub const BIOMES: [&str; 9] = [
    "boreal",
    "temperate_deciduous",
    "mediterranean",
    "tropical_rainforest",
    "savanna",
    "desert",
    "alpine",
    "wetland",
    "tundra",
];

/// Stable IDs 1..9; 0 means unavailable climate. Explicit wetland wins over
/// alpine, then climate rules use lower-inclusive, upper-exclusive intervals.
pub fn classify(temperature_c: f32, precipitation_mm: f32, wetland: bool, alpine: bool) -> u8 {
    if wetland {
        return 8;
    }
    if alpine {
        return 7;
    }
    if !temperature_c.is_finite() || !precipitation_mm.is_finite() || precipitation_mm < 0.0 {
        return 0;
    }
    if temperature_c < 0.0 {
        9
    } else if precipitation_mm < 250.0 {
        6
    } else if temperature_c < 5.0 {
        1
    } else if temperature_c < 20.0 {
        if precipitation_mm < 700.0 { 3 } else { 2 }
    } else if precipitation_mm < 1800.0 {
        5
    } else {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn climates_boundaries_and_authored_overrides() {
        for (t, p, w, a, id) in [
            (-4., 800., false, false, 9),
            (2., 800., false, false, 1),
            (12., 1200., false, false, 2),
            (16., 500., false, false, 3),
            (26., 2200., false, false, 4),
            (25., 900., false, false, 5),
            (25., 249., false, false, 6),
            (5., 700., false, false, 2),
            (20., 1800., false, false, 4),
            (30., 50., true, true, 8),
            (25., 2200., false, true, 7),
        ] {
            assert_eq!(classify(t, p, w, a), id);
        }
        assert_eq!(classify(f32::NAN, 1000., false, false), 0);
        assert_eq!(classify(20., -1., false, false), 0);
    }
}
