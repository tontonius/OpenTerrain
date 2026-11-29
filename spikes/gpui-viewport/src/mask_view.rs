//! Showing masks in the viewport: a mask's values are turned into colours
//! with a ramp and draped over the terrain it belongs to.

use serde::{Deserialize, Serialize};
use terrain_core::{ColorGrid, Grid};

/// The colours a mask is shown with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskRamp {
    /// Dark indigo through red and orange to pale yellow: values stay
    /// distinct from the terrain's shading.
    #[default]
    Heat,
    /// Black to white.
    Greyscale,
}

/// Heat stops: position and sRGB colour (an inferno-like ramp, authored here).
const HEAT: [(f32, [f32; 3]); 6] = [
    (0.0, [0.04, 0.03, 0.14]),
    (0.2, [0.27, 0.06, 0.42]),
    (0.4, [0.62, 0.15, 0.40]),
    (0.6, [0.89, 0.33, 0.21]),
    (0.8, [0.98, 0.65, 0.10]),
    (1.0, [0.99, 0.96, 0.66]),
];

impl MaskRamp {
    /// The sRGB colour of mask value `v` (clamped to 0..1).
    pub fn colour(self, v: f32) -> [f32; 3] {
        let v = v.clamp(0.0, 1.0);
        match self {
            Self::Greyscale => [v; 3],
            Self::Heat => {
                let i = HEAT.iter().rposition(|(t, _)| *t <= v).unwrap_or(0).min(HEAT.len() - 2);
                let ((t0, a), (t1, b)) = (HEAT[i], HEAT[i + 1]);
                let u = (v - t0) / (t1 - t0);
                std::array::from_fn(|c| a[c] + (b[c] - a[c]) * u)
            }
        }
    }

    /// Colour every value of `mask`.
    pub fn colourise(self, mask: &Grid) -> ColorGrid {
        ColorGrid::from_fn_indexed(mask.spec, |i, _, _| {
            let [r, g, b] = self.colour(mask.data[i]);
            [r, g, b, 1.0]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::MaskRamp;

    #[test]
    fn heat_runs_dark_to_light_and_hits_its_ends() {
        let lum = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let mut last = -1.0;
        for k in 0..=100 {
            let l = lum(MaskRamp::Heat.colour(k as f32 / 100.0));
            assert!(l >= last - 1e-4, "heat gets darker at {k}");
            last = l;
        }
        assert_eq!(MaskRamp::Heat.colour(-1.0), MaskRamp::Heat.colour(0.0));
        assert_eq!(MaskRamp::Heat.colour(1.0), [0.99, 0.96, 0.66]);
        assert_eq!(MaskRamp::Greyscale.colour(0.25), [0.25; 3]);
    }
}
