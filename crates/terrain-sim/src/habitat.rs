//! Optional habitat responses. Curve x coordinates are normalized within a
//! fixed physical domain. Missing inputs are excluded from combinations.

/// Stable factor order, also used for deterministic limiting-factor ties.
pub const FACTORS: [&str; 8] = [
    "slope",
    "altitude",
    "moisture",
    "temperature",
    "precipitation",
    "soil_depth",
    "light",
    "aspect",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseMode {
    Legacy,
    Gaussian,
    Curve,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combination {
    Product,
    GeometricMean,
    Minimum,
}

/// Monotone cubic interpolation matching the editor's normalized Curve.
#[derive(Clone, Debug)]
pub struct ResponseCurve {
    xs: Vec<f64>,
    ys: Vec<f64>,
    tangents: Vec<f64>,
}

impl ResponseCurve {
    /// `points` have already been validated and sorted by the node schema.
    pub fn new(points: &[(f64, f64)]) -> Self {
        assert!(points.len() >= 2);
        let xs: Vec<_> = points.iter().map(|p| p.0).collect();
        let ys: Vec<_> = points.iter().map(|p| p.1).collect();
        let slopes: Vec<_> = points
            .windows(2)
            .map(|p| (p[1].1 - p[0].1) / (p[1].0 - p[0].0))
            .collect();
        let n = points.len();
        let mut tangents = vec![0.0; n];
        tangents[0] = slopes[0];
        tangents[n - 1] = slopes[n - 2];
        for i in 1..n - 1 {
            tangents[i] = if slopes[i - 1] * slopes[i] <= 0.0 {
                0.0
            } else {
                (slopes[i - 1] + slopes[i]) * 0.5
            };
        }
        for i in 0..n - 1 {
            if slopes[i] == 0.0 {
                tangents[i] = 0.0;
                tangents[i + 1] = 0.0;
                continue;
            }
            let (a, b) = (tangents[i] / slopes[i], tangents[i + 1] / slopes[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let k = 3.0 / s.sqrt();
                tangents[i] = k * a * slopes[i];
                tangents[i + 1] = k * b * slopes[i];
            }
        }
        Self { xs, ys, tangents }
    }

    pub fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let mut i = 0;
        while x > self.xs[i + 1] {
            i += 1;
        }
        let h = self.xs[i + 1] - self.xs[i];
        let t = (x - self.xs[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.ys[i]
            + (t3 - 2.0 * t2 + t) * h * self.tangents[i]
            + (-2.0 * t3 + 3.0 * t2) * self.ys[i + 1]
            + (t3 - t2) * h * self.tangents[i + 1]
    }
}

#[derive(Clone, Debug)]
pub struct Response {
    pub mode: ResponseMode,
    /// Fixed physical x domain; for aspect this is angular distance from the optimum.
    pub domain: [f32; 2],
    pub optimum: f32,
    /// Gaussian standard deviation in the factor's physical unit.
    pub tolerance: f32,
    pub curve: ResponseCurve,
    pub circular: bool,
}

impl Response {
    /// A factor is absent if no physical input exists and it has no legacy value.
    pub fn eval(&self, raw: Option<f32>, legacy: Option<f32>) -> Option<f32> {
        if self.mode == ResponseMode::Legacy {
            return legacy;
        }
        let value = raw.filter(|v| v.is_finite())?;
        let distance = if self.circular {
            (value - self.optimum)
                .rem_euclid(360.0)
                .min((self.optimum - value).rem_euclid(360.0))
        } else {
            value - self.optimum
        };
        let suitability = match self.mode {
            ResponseMode::Legacy => unreachable!(),
            ResponseMode::Gaussian => libm::expf(-0.5 * (distance / self.tolerance.max(0.001)).powi(2)),
            ResponseMode::Curve => {
                let x = if self.circular { distance } else { value };
                let u = ((x - self.domain[0]) / (self.domain[1] - self.domain[0])).clamp(0.0, 1.0);
                self.curve.eval(u as f64) as f32
            }
        };
        Some(suitability.clamp(0.0, 1.0))
    }
}

#[derive(Clone, Debug)]
pub struct HabitatResponses {
    pub factors: [Response; 8],
    pub combination: Combination,
}

/// Combines present factors; 0 means no limiting factor, otherwise 1..8 in
/// [`FACTORS`] order. Equal values resolve to the first factor.
pub fn combine(values: &[Option<f32>; 8], mode: Combination) -> (f32, u8) {
    let mut product = 1.0f32;
    let mut min = 1.0f32;
    let mut limiting = 0u8;
    let mut count = 0;
    for (i, value) in values.iter().enumerate() {
        if let Some(value) = value {
            let v = value.clamp(0.0, 1.0);
            product *= v;
            count += 1;
            if limiting == 0 || v < min {
                min = v;
                limiting = i as u8 + 1;
            }
        }
    }
    if count == 0 {
        return (1.0, 0);
    }
    let suitability = match mode {
        Combination::Product => product,
        Combination::GeometricMean => libm::powf(product, 1.0 / count as f32),
        Combination::Minimum => min,
    };
    (suitability, limiting)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve() -> ResponseCurve {
        ResponseCurve::new(&[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)])
    }
    #[test]
    fn gaussian_optimum_and_tolerance_are_physical() {
        let r = Response {
            mode: ResponseMode::Gaussian,
            domain: [-50.0, 50.0],
            optimum: 20.0,
            tolerance: 5.0,
            curve: curve(),
            circular: false,
        };
        assert_eq!(r.eval(Some(20.0), None), Some(1.0));
        assert!((r.eval(Some(25.0), None).unwrap() - (-0.5f32).exp()).abs() < 1e-6);
        assert!(r.eval(Some(-50.0), None).unwrap() < 1e-30);
        assert_eq!(r.eval(None, None), None);
    }
    #[test]
    fn circular_aspect_has_no_north_seam() {
        let r = Response {
            mode: ResponseMode::Gaussian,
            domain: [0.0, 180.0],
            optimum: 0.0,
            tolerance: 30.0,
            curve: curve(),
            circular: true,
        };
        assert_eq!(r.eval(Some(359.0), None), r.eval(Some(1.0), None));
        let r = Response {
            mode: ResponseMode::Curve,
            ..r
        };
        assert_eq!(r.eval(Some(359.0), None), r.eval(Some(1.0), None));
    }
    #[test]
    fn combinations_exclude_missing_and_break_ties_by_factor_order() {
        let mut v = [None; 8];
        assert_eq!(combine(&v, Combination::GeometricMean), (1.0, 0));
        v[0] = Some(0.25);
        v[2] = Some(0.25);
        assert_eq!(combine(&v, Combination::Minimum), (0.25, 1));
        assert_eq!(combine(&v, Combination::Product), (0.0625, 1));
        assert_eq!(combine(&v, Combination::GeometricMean), (0.25, 1));
    }
    #[test]
    fn curve_matches_endpoints_and_peak() {
        let r = Response {
            mode: ResponseMode::Curve,
            domain: [0.0, 100.0],
            optimum: 0.0,
            tolerance: 1.0,
            curve: curve(),
            circular: false,
        };
        assert_eq!(r.eval(Some(0.0), None), Some(0.0));
        assert_eq!(r.eval(Some(50.0), None), Some(1.0));
        assert_eq!(r.eval(Some(100.0), None), Some(0.0));
    }
}
