//! The settings panel: one control per parameter of the selected node.
//!
//! Floats and ints get sliders (logarithmic when the range spans 100× or
//! more), booleans a toggle, choices a row of buttons. Curves, gradients,
//! files, text and polygons are shown but not editable yet.

use gpui_kit::component::slider::SliderState;
use terrain_core::params::{ParamDef, ParamKind, ParamValue};

/// Slider positions for log-scaled parameters.
const LOG_STEPS: f32 = 1000.0;

/// How a numeric parameter maps onto its slider.
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub min: f64,
    pub max: f64,
    pub log: bool,
    pub int: bool,
}

impl Scale {
    pub fn of(def: &ParamDef) -> Option<Self> {
        let (min, max, int) = match def.kind {
            ParamKind::Float { min, max, .. } => (min, max, false),
            ParamKind::Int { min, max } => (min as f64, max as f64, true),
            _ => return None,
        };
        Some(Self { min, max, log: min > 0.0 && max / min >= 100.0, int })
    }

    pub fn to_slider(self, v: f64) -> f32 {
        let v = v.clamp(self.min, self.max);
        if self.log {
            ((v / self.min).ln() / (self.max / self.min).ln() * LOG_STEPS as f64) as f32
        } else {
            v as f32
        }
    }

    pub fn from_slider(self, s: f32) -> f64 {
        let v = if self.log {
            self.min * (self.max / self.min).powf(s as f64 / LOG_STEPS as f64)
        } else {
            s as f64
        };
        let v = if self.int { v.round() } else { round_sig(v, 3) };
        v.clamp(self.min, self.max)
    }

    pub fn value(self, v: f64) -> ParamValue {
        if self.int { ParamValue::Int(v as i64) } else { ParamValue::Float(v) }
    }

    pub fn slider(self, value: f64, step: Option<f64>) -> SliderState {
        let (min, max, step) = if self.log {
            (0.0, LOG_STEPS, 1.0)
        } else {
            let step = if self.int { 1.0 } else { step.unwrap_or((self.max - self.min) / 1000.0) };
            (self.min as f32, self.max as f32, step as f32)
        };
        SliderState::new().min(min).max(max).step(step).default_value(self.to_slider(value))
    }
}

/// `v` rounded to `digits` significant digits (keeps log sliders readable).
fn round_sig(v: f64, digits: i32) -> f64 {
    if v == 0.0 {
        return 0.0;
    }
    let scale = 10f64.powi(digits - 1 - v.abs().log10().floor() as i32);
    (v * scale).round() / scale
}

/// A parameter's display text, with its unit.
pub fn format_value(def: &ParamDef, v: &ParamValue) -> String {
    let unit = if def.unit.is_empty() { String::new() } else { format!(" {}", def.unit) };
    match v {
        ParamValue::Float(f) => {
            let text = if f.abs() >= 100.0 { format!("{f:.0}") } else { format!("{}", round_sig(*f, 3)) };
            format!("{text}{unit}")
        }
        ParamValue::Int(i) => format!("{i}{unit}"),
        ParamValue::Bool(b) => if *b { "On" } else { "Off" }.into(),
        ParamValue::Text(t) => t.clone(),
        ParamValue::Other(_) => "…".into(),
    }
}

/// A parameter's step, if it is a float.
pub fn step_of(def: &ParamDef) -> Option<f64> {
    match def.kind {
        ParamKind::Float { step, .. } => Some(step),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_scale_round_trips() {
        let s = Scale { min: 20.0, max: 20_000.0, log: true, int: false };
        for v in [20.0, 320.0, 1000.0, 20_000.0] {
            let back = s.from_slider(s.to_slider(v));
            assert!((back - v).abs() / v < 0.01, "{v} -> {back}");
        }
    }
}
