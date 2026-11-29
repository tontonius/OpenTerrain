//! Configure numeric inspector fields from the node schemas.

use terrain_core::params::{ParamDef, ParamKind, ParamValue};

use crate::number_field::NumberRange;

pub fn number_range(def: &ParamDef) -> Option<NumberRange> {
    let (min, max, range) = match def.kind {
        ParamKind::Float { min, max, step } => (min, max, NumberRange::new(min, max, step)),
        ParamKind::Int { min, max } => {
            let (min, max) = (min as f64, max as f64);
            (min, max, NumberRange::new(min, max, 1.0).integer())
        }
        _ => return None,
    };
    Some(if min > 0.0 && max / min >= 100.0 { range.logarithmic() } else { range })
}

pub fn number_value(def: &ParamDef, value: f64) -> ParamValue {
    if matches!(def.kind, ParamKind::Int { .. }) {
        ParamValue::Int(value as i64)
    } else {
        ParamValue::Float(value)
    }
}
