//! Configure numeric inspector fields from the node schemas.

use terrain_core::params::{ParamDef, ParamKind, ParamValue, ScrubScale};

use crate::number_field::NumberRange;

pub fn number_range(def: &ParamDef, world_size: [f64; 2]) -> Option<NumberRange> {
    let (min, max, range) = match def.kind {
        ParamKind::Float { min, max, step } => (min, max, NumberRange::new(min, max, step)),
        ParamKind::Int { min, max } => {
            let (min, max) = (min as f64, max as f64);
            (min, max, NumberRange::new(min, max, 1.0).integer())
        }
        _ => return None,
    };
    Some(match def.scrub_scale {
        Some(ScrubScale::ShiftedLog { knee }) => range.shifted_log(knee),
        Some(ScrubScale::Logarithmic) => range.logarithmic(),
        Some(ScrubScale::WorldPosition { axis }) => world_size.get(axis).map_or(range, |size| range.scrub_span(*size)),
        // Preserve the existing mapping for schemas without explicit metadata.
        None if min > 0.0 && max / min >= 100.0 => range.logarithmic(),
        None => range,
    })
}

pub fn number_value(def: &ParamDef, value: f64) -> ParamValue {
    if matches!(def.kind, ParamKind::Int { .. }) {
        ParamValue::Int(value as i64)
    } else {
        ParamValue::Float(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn world_positions_select_their_own_axis() {
        let x = ParamDef::metres("pos_x_m", "Position X", 0.0, -1_000_000.0, 1_000_000.0)
            .scrub_world_position(0);
        let y = ParamDef::metres("pos_y_m", "Position Y", 0.0, -1_000_000.0, 1_000_000.0)
            .scrub_world_position(1);
        assert_eq!(number_range(&x, [8000.0, 4000.0]).unwrap().scrub_distance(), 8000.0);
        assert_eq!(number_range(&y, [8000.0, 4000.0]).unwrap().scrub_distance(), 4000.0);
    }
}
