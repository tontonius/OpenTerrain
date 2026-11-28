//! Optional biological metadata for vegetation nodes. These values are
//! descriptive until a later model explicitly consumes them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::params::ParamValue;

/// A documented value. Absence from the map means unknown; `estimated` is
/// explicit and must be true when no source is supplied for a numeric value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraitValue {
    pub value: ParamValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub estimated: bool,
}

fn is_false(value: &bool) -> bool {
    !value
}

/// Taxonomic identity differs from a group preset such as meadow grass.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeciesTraits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub taxon: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, TraitValue>,
}

impl SpeciesTraits {
    pub fn is_empty(&self) -> bool {
        self.classification.is_none() && self.taxon.is_none() && self.values.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(kind) = &self.classification
            && !matches!(kind.as_str(), "species" | "group")
        {
            return Err(CoreError::Preset(
                "classification must be 'species' or 'group'".into(),
            ));
        }
        if self.taxon.as_ref().is_some_and(|s| s.trim().is_empty()) {
            return Err(CoreError::Preset("taxon must not be empty".into()));
        }
        for (key, entry) in &self.values {
            let number = match key.as_str() {
                "shade_tolerance" | "drought_tolerance" | "frost_tolerance" => {
                    let value = entry.value.as_i64().ok_or_else(|| {
                        CoreError::Preset(format!("trait_{key} must be an integer rank from 1 to 5"))
                    })?;
                    if !(1..=5).contains(&value) {
                        return Err(CoreError::Preset(format!(
                            "trait_{key} must be an integer rank from 1 to 5"
                        )));
                    }
                    Some(value as f64)
                }
                "maximum_height_m" => bounded_number(key, &entry.value, 0.0, 150.0)?,
                "canopy_radius_m" => bounded_number(key, &entry.value, 0.0, 100.0)?,
                "lifespan_yr" => bounded_number(key, &entry.value, 0.0, 10_000.0)?,
                "growth_rate_m_per_yr" => bounded_number(key, &entry.value, 0.0, 100.0)?,
                "seed_dispersal_distance_m" => bounded_number(key, &entry.value, 0.0, 1_000_000.0)?,
                "evergreen" => {
                    if entry.value.as_bool().is_none() {
                        return Err(CoreError::Preset("trait_evergreen must be true or false".into()));
                    }
                    None
                }
                "nitrogen_preference" => {
                    if !matches!(entry.value.as_str(), Some("low" | "medium" | "high")) {
                        return Err(CoreError::Preset(
                            "trait_nitrogen_preference must be low, medium or high".into(),
                        ));
                    }
                    None
                }
                _ => return Err(CoreError::Preset(format!("unknown trait '{key}'"))),
            };
            if entry.source.as_ref().is_some_and(|s| s.trim().is_empty()) {
                return Err(CoreError::Preset(format!("trait_{key}_source must not be empty")));
            }
            if number.is_some() && entry.source.is_none() && !entry.estimated {
                return Err(CoreError::Preset(format!(
                    "trait_{key} needs a source or trait_{key}_estimated: true"
                )));
            }
        }
        Ok(())
    }
}

fn bounded_number(key: &str, value: &ParamValue, min: f64, max: f64) -> Result<Option<f64>> {
    let Some(n) = value.as_f64().filter(|n| n.is_finite() && *n >= min && *n <= max) else {
        return Err(CoreError::Preset(format!(
            "trait_{key} must be a finite number in {min}..={max}"
        )));
    };
    Ok(Some(n))
}
