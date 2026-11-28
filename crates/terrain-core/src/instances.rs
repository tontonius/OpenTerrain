//! Presentation buffers derived from plants. LOD never changes ecology.
use crate::error::Result;
use crate::{CoreError, points::PointSet};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct InstanceSettings {
    pub small_height_m: f32,
    pub large_height_m: f32,
    pub lod_near_m: f32,
    pub lod_far_m: f32,
    pub wind_strength: f32,
}
impl Default for InstanceSettings {
    fn default() -> Self {
        Self {
            small_height_m: 2.,
            large_height_m: 10.,
            lod_near_m: 100.,
            lod_far_m: 500.,
            wind_strength: 0.5,
        }
    }
}
impl InstanceSettings {
    pub fn from_node(node: &crate::graph::NodeInstance) -> Self {
        let defaults = Self::default();
        if node.type_id != "vegetation.instances" {
            return defaults;
        }
        let value = |key: &str, fallback| {
            node.params
                .get(key)
                .and_then(|v| v.as_f64())
                .map_or(fallback, |v| v as f32)
        };
        Self {
            small_height_m: value("small_height_m", defaults.small_height_m),
            large_height_m: value("large_height_m", defaults.large_height_m),
            lod_near_m: value("lod_near_m", defaults.lod_near_m),
            lod_far_m: value("lod_far_m", defaults.lod_far_m),
            wind_strength: value("wind_strength", defaults.wind_strength),
        }
    }
    pub fn validate(self) -> Result<()> {
        if ![
            self.small_height_m,
            self.large_height_m,
            self.lod_near_m,
            self.lod_far_m,
            self.wind_strength,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.)
            || self.small_height_m >= self.large_height_m
            || self.lod_near_m >= self.lod_far_m
            || self.wind_strength > 1.
        {
            return Err(CoreError::Project(
                "instance size thresholds and LOD distances must be finite and increasing; wind must be 0..1"
                    .into(),
            ));
        }
        Ok(())
    }
    pub fn size_class(self, height: Option<f32>) -> u8 {
        height.map_or(0, |height| {
            if height < self.small_height_m {
                1
            } else if height < self.large_height_m {
                2
            } else {
                3
            }
        })
    }
    pub fn lod(self, distance_m: f32) -> u8 {
        if distance_m < self.lod_near_m {
            0
        } else if distance_m < self.lod_far_m {
            1
        } else {
            2
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct InstanceBuffer {
    pub layout_version: u32,
    pub lod_distances_m: [f32; 2],
    pub species: String,
    pub ids: Vec<String>,
    pub transforms: Vec<[f32; 5]>,
    pub physical_sizes: Vec<[Option<f32>; 2]>,
    pub size_class: Vec<u8>,
    pub wind: Vec<f32>,
}
pub fn buffers(
    points: &PointSet,
    settings: InstanceSettings,
    max_points: usize,
) -> Result<Vec<InstanceBuffer>> {
    settings.validate()?;
    points.validate()?;
    if points.len() > max_points || points.len() > 2_000_000 {
        return Err(CoreError::Project(
            "instance buffers exceed the plant limit".into(),
        ));
    }
    let mut grouped: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for i in 0..points.len() {
        grouped.entry(points.species_of(i)).or_default().push(i);
    }
    let mut result = Vec::new();
    for (species, mut indices) in grouped {
        indices.sort_unstable_by_key(|&i| points.stable_id_at(i));
        let mut buffer = InstanceBuffer {
            layout_version: 1,
            lod_distances_m: [settings.lod_near_m, settings.lod_far_m],
            species: species.into(),
            ids: Vec::new(),
            transforms: Vec::new(),
            physical_sizes: Vec::new(),
            size_class: Vec::new(),
            wind: Vec::new(),
        };
        for i in indices {
            let p = points.get(i);
            let a = points.attributes_at(i);
            let height = a.and_then(|a| a.height_m);
            let radius = a.and_then(|a| a.canopy_radius_m);
            let id = points.stable_id_at(i);
            buffer.ids.push(format!("{id:016x}"));
            buffer
                .transforms
                .push([p.x_m, p.y_m, p.z_m, p.rotation_deg, p.scale]);
            buffer.physical_sizes.push([height, radius]);
            buffer.size_class.push(settings.size_class(height));
            buffer
                .wind
                .push(settings.wind_strength * ((crate::seed::mix64(id) >> 40) as f32 / (1u32 << 24) as f32));
        }
        result.push(buffer);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_class_and_lod_boundaries_are_explicit_and_validated() {
        let s = InstanceSettings::default();
        for (height, expected) in [
            (None, 0),
            (Some(1.99), 1),
            (Some(2.), 2),
            (Some(9.99), 2),
            (Some(10.), 3),
        ] {
            assert_eq!(s.size_class(height), expected);
        }
        for (distance, expected) in [(99., 0), (100., 1), (499., 1), (500., 2)] {
            assert_eq!(s.lod(distance), expected);
        }
        for invalid in [
            InstanceSettings {
                large_height_m: s.small_height_m,
                ..s
            },
            InstanceSettings {
                lod_far_m: s.lod_near_m,
                ..s
            },
            InstanceSettings {
                wind_strength: 1.01,
                ..s
            },
            InstanceSettings {
                small_height_m: f32::NAN,
                ..s
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }
}
