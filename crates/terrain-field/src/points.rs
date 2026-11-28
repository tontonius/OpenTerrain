//! Point sets: vegetation and debris instances.
//!
//! A point is a position in world metres (x and y from the world origin, the
//! same corner as row 0 / column 0 of exported images; z is the terrain
//! height in metres), a rotation about the vertical axis in degrees (0° along
//! +X, 90° along +Y, like every direction in the app), a scale factor and a
//! species.

use crate::error::{FieldError, Result};
use crate::grid::{Grid, GridSpec};
use crate::seed::{fnv1a64, mix64};

/// Values stored per point in [`PointSet::data`].
pub const STRIDE: usize = 5;

/// One point, as read from a [`PointSet`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x_m: f32,
    pub y_m: f32,
    pub z_m: f32,
    pub rotation_deg: f32,
    pub scale: f32,
    /// Index into [`PointSet::species`].
    pub species: u16,
}

/// Optional biological/rendering data. None means unknown, so legacy points
/// do not acquire invented ages, sizes or health values. IDs stay exact u64s.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct PlantAttributes {
    pub stable_id: u64,
    pub age_yr: Option<f32>,
    pub height_m: Option<f32>,
    pub canopy_radius_m: Option<f32>,
    pub health: Option<f32>,
    pub wind_stiffness: Option<f32>,
    pub size_factor: Option<f32>,
}

impl PlantAttributes {
    pub fn validate(self) -> Result<()> {
        for (name, value) in [
            ("age_yr", self.age_yr),
            ("height_m", self.height_m),
            ("canopy_radius_m", self.canopy_radius_m),
            ("wind_stiffness", self.wind_stiffness),
            ("size_factor", self.size_factor),
        ] {
            if value.is_some_and(|v| !v.is_finite() || v < 0.0) {
                return Err(FieldError::InvalidPointSet(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        if self
            .health
            .is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err(FieldError::InvalidPointSet(
                "health must be finite and in 0..1".into(),
            ));
        }
        Ok(())
    }
}

/// Stable identity for a legacy point, independent of tile and point order.
pub fn initial_point_id(species: &str, point: Point) -> u64 {
    let mut hash = fnv1a64(species.as_bytes());
    for bits in [
        point.x_m.to_bits(),
        point.y_m.to_bits(),
        point.z_m.to_bits(),
        point.rotation_deg.to_bits(),
        point.scale.to_bits(),
    ] {
        hash = mix64(hash ^ u64::from(bits));
    }
    hash
}

/// A list of points over a region of the world.
#[derive(Clone, Debug, PartialEq)]
pub struct PointSet {
    /// The region and resolution the points were generated for.
    pub spec: GridSpec,
    /// `x_m, y_m, z_m, rotation_deg, scale` per point, in generation order.
    pub data: Vec<f32>,
    /// Species of each point, as an index into `species`.
    pub species_index: Vec<u16>,
    /// Species names (e.g. `scots_pine`), as written to exported files.
    pub species: Vec<String>,
    /// Sparse, aligned attributes. None means every point is legacy; each
    /// inner None means that one point has no attributes.
    pub attributes: Option<Vec<Option<PlantAttributes>>>,
}

impl PointSet {
    /// An empty set with one species.
    pub fn new(spec: GridSpec, species: &str) -> Self {
        Self {
            spec,
            data: Vec::new(),
            species_index: Vec::new(),
            species: vec![species.to_string()],
            attributes: None,
        }
    }

    pub fn len(&self) -> usize {
        self.species_index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.species_index.is_empty()
    }

    pub fn push(&mut self, p: Point) {
        self.data
            .extend_from_slice(&[p.x_m, p.y_m, p.z_m, p.rotation_deg, p.scale]);
        self.species_index.push(p.species);
        if let Some(attributes) = &mut self.attributes {
            attributes.push(None);
        }
    }

    pub fn push_with_attributes(&mut self, p: Point, attributes: PlantAttributes) -> Result<()> {
        attributes.validate()?;
        if usize::from(p.species) >= self.species.len() {
            return Err(FieldError::InvalidPointSet(
                "species index is out of range".into(),
            ));
        }
        if self.attributes.is_none() {
            self.attributes = Some(vec![None; self.len()]);
        }
        self.push(p);
        *self
            .attributes
            .as_mut()
            .expect("created above")
            .last_mut()
            .expect("pushed above") = Some(attributes);
        Ok(())
    }

    pub fn attributes_at(&self, i: usize) -> Option<&PlantAttributes> {
        self.attributes.as_ref()?.get(i)?.as_ref()
    }

    pub fn stable_id_at(&self, i: usize) -> u64 {
        self.attributes_at(i).map_or_else(
            || initial_point_id(self.species_of(i), self.get(i)),
            |attributes| attributes.stable_id,
        )
    }

    pub fn validate(&self) -> Result<()> {
        if self.data.len() != self.len() * STRIDE {
            return Err(FieldError::InvalidPointSet(
                "transform count differs from species count".into(),
            ));
        }
        if self.attributes.as_ref().is_some_and(|a| a.len() != self.len()) {
            return Err(FieldError::InvalidPointSet(
                "attribute count differs from point count".into(),
            ));
        }
        for i in 0..self.len() {
            if usize::from(self.species_index[i]) >= self.species.len() {
                return Err(FieldError::InvalidPointSet(
                    "species index is out of range".into(),
                ));
            }
            if !self.data[i * STRIDE..(i + 1) * STRIDE]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err(FieldError::InvalidPointSet(
                    "point transform must be finite".into(),
                ));
            }
            if let Some(attributes) = self.attributes_at(i) {
                attributes.validate()?;
            }
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.data.capacity() * std::mem::size_of::<f32>()
            + self.species_index.capacity() * std::mem::size_of::<u16>()
            + self.attributes.as_ref().map_or(0, |a| {
                a.capacity() * std::mem::size_of::<Option<PlantAttributes>>()
            })
            + self.species.iter().map(|s| s.capacity()).sum::<usize>()
    }

    pub fn get(&self, i: usize) -> Point {
        let d = &self.data[i * STRIDE..i * STRIDE + STRIDE];
        Point {
            x_m: d[0],
            y_m: d[1],
            z_m: d[2],
            rotation_deg: d[3],
            scale: d[4],
            species: self.species_index[i],
        }
    }

    /// The points inside `spec`'s area (edges included), with `spec` as
    /// their region.
    pub fn within(&self, spec: GridSpec) -> PointSet {
        let (x0, y0) = (spec.origin_m[0], spec.origin_m[1]);
        let (x1, y1) = (x0 + spec.extent_m[0], y0 + spec.extent_m[1]);
        let mut out = PointSet {
            spec,
            data: Vec::new(),
            species_index: Vec::new(),
            species: self.species.clone(),
            attributes: None,
        };
        for (i, p) in self.iter().enumerate() {
            let (x, y) = (p.x_m as f64, p.y_m as f64);
            if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
                out.push(p);
                if let Some(attributes) = self.attributes_at(i) {
                    let count = out.len();
                    let lane = out.attributes.get_or_insert_with(|| vec![None; count]);
                    *lane.last_mut().expect("point just pushed") = Some(*attributes);
                }
            }
        }
        out
    }

    pub fn iter(&self) -> impl Iterator<Item = Point> + '_ {
        (0..self.len()).map(|i| self.get(i))
    }

    /// Species name of point `i`.
    pub fn species_of(&self, i: usize) -> &str {
        &self.species[self.species_index[i] as usize]
    }

    /// Lowest and highest point z, in metres (`(0, 0)` when empty).
    pub fn z_range(&self) -> (f32, f32) {
        if self.is_empty() {
            return (0.0, 0.0);
        }
        self.iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p.z_m), hi.max(p.z_m))
            })
    }

    /// A mask of `spec` that is 1 at the sample nearest each point, for
    /// previewing a point set as an image.
    pub fn rasterise(&self, spec: GridSpec) -> Grid {
        let mut grid = Grid::filled(spec, 0.0);
        let (w, h) = (spec.width as i64, spec.height as i64);
        for p in self.iter() {
            let i = spec.column_at(p.x_m as f64).round() as i64;
            let j = spec.row_at(p.y_m as f64).round() as i64;
            if (0..w).contains(&i) && (0..h).contains(&j) {
                grid.data[(j * w + i) as usize] = 1.0;
            }
        }
        grid
    }

    /// The points as CSV: a header row `x,y,z,rotation_deg,scale,species`
    /// then one row per point; positions and heights in metres to the
    /// millimetre.
    pub fn to_csv(&self) -> String {
        let mut out = String::with_capacity(self.len() * 48 + 64);
        out.push_str("x,y,z,rotation_deg,scale,species\n");
        for (i, p) in self.iter().enumerate() {
            use std::fmt::Write as _;
            let _ = writeln!(
                out,
                "{:.3},{:.3},{:.3},{:.2},{:.4},{}",
                p.x_m,
                p.y_m,
                p.z_m,
                p.rotation_deg,
                p.scale,
                self.species_of(i)
            );
        }
        out
    }

    /// The points as JSON: `columns` names the values in each row of
    /// `points`, which holds numbers and the species name, as in the CSV.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(self.len() * 56 + 256);
        out.push_str("{\n  \"generator\": \"LibreTerrain\",\n  \"version\": 1,\n");
        out.push_str("  \"columns\": [\"x\", \"y\", \"z\", \"rotation_deg\", \"scale\", \"species\"],\n");
        let species: Vec<String> = self.species.iter().map(|s| json_string(s)).collect();
        out.push_str(&format!("  \"species\": [{}],\n", species.join(", ")));
        out.push_str(&format!("  \"count\": {},\n  \"points\": [", self.len()));
        for (i, p) in self.iter().enumerate() {
            use std::fmt::Write as _;
            let sep = if i == 0 { "\n    " } else { ",\n    " };
            let _ = write!(
                out,
                "{sep}[{:.3}, {:.3}, {:.3}, {:.2}, {:.4}, {}]",
                p.x_m, p.y_m, p.z_m, p.rotation_deg, p.scale, species[p.species as usize]
            );
        }
        out.push_str(if self.is_empty() { "]\n}\n" } else { "\n  ]\n}\n" });
        out
    }
}

fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    fn sample() -> PointSet {
        let spec = GridSpec::full_world(&World::default(), 5).unwrap();
        let mut s = PointSet::new(spec, "scots_pine");
        s.push(Point {
            x_m: 0.0,
            y_m: 2048.0,
            z_m: 100.5,
            rotation_deg: 90.0,
            scale: 1.25,
            species: 0,
        });
        s.push(Point {
            x_m: 8192.0,
            y_m: 8192.0,
            z_m: -3.0,
            rotation_deg: 359.5,
            scale: 0.5,
            species: 0,
        });
        s
    }

    #[test]
    fn csv_and_json_list_every_point() {
        let s = sample();
        assert_eq!(
            s.to_csv(),
            "x,y,z,rotation_deg,scale,species\n\
             0.000,2048.000,100.500,90.00,1.2500,scots_pine\n\
             8192.000,8192.000,-3.000,359.50,0.5000,scots_pine\n"
        );
        let json: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
        assert_eq!(json["count"], 2);
        assert_eq!(json["points"][1][0], 8192.0);
        assert_eq!(json["points"][0][5], "scots_pine");
        let empty = PointSet::new(s.spec, "x");
        let json: serde_json::Value = serde_json::from_str(&empty.to_json()).unwrap();
        assert_eq!(json["points"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn rasterise_marks_nearest_samples() {
        let s = sample();
        let g = s.rasterise(s.spec);
        assert_eq!(g.get(0, 1), 1.0);
        assert_eq!(g.get(4, 4), 1.0);
        assert_eq!(g.data.iter().filter(|v| **v > 0.0).count(), 2);
        assert_eq!(s.z_range(), (-3.0, 100.5));
    }

    #[test]
    fn optional_attributes_follow_points_without_changing_legacy_layout() {
        let mut set = PointSet::new(GridSpec::new(9, 9, [0.0, 0.0], [8.0, 8.0]), "pine");
        set.species.push("oak".into());
        let first = Point {
            x_m: 1.0,
            y_m: 1.0,
            z_m: 0.0,
            rotation_deg: 0.0,
            scale: 1.0,
            species: 0,
        };
        let second = Point {
            x_m: 7.0,
            y_m: 7.0,
            species: 1,
            ..first
        };
        set.push(first);
        let id = (1u64 << 54) + 7;
        set.push_with_attributes(
            second,
            PlantAttributes {
                stable_id: id,
                age_yr: Some(12.0),
                height_m: Some(4.5),
                canopy_radius_m: Some(2.0),
                health: Some(0.8),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(set.data.len(), 2 * STRIDE);
        assert_eq!(set.attributes_at(0), None);
        assert_eq!(set.stable_id_at(1), id);
        assert_eq!(set.stable_id_at(0), initial_point_id("pine", first));
        assert!(set.bytes() > set.data.len() * 4 + set.species_index.len() * 2);
        let cropped = set.within(GridSpec::new(3, 3, [6.0, 6.0], [2.0, 2.0]));
        assert_eq!(cropped.len(), 1);
        assert_eq!(cropped.get(0).species, 1);
        assert_eq!(cropped.attributes_at(0).unwrap().age_yr, Some(12.0));
        assert_eq!(cropped.stable_id_at(0), id);
        let mut legacy = PointSet::new(set.spec, "pine");
        legacy.push(first);
        assert_eq!(legacy.attributes, None);
        assert_eq!(legacy.data.len(), STRIDE);
        assert_eq!(
            legacy.to_csv(),
            "x,y,z,rotation_deg,scale,species\n1.000,1.000,0.000,0.00,1.0000,pine\n"
        );
        assert!(legacy.validate().is_ok());
    }

    #[test]
    fn validation_rejects_bad_attributes_counts_and_species() {
        let spec = GridSpec::new(3, 3, [0.0, 0.0], [2.0, 2.0]);
        let point = Point {
            x_m: 1.0,
            y_m: 1.0,
            z_m: 0.0,
            rotation_deg: 0.0,
            scale: 1.0,
            species: 0,
        };
        let mut set = PointSet::new(spec, "pine");
        set.push(point);
        assert!(
            set.push_with_attributes(
                point,
                PlantAttributes {
                    stable_id: 1,
                    health: Some(f32::NAN),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            set.push_with_attributes(
                point,
                PlantAttributes {
                    stable_id: 1,
                    age_yr: Some(-1.0),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert_eq!(set.len(), 1);
        set.attributes = Some(Vec::new());
        assert!(set.validate().is_err());
        set.attributes = None;
        set.species_index[0] = 7;
        assert!(set.validate().is_err());
        assert!(set.within(spec).validate().is_err());
        set.species_index[0] = 0;
        set.data.pop();
        assert!(set.validate().is_err());
    }
}
