//! Primitive shapes: Gradient, Cone, Hemisphere, Shape and File (import a
//! heightmap). Sizes are metres; positions are offsets from the world centre.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use terrain_core::error::{CoreError, Result};
use terrain_core::import::{ImageValues, read_height_image};
use terrain_core::ops::smoothstep64;
use terrain_core::{
    EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, ParamValue, PortDef, PortType, Value,
};

use crate::common::{angle_param, direction, height_params, heightfield_out, position, position_params};

fn primitive_schema(type_id: &str, label: &str, description: &str, params: Vec<ParamDef>) -> NodeSchema {
    NodeSchema {
        type_id: type_id.into(),
        type_version: 1,
        label: label.into(),
        category: "Primitives".into(),
        description: description.into(),
        inputs: vec![],
        outputs: vec![PortDef::new("out", "Out", PortType::Heightfield)],
        params,
        gpu: false,
    }
}

/// `base + height × profile(x, y)`, with a drivable height.
fn profile_heightfield(ctx: &EvalContext, profile: impl Fn(f64, f64) -> f64 + Sync) -> Result<Outputs> {
    let height = ctx.field("height_m");
    let base = ctx.f64("base_m");
    heightfield_out(Grid::from_fn_indexed(ctx.spec, |idx, x, y| {
        (base + height.at(idx) as f64 * profile(x, y)) as f32
    }))
}

// ---- Gradient ---------------------------------------------------------------

/// A ramp: linear across the world, or radial from a point.
pub struct Gradient {
    schema: NodeSchema,
}

impl Default for Gradient {
    fn default() -> Self {
        let mut params = vec![
            ParamDef::choice(
                "mode",
                "Mode",
                "linear",
                &[("linear", "Linear"), ("radial", "Radial (bowl)")],
            ),
            angle_param(
                "angle_deg",
                "Direction",
                0.0,
                "Linear only: the direction the ramp rises towards. 0° = +X (right), 90° = +Y (down).",
            ),
            ParamDef::metres("length_m", "Length", 8192.0, 1.0, 1_000_000.0).describe(
                "Distance over which the ramp rises from Base to Base + Height (the radius, for Radial).",
            ),
            ParamDef::choice(
                "profile",
                "Profile",
                "linear",
                &[("linear", "Straight"), ("smooth", "Smooth (eased ends)")],
            ),
        ];
        params.extend(height_params(1000.0, 0.0));
        params.extend(position_params());
        Self {
            schema: primitive_schema(
                "primitive.gradient",
                "Gradient",
                "A ramp: a straight slope across the terrain, or a radial bowl around a point.",
                params,
            ),
        }
    }
}

impl NodeKind for Gradient {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (cx, cy) = position(ctx);
        let (dx, dy) = direction(ctx.f64("angle_deg"));
        let len = ctx.f64("length_m");
        let radial = ctx.choice("mode") == "radial";
        let smooth = ctx.choice("profile") == "smooth";
        profile_heightfield(ctx, |x, y| {
            let (px, py) = (x - cx, y - cy);
            let t = if radial {
                (px * px + py * py).sqrt() / len
            } else {
                (px * dx + py * dy) / len + 0.5
            };
            let t = t.clamp(0.0, 1.0);
            if smooth { smoothstep64(0.0, 1.0, t) } else { t }
        })
    }
}

// ---- Cone and Hemisphere ----------------------------------------------------

fn round_params(radius: f64, height: f64) -> Vec<ParamDef> {
    let mut params = vec![
        ParamDef::metres("radius_m", "Radius", radius, 1.0, 1_000_000.0)
            .describe("Radius of the base, in metres."),
    ];
    params.extend(height_params(height, 0.0));
    params.extend(position_params());
    params
}

/// A cone with straight sides.
pub struct Cone {
    schema: NodeSchema,
}

impl Default for Cone {
    fn default() -> Self {
        Self {
            schema: primitive_schema(
                "primitive.cone",
                "Cone",
                "A cone with straight sides, like a simple volcano.",
                round_params(2500.0, 1500.0),
            ),
        }
    }
}

impl NodeKind for Cone {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (cx, cy) = position(ctx);
        let r = ctx.f64("radius_m");
        profile_heightfield(ctx, |x, y| {
            let d = ((x - cx) * (x - cx) + (y - cy) * (y - cy)).sqrt();
            (1.0 - d / r).max(0.0)
        })
    }
}

/// A dome (half an ellipsoid).
pub struct Hemisphere {
    schema: NodeSchema,
}

impl Default for Hemisphere {
    fn default() -> Self {
        Self {
            schema: primitive_schema(
                "primitive.hemisphere",
                "Hemisphere",
                "A rounded dome. With Height equal to Radius it is a true half sphere.",
                round_params(2500.0, 1500.0),
            ),
        }
    }
}

impl NodeKind for Hemisphere {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (cx, cy) = position(ctx);
        let r = ctx.f64("radius_m");
        profile_heightfield(ctx, |x, y| {
            let t = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (r * r);
            (1.0 - t).max(0.0).sqrt()
        })
    }
}

// ---- Shape ------------------------------------------------------------------

/// Signed distance to a shape of "radius" `r` centred at the origin
/// (negative inside), after Quilez's 2D distance functions.
fn shape_sdf(shape: &str, px: f64, py: f64, r: f64) -> f64 {
    const SQRT3: f64 = 1.732_050_807_568_877_2;
    match shape {
        "square" => {
            let (dx, dy) = (px.abs() - r, py.abs() - r);
            let outside = (dx.max(0.0) * dx.max(0.0) + dy.max(0.0) * dy.max(0.0)).sqrt();
            outside + dx.max(dy).min(0.0)
        }
        "diamond" => (px.abs() + py.abs() - r) * std::f64::consts::FRAC_1_SQRT_2,
        "hexagon" => {
            // Flat-topped hexagon with inradius r.
            let (kx, ky, kz) = (-SQRT3 * 0.5, 0.5, 1.0 / SQRT3);
            let (mut x, mut y) = (px.abs(), py.abs());
            let d = 2.0 * (kx * x + ky * y).min(0.0);
            x -= d * kx;
            y -= d * ky;
            let cx = x.clamp(-kz * r, kz * r);
            let (x, y) = (x - cx, y - r);
            (x * x + y * y).sqrt() * y.signum()
        }
        "triangle" => {
            // Equilateral triangle, point up (towards -Y), inradius r / 2.
            let k = SQRT3;
            let (mut x, mut y) = (px.abs() - r, -py + r / k);
            if x + k * y > 0.0 {
                (x, y) = ((x - k * y) * 0.5, (-k * x - y) * 0.5);
            }
            x -= x.clamp(-2.0 * r, 0.0);
            -(x * x + y * y).sqrt() * y.signum()
        }
        _ => (px * px + py * py).sqrt() - r,
    }
}

/// A flat-topped shape with a soft edge.
pub struct Shape {
    schema: NodeSchema,
}

impl Default for Shape {
    fn default() -> Self {
        let mut params = vec![
            ParamDef::choice(
                "shape",
                "Shape",
                "circle",
                &[
                    ("circle", "Circle"),
                    ("square", "Square"),
                    ("diamond", "Diamond"),
                    ("hexagon", "Hexagon"),
                    ("triangle", "Triangle"),
                ],
            ),
            ParamDef::metres("size_m", "Size", 2500.0, 1.0, 1_000_000.0)
                .describe("Distance from the centre to the edge, in metres."),
            ParamDef::metres("falloff_m", "Falloff", 800.0, 0.0, 100_000.0)
                .describe("Width of the soft edge outside the shape, in metres. 0 = a hard edge."),
            ParamDef::float("rotation_deg", "Rotation", 0.0, -360.0, 360.0).unit("°"),
        ];
        params.extend(height_params(1000.0, 0.0));
        params.extend(position_params());
        Self {
            schema: primitive_schema(
                "primitive.shape",
                "Shape",
                "A flat-topped circle, square, diamond, hexagon or triangle with a soft edge. \
                 Useful as a mask or a plateau.",
                params,
            ),
        }
    }
}

impl NodeKind for Shape {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (cx, cy) = position(ctx);
        let size = ctx.f64("size_m");
        let falloff = ctx.f64("falloff_m");
        let shape = ctx.choice("shape");
        let (c, s) = direction(-ctx.f64("rotation_deg"));
        profile_heightfield(ctx, |x, y| {
            let (px, py) = (x - cx, y - cy);
            let (rx, ry) = (px * c - py * s, px * s + py * c);
            let d = shape_sdf(&shape, rx, ry, size);
            if falloff <= 0.0 {
                if d <= 0.0 { 1.0 } else { 0.0 }
            } else {
                1.0 - smoothstep64(0.0, falloff, d)
            }
        })
    }
}

// ---- Polygons ---------------------------------------------------------------

/// A polygon prepared for fast lookups: its edges sorted into horizontal bands
/// (for the inside test) and into square cells (for the distance to the edge).
struct PolygonField {
    height: f64,
    edges: Vec<[f64; 4]>,
    /// Bounding box grown by the falloff: `[min x, min y, max x, max y]`.
    bounds: [f64; 4],
    band_y0: f64,
    band_h: f64,
    bands: Vec<Vec<u32>>,
    cell: f64,
    cells_x: usize,
    cells_y: usize,
    cells: Vec<Vec<u32>>,
    falloff: f64,
}

/// Most bands and cells per side of one polygon's lookup grids.
const POLYGON_GRID: usize = 256;

impl PolygonField {
    fn new(points: &[[f64; 2]], height: f64, centre: [f64; 2], falloff: f64) -> Self {
        let pts: Vec<[f64; 2]> = points
            .iter()
            .map(|p| [centre[0] + p[0], centre[1] + p[1]])
            .collect();
        let edges: Vec<[f64; 4]> = (0..pts.len())
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                [a[0], a[1], b[0], b[1]]
            })
            .collect();
        let mut bb = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for p in &pts {
            bb = [bb[0].min(p[0]), bb[1].min(p[1]), bb[2].max(p[0]), bb[3].max(p[1])];
        }
        // Horizontal bands for the crossing test.
        let n_bands = (edges.len() / 2).clamp(1, POLYGON_GRID);
        let band_h = ((bb[3] - bb[1]) / n_bands as f64).max(1e-9);
        let mut bands = vec![Vec::new(); n_bands];
        let band_of = |y: f64| (((y - bb[1]) / band_h) as usize).min(n_bands - 1);
        for (i, e) in edges.iter().enumerate() {
            for band in &mut bands[band_of(e[1].min(e[3]))..=band_of(e[1].max(e[3]))] {
                band.push(i as u32);
            }
        }
        // Square cells at least as large as the falloff, so a sample's nearest
        // edge within the falloff is in its own cell or the eight around it.
        let bounds = [bb[0] - falloff, bb[1] - falloff, bb[2] + falloff, bb[3] + falloff];
        let span = (bounds[2] - bounds[0]).max(bounds[3] - bounds[1]);
        let cell = (span / POLYGON_GRID as f64).max(falloff).max(1e-9);
        let cells_x = (((bounds[2] - bounds[0]) / cell) as usize + 1).min(POLYGON_GRID + 1);
        let cells_y = (((bounds[3] - bounds[1]) / cell) as usize + 1).min(POLYGON_GRID + 1);
        let mut cells = vec![Vec::new(); cells_x * cells_y];
        if falloff > 0.0 {
            let cx = |x: f64| (((x - bounds[0]) / cell) as usize).min(cells_x - 1);
            let cy = |y: f64| (((y - bounds[1]) / cell) as usize).min(cells_y - 1);
            for (i, e) in edges.iter().enumerate() {
                for j in cy(e[1].min(e[3]))..=cy(e[1].max(e[3])) {
                    for k in cx(e[0].min(e[2]))..=cx(e[0].max(e[2])) {
                        cells[j * cells_x + k].push(i as u32);
                    }
                }
            }
        }
        Self {
            height,
            edges,
            bounds,
            band_y0: bb[1],
            band_h,
            bands,
            cell,
            cells_x,
            cells_y,
            cells,
            falloff,
        }
    }

    /// Even-odd rule, so a polygon that crosses itself leaves holes.
    fn inside(&self, x: f64, y: f64) -> bool {
        let b = ((y - self.band_y0) / self.band_h).max(0.0) as usize;
        let Some(band) = self.bands.get(b) else {
            return false;
        };
        let mut inside = false;
        for &i in band {
            let [ax, ay, bx, by] = self.edges[i as usize];
            if (ay > y) != (by > y) && x < ax + (y - ay) * (bx - ax) / (by - ay) {
                inside = !inside;
            }
        }
        inside
    }

    /// Distance to the nearest edge, or infinity beyond the falloff.
    fn edge_distance(&self, x: f64, y: f64) -> f64 {
        let k = ((x - self.bounds[0]) / self.cell) as usize;
        let j = ((y - self.bounds[1]) / self.cell) as usize;
        let mut best = f64::INFINITY;
        for jj in j.saturating_sub(1)..=(j + 1).min(self.cells_y - 1) {
            for kk in k.saturating_sub(1)..=(k + 1).min(self.cells_x - 1) {
                for &i in &self.cells[jj * self.cells_x + kk] {
                    let [ax, ay, bx, by] = self.edges[i as usize];
                    let (ex, ey) = (bx - ax, by - ay);
                    let len2 = ex * ex + ey * ey;
                    let t = if len2 > 0.0 {
                        (((x - ax) * ex + (y - ay) * ey) / len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let (dx, dy) = (x - ax - t * ex, y - ay - t * ey);
                    best = best.min(dx * dx + dy * dy);
                }
            }
        }
        if best <= self.falloff * self.falloff {
            best.sqrt()
        } else {
            f64::INFINITY
        }
    }

    /// 1 inside, fading to 0 over the falloff outside.
    fn weight(&self, x: f64, y: f64) -> f64 {
        let b = &self.bounds;
        if x < b[0] || y < b[1] || x > b[2] || y > b[3] {
            return 0.0;
        }
        if self.inside(x, y) {
            return 1.0;
        }
        if self.falloff <= 0.0 {
            return 0.0;
        }
        1.0 - smoothstep64(0.0, self.falloff, self.edge_distance(x, y))
    }
}

/// Flat areas drawn as polygons on the map, each at its own height.
pub struct Polygons {
    schema: NodeSchema,
}

impl Default for Polygons {
    fn default() -> Self {
        // An irregular landmass around the centre of the world.
        let land = [
            [-2600.0, -900.0],
            [-1500.0, -2300.0],
            [400.0, -2500.0],
            [2300.0, -1400.0],
            [2700.0, 700.0],
            [1300.0, 2400.0],
            [-900.0, 2100.0],
            [-2300.0, 1200.0],
        ];
        let params = vec![
            ParamDef::polygons(
                "polygons",
                "Polygons",
                vec![terrain_core::Polygon {
                    name: "Land".into(),
                    height_m: 500.0,
                    points: land.to_vec(),
                }],
            )
            .describe(
                "Drawn on the 2D map: select the node and click Draw polygon. Each polygon is flat \
                 ground at its own height.",
            ),
            ParamDef::metres("falloff_m", "Falloff", 500.0, 0.0, 100_000.0).describe(
                "Width of the slope outside each polygon down to the ground around it, in metres. \
                 0 = a sheer edge.",
            ),
            ParamDef::choice(
                "overlap",
                "Overlap",
                "top",
                &[("top", "Later polygons on top"), ("max", "Highest wins")],
            )
            .describe(
                "Where polygons overlap: the one lower in the list covers the others (a lake or \
                 plateau drawn inside a continent), or the highest ground is kept.",
            ),
            ParamDef::metres("base_m", "Base", 0.0, -10_000.0, 10_000.0)
                .describe("Height of the ground outside every polygon (the sea floor), in metres."),
        ];
        Self {
            schema: NodeSchema {
                type_id: "primitive.polygons".into(),
                type_version: 1,
                label: "Polygons".into(),
                category: "Primitives".into(),
                description: "Flat areas drawn as polygons on the 2D map, each at its own height, \
                              with a soft slope around them. Block out continents, islands, \
                              plateaus and lakes, then add detail with noise and erosion."
                    .into(),
                inputs: vec![],
                outputs: vec![
                    PortDef::new("out", "Out", PortType::Heightfield),
                    PortDef::new("mask", "Mask", PortType::Mask),
                ],
                params,
                gpu: false,
            },
        }
    }
}

impl NodeKind for Polygons {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let centre = ctx.world.centre();
        let falloff = ctx.f64("falloff_m");
        let base = ctx.f64("base_m");
        let highest = ctx.choice("overlap") == "max";
        let fields: Vec<PolygonField> = ctx
            .polygons("polygons")
            .0
            .iter()
            .map(|p| PolygonField::new(&p.points, p.height_m, centre, falloff))
            .collect();
        let height = Grid::from_fn(ctx.spec, |x, y| {
            let mut h = base;
            for f in &fields {
                let w = f.weight(x, y);
                if w > 0.0 {
                    let over = base + (f.height - base) * w;
                    h = if highest {
                        h.max(over)
                    } else {
                        h + (f.height - h) * w
                    };
                }
            }
            h as f32
        });
        let mask = Grid::from_fn(ctx.spec, |x, y| {
            fields.iter().fold(0.0f64, |m, f| m.max(f.weight(x, y))) as f32
        });
        Ok(Outputs::from([
            ("out".to_string(), Value::Heightfield(Arc::new(height))),
            ("mask".to_string(), Value::Mask(Arc::new(mask))),
        ]))
    }
}

// ---- File -------------------------------------------------------------------

/// Import a heightmap image, stretched over the whole world.
pub struct File {
    schema: NodeSchema,
}

impl Default for File {
    fn default() -> Self {
        Self {
            schema: primitive_schema(
                "primitive.file",
                "File",
                "Import a heightmap image (EXR or 8/16-bit PNG), stretched over the whole world. \
                 Pixel (0, 0) is the world origin, as in exported files.",
                vec![
                    ParamDef::file(
                        "path",
                        "File",
                        &["*.exr ; OpenEXR heightmap", "*.png ; PNG heightmap"],
                    )
                    .describe("Relative paths are resolved from the project file's folder."),
                    ParamDef::choice(
                        "values",
                        "Values",
                        "auto",
                        &[
                            ("auto", "Auto (EXR = metres, PNG = 0..1)"),
                            ("metres", "Metres"),
                            ("normalised", "0..1 (mapped to Low..High)"),
                        ],
                    )
                    .describe("What the image's values mean."),
                    ParamDef::bool("world_range", "0..1 = world height range", true).describe(
                        "For 0..1 values: map black and white to the world's lowest and highest heights.",
                    ),
                    ParamDef::metres("low_m", "Low", 0.0, -10_000.0, 20_000.0)
                        .describe("For 0..1 values: height of black, when not using the world range."),
                    ParamDef::metres("high_m", "High", 1000.0, -10_000.0, 20_000.0)
                        .describe("For 0..1 values: height of white, when not using the world range."),
                    ParamDef::bool("flip_y", "Flip vertically", false)
                        .describe("For images whose first row is the far (Y = max) edge of the terrain."),
                ],
            ),
        }
    }
}

impl NodeKind for File {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, _ctx: &EvalContext) -> terrain_core::Reach {
        crate::common::point_wise()
    }

    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let path = ctx
            .path("path")
            .ok_or_else(|| CoreError::Image("no file chosen: pick a heightmap in the File setting".into()))?;
        let img = read_height_image(&path)?;
        let metres = match ctx.choice("values").as_str() {
            "metres" => true,
            "normalised" => false,
            _ => img.values == ImageValues::Metres,
        };
        let (lo, hi) = if ctx.bool("world_range") {
            (ctx.world.height_range_m[0], ctx.world.height_range_m[1])
        } else {
            (ctx.f32("low_m"), ctx.f32("high_m"))
        };
        let flip = ctx.bool("flip_y");
        let (sx, sy) = (ctx.world.size_m[0], ctx.world.size_m[1]);
        let (w1, h1) = ((img.width - 1) as f64, (img.height - 1) as f64);
        heightfield_out(Grid::from_fn(ctx.spec, |x, y| {
            let px = x / sx * w1;
            let py = if flip { (1.0 - y / sy) * h1 } else { y / sy * h1 };
            let v = img.sample(px, py);
            if metres { v } else { lo + v * (hi - lo) }
        }))
    }

    /// Re-read the file when it changes on disk.
    fn cache_salt(&self, params: &BTreeMap<String, ParamValue>, base_dir: Option<&Path>) -> String {
        crate::common::file_salt(params, "path", base_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::{PolygonField, shape_sdf};

    /// Distance from a point to a polygon's outline, checking every edge.
    fn brute_distance(pts: &[[f64; 2]], x: f64, y: f64) -> f64 {
        (0..pts.len())
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                let t = (((x - a[0]) * ex + (y - a[1]) * ey) / (ex * ex + ey * ey)).clamp(0.0, 1.0);
                ((x - a[0] - t * ex).powi(2) + (y - a[1] - t * ey).powi(2)).sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn polygon_weights() {
        let square = [[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]];
        let f = PolygonField::new(&square, 50.0, [1000.0, 1000.0], 40.0);
        assert_eq!(f.weight(1000.0, 1000.0), 1.0);
        assert_eq!(f.weight(1099.0, 1000.0), 1.0);
        assert!((f.weight(1120.0, 1000.0) - 0.5).abs() < 1e-9);
        assert_eq!(f.weight(1140.0, 1000.0), 0.0);
        assert_eq!(f.weight(0.0, 0.0), 0.0);
        // A hard edge.
        let hard = PolygonField::new(&square, 50.0, [0.0, 0.0], 0.0);
        assert_eq!(hard.weight(99.0, 0.0), 1.0);
        assert_eq!(hard.weight(101.0, 0.0), 0.0);
    }

    #[test]
    fn polygon_lookups_match_checking_every_edge() {
        // A star with many corners, so the bands and cells are exercised.
        let n = 180;
        let star: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let a = i as f64 / n as f64 * std::f64::consts::TAU;
                let r = if i % 2 == 0 { 3000.0 } else { 1800.0 };
                [r * libm::cos(a), r * libm::sin(a)]
            })
            .collect();
        let falloff = 150.0;
        let f = PolygonField::new(&star, 1.0, [0.0, 0.0], falloff);
        for j in 0..200 {
            for i in 0..200 {
                let (x, y) = (-3500.0 + i as f64 * 35.3, -3500.0 + j as f64 * 35.1);
                // Crossings of a ray to the left, over every edge.
                let mut inside = false;
                for k in 0..n {
                    let (a, b) = (star[k], star[(k + 1) % n]);
                    if (a[1] > y) != (b[1] > y) && x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
                        inside = !inside;
                    }
                }
                let d = brute_distance(&star, x, y);
                let expected = if inside {
                    1.0
                } else {
                    1.0 - terrain_core::ops::smoothstep64(0.0, falloff, d)
                };
                assert!((f.weight(x, y) - expected).abs() < 1e-12, "at ({x}, {y})");
            }
        }
    }

    #[test]
    fn shape_distances() {
        for shape in ["circle", "square", "diamond", "hexagon", "triangle"] {
            assert!(
                shape_sdf(shape, 0.0, 0.0, 100.0) < 0.0,
                "{shape} centre is inside"
            );
            assert!(
                shape_sdf(shape, 1000.0, 1000.0, 100.0) > 0.0,
                "{shape} far is outside"
            );
        }
        assert!((shape_sdf("circle", 150.0, 0.0, 100.0) - 50.0).abs() < 1e-9);
        assert!((shape_sdf("square", 150.0, 0.0, 100.0) - 50.0).abs() < 1e-9);
        assert!((shape_sdf("square", 0.0, -130.0, 100.0) - 30.0).abs() < 1e-9);
        assert!(
            shape_sdf("hexagon", 0.0, 99.0, 100.0) < 0.0 && shape_sdf("hexagon", 0.0, 101.0, 100.0) > 0.0
        );
    }
}
