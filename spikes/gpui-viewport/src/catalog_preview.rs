//! Render small, deterministic examples of node outputs without a viewport or GPU.

use std::{collections::BTreeMap, sync::Arc};

use gpui_kit::{Image, ImageFormat};
use terrain_core::points::{Point, PointSet};
use terrain_core::{
    ColorGrid, EvalContext, FieldUnit, Grid, GridSpec, NodeKind, ParamValue, PortType, ScalarGrid, Value,
    World,
};

const GRID: u32 = 41;
const DATA_ACCENT: [f32; 3] = [0.29, 0.82, 0.73];
const WIDTH: usize = 144;
const HEIGHT: usize = 100;

pub struct Samples {
    world: World,
    terrain: Arc<Grid>,
    shape: Arc<Grid>,
    mask: Arc<Grid>,
    colour: [Arc<ColorGrid>; 2],
    points: Arc<PointSet>,
}

impl Samples {
    pub fn new() -> Self {
        let world = World {
            size_m: [4096.0; 2],
            ..World::default()
        };
        let spec = GridSpec::new(GRID, GRID, [0.0; 2], world.size_m);
        let terrain = Arc::new(Grid::from_fn(spec, |x, y| {
            let (x, y) = (x / world.size_m[0], y / world.size_m[1]);
            let peak = |cx: f64, cy: f64, radius: f64| (1.0 - (x - cx).hypot(y - cy) / radius).max(0.0);
            let ridge = 1750.0 * peak(0.32, 0.39, 0.53) + 1150.0 * peak(0.66, 0.58, 0.39);
            let basin = 420.0 * peak(0.42, 0.72, 0.27);
            let detail = 70.0 * (x * 53.0 + y * 24.0).sin() * (y * 37.0 - x * 23.0).sin();
            (ridge - basin + detail - 90.0 + 240.0 * x) as f32
        }));
        let shape = Arc::new(Grid::from_fn(spec, |x, y| {
            let [cx, cy] = world.centre();
            700.0 * (1.0 - (x - cx).hypot(y - cy) / 1600.0).max(0.0) as f32
        }));
        let mask = Arc::new(Grid::from_fn(spec, |x, y| {
            let (x, y) = (x / world.size_m[0], y / world.size_m[1]);
            (1.0 - (x - 0.40 + 0.17 * (8.0 * y).sin()).abs() * 2.3).clamp(0.0, 1.0) as f32
        }));
        let colour = [
            Arc::new(ColorGrid::from_fn_indexed(spec, |i, _, _| {
                let t = world.normalise(terrain.data[i]).clamp(0.0, 1.0);
                [0.22 + 0.56 * t, 0.42 + 0.29 * t, 0.29 + 0.33 * t, 1.0]
            })),
            Arc::new(ColorGrid::from_fn_indexed(spec, |i, _, _| {
                let t = mask.data[i];
                [0.24 + 0.63 * t, 0.25 + 0.34 * t, 0.43 - 0.16 * t, 1.0]
            })),
        ];
        let mut points = PointSet::new(spec, "scots_pine");
        for j in 1..13 {
            for i in 1..13 {
                let x = (f64::from(i) + 0.28 * f64::from(j * 7 + i).sin()) * 290.0;
                let y = (f64::from(j) + 0.33 * f64::from(i * 5 + j).cos()) * 290.0;
                if mask.sample_bilinear_m(x, y) > 0.35 {
                    points.push(Point {
                        x_m: x as f32,
                        y_m: y as f32,
                        z_m: terrain.sample_bilinear_m(x, y),
                        rotation_deg: 0.0,
                        scale: 1.0,
                        species: 0,
                    });
                }
            }
        }
        Self {
            world,
            terrain,
            shape,
            mask,
            colour,
            points: Arc::new(points),
        }
    }

    pub fn preview(&self, node: &dyn NodeKind) -> Option<Arc<Image>> {
        let schema = node.schema();
        // Local HighMap experiments invoke a separate executable at its own resolution.
        if schema.type_id.starts_with("hm.") {
            return None;
        }
        // Import nodes display the kind of content they bring in, using local sample data.
        match schema.type_id.as_str() {
            "primitive.file" => {
                return self.render(&Value::Heightfield(self.terrain.clone()), false, DATA_ACCENT);
            }
            "colour.image" => {
                return self.render(&Value::ColorMap(self.colour[1].clone()), false, DATA_ACCENT);
            }
            _ => {}
        }
        let spec = self.terrain.spec;
        let mut params = match schema.type_id.as_str() {
            "adjust.curve" => BTreeMap::from([(
                "curve".into(),
                ParamValue::Other(serde_json::json!([
                    [0.0, 0.0],
                    [0.44, 0.19],
                    [0.73, 0.82],
                    [1.0, 1.0]
                ])),
            )]),
            "adjust.transform" => BTreeMap::from([("rotation_deg".into(), ParamValue::Float(42.0))]),
            "adjust.clamp" => BTreeMap::from([("high_m".into(), ParamValue::Float(670.0))]),
            "adjust.terrace" => BTreeMap::from([
                ("step_m".into(), ParamValue::Float(320.0)),
                ("sharpness".into(), ParamValue::Float(0.94)),
            ]),
            "adjust.fractal_terraces" => BTreeMap::from([("spacing_m".into(), ParamValue::Float(280.0))]),
            "adjust.stratify" => BTreeMap::from([
                ("spacing_m".into(), ParamValue::Float(200.0)),
                ("tilt_deg".into(), ParamValue::Float(15.0)),
            ]),
            "simulate.rivers" => BTreeMap::from([("width_m".into(), ParamValue::Float(270.0))]),
            "vegetation.ecosystem" => BTreeMap::from([
                ("years".into(), ParamValue::Int(5)),
                ("seeds_per_parent".into(), ParamValue::Int(2)),
                (
                    "species_config".into(),
                    ParamValue::Text(
                        serde_json::json!([{
                            "name": "scots_pine",
                            "maximum_height_m": 24.0,
                            "canopy_radius_m": 4.0,
                            "lifespan_yr": 150.0,
                            "growth_rate_m_per_yr": 1.0,
                            "maturity_yr": 4.0,
                            "shade_tolerance": 0.3,
                            "drought_tolerance": 0.5,
                            "optimum_temperature_c": 15.0,
                            "temperature_tolerance_c": 10.0,
                            "estimated": true
                        }])
                        .to_string(),
                    ),
                ),
            ]),
            "primitive.polygons" => BTreeMap::from([(
                "polygons".into(),
                ParamValue::Other(serde_json::json!([
                    {"name": "Plateau", "height_m": 700.0, "points": [[-1450,-480],[-630,-1300],[630,-550],[380,620],[-1040,940]]},
                    {"name": "Mesa", "height_m": 365.0, "points": [[520,1050],[690,300],[1580,440],[1530,1330]]}
                ])),
            )]),
            _ => BTreeMap::new(),
        };
        // A sparse scatter still reads at thumbnail size and avoids generating a full forest.
        if schema.param("spacing_m").is_some() && schema.category == "Vegetation" {
            params.insert("spacing_m".into(), ParamValue::Float(140.0));
        }
        let disturbance = matches!(
            schema.type_id.as_str(),
            "simulate.fire"
                | "simulate.flood"
                | "simulate.avalanche"
                | "simulate.landslide"
                | "simulate.grazing"
        );
        let inputs = schema
            .inputs
            .iter()
            .filter_map(|port| {
                // Use sample content on otherwise empty layers and plant/map processors.
                let optional_demo = matches!(
                    port.key.as_str(),
                    "color_1" | "mask_1" | "layer_1" | "layer_2" | "canopy" | "moisture" | "undergrowth"
                ) || port.ty == PortType::PointSet
                    || (disturbance && matches!(port.key.as_str(), "trigger" | "fuel" | "snow" | "depth"));
                if port.optional && !optional_demo {
                    return None;
                }
                let value = match port.ty {
                    PortType::Heightfield if matches!(port.key.as_str(), "b" | "shape") => {
                        Value::Heightfield(self.shape.clone())
                    }
                    PortType::Heightfield => Value::Heightfield(self.terrain.clone()),
                    PortType::Mask if matches!(port.key.as_str(), "b" | "layer_2") => {
                        Value::Mask(Arc::new(Grid::from_fn(spec, |x, _| {
                            (x / self.world.size_m[0]) as f32
                        })))
                    }
                    PortType::Mask => Value::Mask(self.mask.clone()),
                    PortType::ScalarField => {
                        let unit = port.unit?;
                        let (lo, hi) = match unit {
                            FieldUnit::Celsius => (-4.0, 24.0),
                            FieldUnit::MillimetresPerYear => (180.0, 2500.0),
                            FieldUnit::DegreeDays => (240.0, 1400.0),
                            FieldUnit::Metres => (0.25, 2.0),
                            FieldUnit::Degrees => (0.0, 360.0),
                            _ => (0.0, 4.0),
                        };
                        let grid =
                            Grid::from_fn(spec, |x, y| lo + (hi - lo) * self.mask.sample_bilinear_m(x, y));
                        Value::Scalar(Arc::new(ScalarGrid::new(grid, unit)))
                    }
                    PortType::ColorMap => Value::ColorMap(
                        self.colour[usize::from(matches!(port.key.as_str(), "b" | "color_1"))].clone(),
                    ),
                    PortType::PointSet => Value::Points(self.points.clone()),
                };
                Some((port.key.clone(), value))
            })
            .collect();

        let ctx = EvalContext::new(
            &self.world,
            spec,
            self.world.seed,
            &schema.type_id,
            schema,
            &params,
            inputs,
        );
        let outputs = node.evaluate(&ctx).ok()?;
        // Show the actual water/snow effect instead of the passthrough terrain.
        let overlay = match schema.type_id.as_str() {
            "simulate.lakes" => Some("lakes"),
            "simulate.rivers" => Some("river"),
            "simulate.sea" => Some("sea"),
            "simulate.snow" | "simulate.snowfield" => Some("snow"),
            _ => None,
        };
        let value = overlay
            .and_then(|key| outputs.get(key))
            .or_else(|| {
                schema
                    .outputs
                    .iter()
                    .filter_map(|p| outputs.get(&p.key))
                    .find(|v| matches!(v, Value::Points(points) if !points.is_empty()))
            })
            .or_else(|| {
                schema
                    .outputs
                    .iter()
                    .filter_map(|p| outputs.get(&p.key))
                    .find(|v| !matches!(v, Value::Points(points) if points.is_empty()))
            })?;
        let has_terrain = schema.inputs.iter().any(|port| port.ty == PortType::Heightfield);
        let accent = match (overlay, disturbance) {
            (Some("snow"), _) => [0.95, 0.97, 1.0],
            (Some(_), _) => [0.18, 0.68, 0.90],
            (None, true) => [0.96, 0.54, 0.26],
            (None, false) => DATA_ACCENT,
        };
        self.render(value, has_terrain, accent)
    }

    fn render(&self, value: &Value, has_terrain: bool, accent: [f32; 3]) -> Option<Arc<Image>> {
        let spec = self.terrain.spec;
        let field = match value {
            Value::Mask(grid) => Some((grid, (0.0, 1.0))),
            Value::Scalar(field) => Some((&field.grid, field.grid.min_max())),
            _ => None,
        };
        let relief = match value {
            Value::Heightfield(grid) => Some(grid),
            Value::Points(_) => Some(&self.terrain),
            _ if has_terrain => Some(&self.terrain),
            _ => None,
        };
        let range = |height: f32| ((height + 200.0) / 2200.0).clamp(0.0, 1.0);
        let heights: Vec<_> = (0..spec.len())
            .map(|i| {
                let (x, y) = (spec.x_m(i as u32 % GRID), spec.y_m(i as u32 / GRID));
                relief.map_or(0.0, |grid| range(grid.sample_bilinear_m(x, y)))
            })
            .collect();
        let tile = |i, j, height| project(i as f32 / (GRID - 1) as f32, j as f32 / (GRID - 1) as f32, height);
        let mut raster = Raster::new();
        let last = GRID as usize - 1;
        let stride = GRID as usize;
        for i in 0..last {
            let near = [last * stride + i, last * stride + i + 1];
            let right = [i * stride + last, (i + 1) * stride + last];
            raster.wall(
                tile(i, last, heights[near[0]]),
                tile(i + 1, last, heights[near[1]]),
                tile(i, last, -0.16),
                tile(i + 1, last, -0.16),
                [68, 56, 49],
            );
            raster.wall(
                tile(last, i, heights[right[0]]),
                tile(last, i + 1, heights[right[1]]),
                tile(last, i, -0.16),
                tile(last, i + 1, -0.16),
                [112, 90, 71],
            );
        }
        for y in 0..last {
            for x in 0..last {
                let i = y * stride + x;
                let [a, b, c, d] = [
                    heights[i],
                    heights[i + 1],
                    heights[i + stride],
                    heights[i + stride + 1],
                ];
                let dx = ((b - a) + (d - c)) * last as f32 * 0.27;
                let dy = ((c - a) + (d - b)) * last as f32 * 0.27;
                let shade = 0.49
                    + 0.51 * ((0.76 + 0.38 * dx + 0.51 * dy) / (1.0 + dx * dx + dy * dy).sqrt()).max(0.0);
                let mut colour = [0.38 + a * 0.50, 0.44 + a * 0.44, 0.37 + a * 0.44];
                if let Value::ColorMap(map) = value {
                    let [r, g, b, _] = map.sample_bilinear_m(spec.x_m(x as u32), spec.y_m(y as u32));
                    colour = [r, g, b];
                } else if let Some((field, (lo, hi))) = field {
                    let v = field.sample_bilinear_m(spec.x_m(x as u32), spec.y_m(y as u32));
                    let t = ((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
                    colour = std::array::from_fn(|i| colour[i] * 0.52 * (1.0 - t) + accent[i] * t);
                }
                let colour = colour.map(|c| (c.clamp(0.0, 1.0) * shade * 255.0) as u8);
                raster.triangle(tile(x, y, a), tile(x + 1, y, b), tile(x, y + 1, c), colour);
                raster.triangle(
                    tile(x + 1, y, b),
                    tile(x + 1, y + 1, d),
                    tile(x, y + 1, c),
                    colour,
                );
            }
        }
        if let Value::Points(points) = value {
            for point in points.iter().step_by(points.len().div_ceil(650).max(1)) {
                let x = point.x_m / self.world.size_m[0] as f32;
                let y = point.y_m / self.world.size_m[1] as f32;
                let h = range(point.z_m);
                let top = project(x, y, h + 0.11);
                let base = project(x, y, h);
                let side = |dx| Vertex {
                    x: base.x + dx,
                    depth: base.depth + 0.001,
                    ..base
                };
                raster.triangle(top, side(-2.2), side(0.0), [128, 180, 95]);
                raster.triangle(top, side(0.0), side(2.2), [54, 105, 72]);
            }
        }
        raster.png()
    }
}

#[derive(Clone, Copy)]
struct Vertex {
    x: f32,
    y: f32,
    depth: f32,
}

fn project(x: f32, y: f32, height: f32) -> Vertex {
    Vertex {
        x: 72.0 + (x - y) * 67.0,
        y: 57.0 + (x + y - 1.0) * 28.0 - height * 27.0,
        depth: x + y + height * 0.55,
    }
}

struct Raster {
    rgba: Vec<u8>,
    depth: Vec<f32>,
}

impl Raster {
    fn new() -> Self {
        Self {
            rgba: vec![0; WIDTH * HEIGHT * 4],
            depth: vec![f32::NEG_INFINITY; WIDTH * HEIGHT],
        }
    }

    fn wall(&mut self, a: Vertex, b: Vertex, bottom_a: Vertex, bottom_b: Vertex, colour: [u8; 3]) {
        self.triangle(a, b, bottom_a, colour);
        self.triangle(b, bottom_b, bottom_a, colour);
    }

    fn triangle(&mut self, a: Vertex, b: Vertex, c: Vertex, rgb: [u8; 3]) {
        let edge = |p: Vertex, q: Vertex, x, y| (q.x - p.x) * (y - p.y) - (q.y - p.y) * (x - p.x);
        let area = edge(a, b, c.x, c.y);
        if area.abs() < 1e-6 {
            return;
        }
        let bounds = |a: f32, b: f32, c: f32, extent| {
            (a.min(b).min(c).floor() as usize).min(extent)..(a.max(b).max(c).ceil() as usize).min(extent)
        };
        for y in bounds(a.y, b.y, c.y, HEIGHT) {
            for x in bounds(a.x, b.x, c.x, WIDTH) {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let u = edge(b, c, px, py) / area;
                let v = edge(c, a, px, py) / area;
                let w = 1.0 - u - v;
                if u < -1e-5 || v < -1e-5 || w < -1e-5 {
                    continue;
                }
                let depth = u * a.depth + v * b.depth + w * c.depth;
                let i = y * WIDTH + x;
                if depth >= self.depth[i] {
                    self.depth[i] = depth;
                    self.rgba[i * 4..i * 4 + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
        }
    }

    fn png(self) -> Option<Arc<Image>> {
        let mut bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut bytes, WIDTH as u32, HEIGHT as u32);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.write_header().ok()?.write_image_data(&self.rgba).ok()?;
        }
        Some(Arc::new(Image::from_bytes(ImageFormat::Png, bytes)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn built_in_nodes_have_sample_thumbnails() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        pool.install(|| {
            let registry = terrain_nodes::registry();
            let samples = Samples::new();
            for schema in registry
                .schemas()
                .filter(|schema| !schema.type_id.starts_with("hm."))
            {
                let node = registry.get(&schema.type_id).unwrap();
                assert!(
                    samples.preview(node.as_ref()).is_some(),
                    "missing preview for {}",
                    schema.type_id
                );
            }
        });
    }

    #[test]
    fn catalog_examples_render_distinct_height_mask_colour_and_point_outputs() {
        let registry = terrain_nodes::registry();
        let samples = Samples::new();
        let mut images = Vec::new();

        for id in [
            "terrain.mountain",
            "adjust.terrace",
            "data.slope",
            "colour.texture",
            "vegetation.instances",
        ] {
            let image = samples
                .preview(registry.get(id).unwrap().as_ref())
                .unwrap_or_else(|| panic!("missing preview for {id}"));
            let mut reader = png::Decoder::new(Cursor::new(&image.bytes)).read_info().unwrap();
            let mut rgba = vec![0; reader.output_buffer_size().unwrap()];
            let frame = reader.next_frame(&mut rgba).unwrap();

            assert_eq!((frame.width as usize, frame.height as usize), (WIDTH, HEIGHT));
            assert!(rgba.chunks_exact(4).filter(|pixel| pixel[3] == 255).count() > 2000);
            assert!(!images.contains(&rgba), "duplicate preview for {id}");
            images.push(rgba);
        }
    }
}
