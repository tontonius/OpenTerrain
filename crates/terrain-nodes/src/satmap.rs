//! SatMaps: ground colours sampled from satellite imagery, looked up by a
//! mask.
//!
//! The library (`assets/satmaps/library.json`) is built offline by
//! `tools/satmap/build_satmaps.py` from Copernicus Sentinel-2 surface
//! reflectance and the Copernicus DEM. Each map holds three summaries of a
//! site's ground colour:
//! - a ramp by elevation (low ground to high ground);
//! - a ramp by brightness (darkest to lightest ground), for Texture masks;
//! - a table by elevation and slope, for colour that also follows steepness.
//!
//! The two ramps also come "sampled": 256 real pixels in the same order,
//! unaveraged, so a smooth mask still lands on the varied colours of real
//! ground. Roughness scatters the lookup further.

use std::sync::{Arc, OnceLock};

use terrain_core::error::{CoreError, Result};
use terrain_core::ops::slope_degrees;
use crate::noise::basis::{Basis, fbm};
use terrain_core::{ColorGrid, EvalContext, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

const LIBRARY_JSON: &str = include_str!("../../../assets/satmaps/library.json");

pub const PALETTE_START: &str = "palette_start";
pub const PALETTE_END: &str = "palette_end";

/// One SatMap: a site's ground colours (sRGB 0..1).
#[derive(Clone, Debug)]
pub struct SatMap {
    pub key: String,
    pub name: String,
    pub category: String,
    /// Elevation range the ramp spans at the site, in metres.
    pub elevation_m: [f64; 2],
    /// Colour by elevation, low to high, at evenly spaced positions.
    pub ramp: Vec<[f32; 3]>,
    /// Colour by brightness, dark to light, at evenly spaced positions.
    pub brightness: Vec<[f32; 3]>,
    /// Real pixels by elevation (unaveraged), low to high.
    pub ramp_sampled: Vec<[f32; 3]>,
    /// Real pixels by brightness (unaveraged), dark to light.
    pub brightness_sampled: Vec<[f32; 3]>,
    /// Colour by elevation (rows, low to high) and slope (columns).
    pub table: Vec<Vec<[f32; 3]>>,
    /// Slope at the right edge of the table, in degrees.
    pub slope_max_deg: f64,
    /// Where the imagery comes from (the scene ids are in the library file).
    pub source: String,
}

/// The built-in SatMap library and its attribution.
pub struct Library {
    pub maps: Vec<SatMap>,
    pub attribution: String,
}

impl Library {
    pub fn get(&self, key: &str) -> Option<&SatMap> {
        self.maps.iter().find(|m| m.key == key)
    }
}

fn hex(v: &serde_json::Value) -> [f32; 3] {
    let s = v.as_str().unwrap_or("#808080").trim_start_matches('#');
    let c = |i: usize| u8::from_str_radix(s.get(i..i + 2).unwrap_or("80"), 16).unwrap_or(128) as f32 / 255.0;
    [c(0), c(2), c(4)]
}

fn hex_list(v: &serde_json::Value) -> Vec<[f32; 3]> {
    v.as_array().map(|a| a.iter().map(hex).collect()).unwrap_or_default()
}

/// The built-in library, parsed once.
pub fn library() -> &'static Library {
    static LIB: OnceLock<Library> = OnceLock::new();
    LIB.get_or_init(|| {
        let json: serde_json::Value = serde_json::from_str(LIBRARY_JSON).expect("satmaps/library.json is valid JSON");
        let maps = json["maps"]
            .as_array()
            .map(|maps| {
                maps.iter()
                    .filter_map(|m| {
                        let s = |k: &str| m[k].as_str().unwrap_or_default().to_string();
                        let ramp = hex_list(&m["ramp"]);
                        let brightness = hex_list(&m["brightness"]);
                        // Older libraries have no sampled strips: fall back to the smooth ones.
                        let or = |k: &str, smooth: &Vec<[f32; 3]>| {
                            let v = hex_list(&m[k]);
                            if v.is_empty() { smooth.clone() } else { v }
                        };
                        let ramp_sampled = or("ramp_sampled", &ramp);
                        let brightness_sampled = or("brightness_sampled", &brightness);
                        let table: Vec<Vec<[f32; 3]>> = m["table"]["colours"]
                            .as_array()
                            .map(|rows| rows.iter().map(hex_list).collect())
                            .unwrap_or_default();
                        let elev = |i: usize| m["elevation_m"][i].as_f64().unwrap_or(0.0);
                        let usable = !ramp.is_empty()
                            && !brightness.is_empty()
                            && !table.is_empty()
                            && table.iter().all(|r| !r.is_empty() && r.len() == table[0].len());
                        usable.then(|| SatMap {
                            key: s("key"),
                            name: s("name"),
                            category: s("category"),
                            elevation_m: [elev(0), elev(1)],
                            ramp,
                            brightness,
                            ramp_sampled,
                            brightness_sampled,
                            table,
                            slope_max_deg: m["table"]["slope_max_deg"].as_f64().unwrap_or(64.0),
                            source: format!("Sentinel-2, {}", s("date")),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Library { maps, attribution: json["attribution"].as_str().unwrap_or_default().to_string() }
    })
}

// ---- Colour adjustments ---------------------------------------------------------

fn rgb_to_hsl([r, g, b]: [f32; 3]) -> [f32; 3] {
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    let l = (max + min) * 0.5;
    let d = max - min;
    if d < 1e-6 {
        return [0.0, 0.0, l];
    }
    let s = d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6);
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    [h * 60.0, s.min(1.0), l]
}

fn hsl_to_rgb([h, s, l]: [f32; 3]) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h.rem_euclid(360.0) / 60.0;
    let x = c * (1.0 - (hp.rem_euclid(2.0) - 1.0).abs());
    let (r, g, b) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c * 0.5;
    [(r + m).clamp(0.0, 1.0), (g + m).clamp(0.0, 1.0), (b + m).clamp(0.0, 1.0)]
}

/// Hue shift (degrees), saturation and lightness (-1..1) applied to one colour.
#[derive(Clone, Copy)]
struct Adjust {
    hue: f32,
    saturation: f32,
    lightness: f32,
}

impl Adjust {
    fn apply(self, c: [f32; 3]) -> [f32; 3] {
        if self.hue == 0.0 && self.saturation == 0.0 && self.lightness == 0.0 {
            return c;
        }
        let [h, s, l] = rgb_to_hsl(c);
        let s = (s * (1.0 + self.saturation)).clamp(0.0, 1.0);
        let l = if self.lightness >= 0.0 { l + (1.0 - l) * self.lightness } else { l * (1.0 + self.lightness) };
        hsl_to_rgb([h + self.hue, s, l.clamp(0.0, 1.0)])
    }
}

/// Linear interpolation through evenly spaced colours at `t` in 0..1
/// (each colour at the centre of its step, held beyond the ends).
fn sample(colours: &[[f32; 3]], t: f32) -> [f32; 3] {
    let n = colours.len();
    let x = (t.clamp(0.0, 1.0) * n as f32 - 0.5).clamp(0.0, (n - 1) as f32);
    let i = (x.floor() as usize).min(n - 1);
    let j = (i + 1).min(n - 1);
    let u = x - i as f32;
    std::array::from_fn(|c| colours[i][c] + (colours[j][c] - colours[i][c]) * u)
}

// ---- Node ---------------------------------------------------------------------------

pub struct SatMapNode {
    schema: NodeSchema,
}

impl Default for SatMapNode {
    fn default() -> Self {
        let lib = library();
        let labels: Vec<(String, String)> =
            lib.maps.iter().map(|m| (m.key.clone(), format!("{}: {}", m.category, m.name))).collect();
        let options: Vec<(&str, &str)> = labels.iter().map(|(k, l)| (k.as_str(), l.as_str())).collect();
        let default = lib.get("canyonlands").or(lib.maps.first()).map_or("", |m| m.key.as_str());
        Self {
            schema: NodeSchema {
                type_id: "colour.satmap".into(),
                type_version: 1,
                label: "SatMap".into(),
                category: "Colour".into(),
                description: "Colours a mask with real ground colours sampled from satellite imagery \
                              (Copernicus Sentinel-2) of a place on Earth. By elevation: black takes \
                              the colour of the site's lowest ground, white its highest. By \
                              brightness: black its darkest ground, white its lightest (best with a \
                              Texture mask). By elevation and slope: also follows the steepness of \
                              the connected Terrain."
                    .into(),
                inputs: vec![
                    PortDef::new("in", "Mask", PortType::Mask),
                    PortDef::new("terrain", "Terrain", PortType::Heightfield).optional(),
                ],
                outputs: vec![PortDef::new("out", "Colour", PortType::ColorMap)],
                params: vec![
                    ParamDef::choice("map", "SatMap", default, &options)
                        .describe("The place whose ground colours are used."),
                    ParamDef::choice(
                        "mode",
                        "Colours by",
                        "elevation",
                        &[
                            ("elevation", "Elevation"),
                            ("brightness", "Brightness"),
                            ("slope", "Elevation and slope"),
                        ],
                    )
                    .describe(
                        "Which of the site's colour summaries to use. Elevation and slope needs the \
                         Terrain input; without it, it is the same as Elevation.",
                    ),
                    ParamDef::choice(
                        "style",
                        "Style",
                        "sampled",
                        &[("sampled", "Sampled"), ("smooth", "Smooth")],
                    )
                    .describe(
                        "Sampled: real pixels from the imagery, unaveraged, for the speckled variety \
                         of real ground. Smooth: the average colour at each step, for clean \
                         gradients. Elevation and slope is always smooth.",
                    ),
                    ParamDef::float(PALETTE_START, "Palette start", 0.0, 0.0, 1.0)
                        .describe("Start of the selected interval in the source palette."),
                    ParamDef::float(PALETTE_END, "Palette end", 1.0, 0.0, 1.0)
                        .describe("End of the selected interval in the source palette."),
                    ParamDef::float("roughness", "Roughness", 0.0, 0.0, 1.0)
                        .describe("Scatters where each point reads the ramp, for more chaotic colour.")
                        .drivable(),
                    ParamDef::metres("roughness_m", "Roughness size", 30.0, 1.0, 10_000.0)
                        .describe("Size of the scattering, in metres."),
                    ParamDef::float("bias", "Bias", 0.0, -1.0, 1.0)
                        .describe("Shifts the mask towards the dark end (negative) or the light end (positive)."),
                    ParamDef::float("low", "Clip low", 0.0, 0.0, 1.0)
                        .describe("Mask value at the ramp's start; lower values take the first colour."),
                    ParamDef::float("high", "Clip high", 1.0, 0.0, 1.0)
                        .describe("Mask value at the ramp's end; higher values take the last colour."),
                    ParamDef::bool("reverse", "Reverse", false).describe("Run the ramp the other way."),
                    ParamDef::float("contrast", "Contrast", 0.0, -1.0, 2.0).describe(
                        "Spreads the colours away from (positive) or towards (negative) their average. \
                         Real ground colour varies little; raise this for a more graphic look.",
                    ),
                    ParamDef::float("hue", "Hue", 0.0, -180.0, 180.0).describe("Rotates every colour's hue, in degrees."),
                    ParamDef::float("saturation", "Saturation", 0.0, -1.0, 1.0)
                        .describe("Less (negative) or more (positive) colourful."),
                    ParamDef::float("lightness", "Lightness", 0.0, -1.0, 1.0)
                        .describe("Darker (negative) or lighter (positive)."),
                    crate::common::seed_param(),
                ],
                gpu: false,
            },
        }
    }
}

impl NodeKind for SatMapNode {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        if ctx.choice("mode") == "slope" && ctx.input("terrain").is_some() {
            // Slope reads the neighbouring samples.
            terrain_core::Reach::Local(crate::common::cell_m(ctx) * 2.0)
        } else {
            crate::common::point_wise()
        }
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let input = ctx.input_grid("in")?;
        let key = ctx.choice("map");
        let map = library()
            .get(&key)
            .ok_or_else(|| CoreError::InvalidParam { param: "map".into(), reason: format!("unknown SatMap '{key}'") })?;
        let adjust = Adjust { hue: ctx.f32("hue"), saturation: ctx.f32("saturation"), lightness: ctx.f32("lightness") };
        let (lo, hi) = (ctx.f32("low"), ctx.f32("high"));
        let span = hi - lo;
        let start = ctx.f32(PALETTE_START);
        let end = ctx.f32(PALETTE_END);
        let palette_lo = start.min(end);
        let palette_span = start.max(end) - palette_lo;
        let gamma = 4f32.powf(-ctx.f32("bias"));
        let reverse = ctx.bool("reverse");
        let roughness = ctx.field("roughness");
        let rough_m = ctx.f64("roughness_m");
        let rough_seed = terrain_core::seed::derive(ctx.seed, 1);
        // Mask value at sample i (world position x, y) to a ramp position.
        let position = |i: usize, x: f64, y: f64| {
            let v = input.data[i];
            let t = if span.abs() > 1e-6 { (v - lo) / span } else { v };
            let mut t = t.clamp(0.0, 1.0).powf(gamma);
            let r = roughness.at(i);
            if r > 0.0 {
                let n = fbm(Basis::Simplex, x / rough_m, y / rough_m, rough_seed, 2, 2.0, 0.5) as f32;
                t = (t + 0.25 * r * n).clamp(0.0, 1.0);
            }
            let t = if reverse { 1.0 - t } else { t };
            palette_lo + palette_span * t
        };
        let contrast = 1.0 + ctx.f32("contrast");
        // Contrast around the average of the whole summary, then HSL.
        let adjust_all = |cs: &[[f32; 3]]| {
            let n = cs.len().max(1) as f32;
            let mean: [f32; 3] = std::array::from_fn(|k| cs.iter().map(|c| c[k]).sum::<f32>() / n);
            cs.iter()
                .map(|&c| adjust.apply(std::array::from_fn(|k| (mean[k] + (c[k] - mean[k]) * contrast).clamp(0.0, 1.0))))
                .collect::<Vec<_>>()
        };

        let mode = ctx.choice("mode");
        let slope = match (mode.as_str(), ctx.input("terrain")) {
            ("slope", Some(v)) => Some(slope_degrees(v.grid())),
            _ => None,
        };
        let color = match slope {
            Some(slope) => {
                // Adjust the whole table at once, so contrast is around its overall average.
                let cols = map.table[0].len();
                let flat: Vec<[f32; 3]> = map.table.iter().flatten().copied().collect();
                let table: Vec<Vec<[f32; 3]>> = adjust_all(&flat).chunks(cols).map(<[_]>::to_vec).collect();
                // Per slope column, a ramp by elevation; then across columns.
                let columns: Vec<Vec<[f32; 3]>> =
                    (0..table[0].len()).map(|c| table.iter().map(|row| row[c]).collect()).collect();
                let smax = map.slope_max_deg as f32;
                ColorGrid::from_fn_indexed(ctx.spec, |i, x, y| {
                    let t = position(i, x, y);
                    let across: Vec<[f32; 3]> = columns.iter().map(|col| sample(col, t)).collect();
                    let [r, g, b] = sample(&across, slope.data[i] / smax);
                    [r, g, b, 1.0]
                })
            }
            None => {
                let sampled = ctx.choice("style") != "smooth";
                let strip = match (mode.as_str(), sampled) {
                    ("brightness", true) => &map.brightness_sampled,
                    ("brightness", false) => &map.brightness,
                    (_, true) => &map.ramp_sampled,
                    (_, false) => &map.ramp,
                };
                let colours = adjust_all(strip);
                ColorGrid::from_fn_indexed(ctx.spec, |i, x, y| {
                    let [r, g, b] = sample(&colours, position(i, x, y));
                    [r, g, b, 1.0]
                })
            }
        };
        Ok(Outputs::from([("out".to_string(), Value::ColorMap(Arc::new(color)))]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_parses_and_is_complete() {
        let lib = library();
        assert!(!lib.maps.is_empty(), "no SatMaps in assets/satmaps/library.json");
        assert!(!lib.attribution.is_empty());
        for m in &lib.maps {
            assert_eq!(m.ramp.len(), 32, "{}", m.key);
            assert_eq!(m.brightness.len(), 32, "{}", m.key);
            assert_eq!(m.ramp_sampled.len(), 256, "{}", m.key);
            assert_eq!(m.brightness_sampled.len(), 256, "{}", m.key);
            assert!(m.table.len() >= 2 && m.table[0].len() >= 2, "{}", m.key);
        }
    }

    #[test]
    fn hsl_round_trips() {
        for c in [[0.8, 0.4, 0.2], [0.1, 0.5, 0.3], [0.3, 0.3, 0.9], [0.5, 0.5, 0.5]] {
            let back = hsl_to_rgb(rgb_to_hsl(c));
            for k in 0..3 {
                assert!((back[k] - c[k]).abs() < 1e-4, "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn sample_holds_ends_and_interpolates() {
        let cs = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        assert_eq!(sample(&cs, 0.0), [0.0; 3]);
        assert_eq!(sample(&cs, 1.0), [1.0; 3]);
        assert!((sample(&cs, 0.5)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn palette_range_remaps_the_lookup_for_each_mode() {
        use terrain_core::{Grid, GridSpec, ParamValue, World};

        let world = World::default();
        let spec = GridSpec::full_world(&world, 3).unwrap();
        let node = SatMapNode::default();
        for mode in ["elevation", "brightness", "slope"] {
            let evaluate = |mask: [f32; 3], range: Option<[f64; 2]>, reverse| {
                let mut params = std::collections::BTreeMap::from([
                    ("mode".into(), ParamValue::Text(mode.into())),
                    ("reverse".into(), ParamValue::Bool(reverse)),
                ]);
                if let Some([start, end]) = range {
                    params.insert(PALETTE_START.into(), ParamValue::Float(start));
                    params.insert(PALETTE_END.into(), ParamValue::Float(end));
                }
                let inputs = [
                    ("in".into(), Value::Mask(Arc::new(Grid::from_fn_indexed(spec, |i, _, _| mask[i % 3])))),
                    ("terrain".into(), Value::Heightfield(Arc::new(Grid::filled(spec, 0.0)))),
                ].into();
                let ctx = EvalContext::new(&world, spec, 0, "satmap", node.schema(), &params, inputs);
                node.evaluate(&ctx).unwrap()["out"].color().unwrap().data.clone()
            };
            let mask = [0.0, 0.5, 1.0];
            assert_ne!(evaluate(mask, None, false), evaluate(mask, Some([0.25, 0.75]), false), "{mode}");
            assert_eq!(evaluate(mask, Some([0.25, 0.75]), false), evaluate([0.25, 0.5, 0.75], None, false), "{mode}");
            assert_eq!(evaluate(mask, Some([0.75, 0.25]), true), evaluate([0.75, 0.5, 0.25], None, false), "{mode}");
            assert_eq!(evaluate(mask, Some([0.25, 0.25]), false), evaluate([0.25; 3], None, false), "{mode}");
        }
    }
}
