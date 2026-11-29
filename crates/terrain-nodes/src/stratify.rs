//! Rock layers cut into the terrain, as two nodes modelled on Gaea's:
//!
//! - **Fractal Terraces** (`adjust.fractal_terraces`): stepped layers in
//!   octaves, like noise. The main layers vary in thickness (Thickness
//!   uniformity), and each octave adds layers a third as thick, cut half as
//!   relative to their thickness, with their own thicknesses. Bold benches mix with medium steps
//!   and fine lines. Warp makes the layers wander, and Tilt dips the stack.
//! - **Stratify** (`adjust.stratify`): broken strata. The ground is divided
//!   into plates (warped cellular noise), each shifting its layers by its own
//!   amount, so ledges jump at ragged plate edges, wander and pinch out.
//!   Octaves is the detail of that breakup noise, as in Gaea's Stratify.
//!
//! Both share the layer engine ([`Strata`]). Each layer is cut into the
//! terrain (heights only go down), as a flat bench with a steeper riser
//! shaped by Shape. Ground flatter than Flat below is left uncut, because it
//! is the top of a bed. The Layers output gives each main layer a random
//! value, for colouring the bands (through SatMap or Colourise).
//!
//! Apart from that slope, every step is a function of position and input
//! height only.

use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::ops::{slope_degrees, smoothstep};
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

use crate::noise::basis::{Basis, cellular, fbm};

// ---- Layer engine -------------------------------------------------------------

/// Find the layer holding `phase` when layer boundaries are jittered: the
/// boundary below layer j sits at `j + variation * 0.45 * (2 hash - 1)`, so
/// layers range from 0.1 to 1.9 times the mean thickness (and stay in order).
/// Returns (layer index, position 0..1 within it, thickness in mean layers).
fn locate(phase: f64, variation: f64, seed: u64) -> (i64, f64, f64) {
    let boundary = |j: i64| j as f64 + variation * 0.45 * (2.0 * hash01(j, seed) as f64 - 1.0);
    let f = phase.floor() as i64;
    let mut j = f;
    if phase < boundary(f) {
        j = f - 1;
    } else if phase >= boundary(f + 1) {
        j = f + 1;
    }
    let (lo, hi) = (boundary(j), boundary(j + 1));
    let thickness = hi - lo;
    (j, ((phase - lo) / thickness).clamp(0.0, 1.0), thickness)
}

/// A random value 0..1 for an integer (a layer index) and seed.
fn hash01(i: i64, seed: u64) -> f32 {
    let mut z = (i as u64) ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

/// How a set of rock layers is laid out and cut.
struct Strata {
    /// Mean thickness of the main layers, in metres.
    spacing: f64,
    /// Sets of layers: 1 is the main layers; each more is a third as thick,
    /// cut 0.7 times as deep relative to its thickness.
    levels: u32,
    /// Layer thickness variation, 0 (all equal) .. 1 (0.1 to 1.9 times).
    variation: f64,
    /// Bench exponent: 1 (no change) .. 12 (flat benches).
    k: f64,
    /// Broken plates: their size in metres and how far (in layers) they shift.
    plates: Option<(f64, f64)>,
    /// Wander of the layers: amount (in layers) and size (metres).
    wander: (f64, f64),
    /// Octaves of the plate and wander noise.
    noise_octaves: u32,
    /// Tangent of the dip, and the unit vector it dips towards (x east, y north).
    dip: f64,
    dip_dir: (f64, f64),
    seed: u64,
}

impl Strata {
    fn derive(&self, n: u64) -> u64 {
        terrain_core::seed::derive(self.seed, n)
    }

    /// Layer phase of set `o` at (x, y) for height h: layer boundaries sit at
    /// whole numbers before thickness jitter.
    fn phase(&self, o: u32, h: f64, x: f64, y: f64) -> f64 {
        let n = self.noise_octaves;
        // The bed height: raised where the beds dip towards, so the layers
        // slope down that way.
        let mut bed = h + self.dip * (x * self.dip_dir.0 + y * self.dip_dir.1);
        // Wander: one smooth field (in main layers) moves every set of layers
        // together, so fine layers stay parallel to the main ones.
        let (amount, size) = self.wander;
        if amount > 0.0 {
            // Smooth (two octaves) and at most half a layer, so contours
            // bend without closing into pits.
            bed += 0.5 * amount * self.spacing * fbm(Basis::Simplex, x / size, y / size, self.derive(30), 2, 2.0, 0.5);
        }
        let mut phase = bed / (self.spacing / 3f64.powi(o as i32));
        if let Some((plate, shift)) = self.plates {
            // Plates from warped cells, so their edges are ragged rather than
            // straight seams.
            let p = plate / 2f64.powi(o as i32);
            let o = o as u64;
            let wx = x + 0.35 * p * fbm(Basis::Simplex, x / p, y / p, self.derive(20 + o), n, 2.0, 0.5);
            let wy = y + 0.35 * p * fbm(Basis::Simplex, x / p, y / p, self.derive(25 + o), n, 2.0, 0.5);
            phase += shift * cellular(wx / p, wy / p, self.derive(10 + o), 1.0).cell_value;
        }
        phase
    }

    /// How far the layers cut into the terrain at (x, y), in metres (<= 0).
    fn cut(&self, h: f64, x: f64, y: f64) -> f64 {
        (0..self.levels)
            .map(|o| {
                let (_, u, thickness) = locate(self.phase(o, h, x, y), self.variation, self.derive(40 + o as u64));
                // (u^k - u) <= 0: the ledge cut into the slope, as deep as its
                // layer is thick. Finer sets are cut in proportion to their
                // own thickness, falling off gently (0.7 per level), so fine
                // lines stay crisp as in Gaea's FractalTerraces.
                (u.powf(self.k) - u) * thickness * self.spacing / 3f64.powi(o as i32) * 0.7f64.powi(o as i32)
            })
            .sum()
    }

    /// A random value 0..1 for the main layer at (x, y).
    fn layer(&self, h: f64, x: f64, y: f64) -> f32 {
        let (layer, _, _) = locate(self.phase(0, h, x, y), self.variation, self.derive(40));
        hash01(layer, self.derive(50))
    }

    /// Cut the layers into `in`, except on ground flatter than `flats_deg`.
    fn evaluate(&self, ctx: &EvalContext, flats_deg: f32) -> Result<Outputs> {
        let input = ctx.input_grid("in")?;
        let intensity = ctx.field("intensity");
        let slope = slope_degrees(input);
        let out = Grid::from_fn_indexed(ctx.spec, |i, x, y| {
            let h = input.data[i] as f64;
            let exposed = smoothstep(flats_deg, flats_deg + 10.0, slope.data[i]) as f64;
            (h + self.cut(h, x, y) * exposed * intensity.at(i) as f64) as f32
        });
        let layers = Grid::from_fn_indexed(ctx.spec, |i, x, y| self.layer(input.data[i] as f64, x, y));
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(Arc::new(out))),
            ("layers".to_string(), Value::Mask(Arc::new(layers))),
        ]))
    }
}

/// Tangent of the dip and the unit vector it dips towards, from degrees
/// (direction clockwise from north).
fn dip(tilt_deg: f64, direction_deg: f64) -> (f64, (f64, f64)) {
    let dir = direction_deg.to_radians();
    (tilt_deg.to_radians().tan(), (dir.sin(), dir.cos()))
}

// ---- Shared parameters ------------------------------------------------------------

fn schema(type_id: &str, label: &str, description: &str, params: Vec<ParamDef>) -> NodeSchema {
    NodeSchema {
        type_id: type_id.into(),
        type_version: 1,
        label: label.into(),
        category: "Adjust".into(),
        description: description.into(),
        inputs: vec![PortDef::new("in", "In", PortType::Heightfield)],
        outputs: vec![
            PortDef::new("height", "Height", PortType::Heightfield),
            PortDef::new("layers", "Layers", PortType::Mask),
        ],
        params,
        gpu: false,
    }
}

fn spacing(default: f64) -> ParamDef {
    ParamDef::metres("spacing_m", "Spacing", default, 0.5, 5_000.0)
        .describe("Average thickness of the main rock layers, in metres.")
}

fn intensity() -> ParamDef {
    ParamDef::float("intensity", "Intensity", 0.8, 0.0, 1.0)
        .describe("How deeply the ledges are cut into the terrain.")
        .drivable()
}

fn shape() -> ParamDef {
    ParamDef::float("shape", "Shape", 0.75, 0.0, 1.0)
        .describe("0 = gentle undulation, 1 = flat benches with near-vertical risers.")
}

fn flats() -> ParamDef {
    ParamDef::float("flats_deg", "Flat below", 6.0, 0.0, 45.0).describe(
        "Ground flatter than this many degrees is left uncut (it is the top of a bed, where \
         strata don't show); the cut fades in over the next 10 degrees.",
    )
}

fn tilt(default: f64) -> [ParamDef; 2] {
    [
        ParamDef::float("tilt_deg", "Tilt amount", default, 0.0, 45.0).describe("Dip of the layers, in degrees."),
        ParamDef::int("direction_deg", "Direction", 0, 0, 359)
            .describe("Direction the layers dip towards, in degrees clockwise from north."),
    ]
}

// ---- Fractal Terraces ---------------------------------------------------------------

pub struct FractalTerraces {
    schema: NodeSchema,
}

impl Default for FractalTerraces {
    fn default() -> Self {
        let mut params = vec![
            spacing(150.0),
            ParamDef::int("octaves", "Octaves", 5, 1, 6).describe(
                "Sets of terraces, like octaves of noise: 1 is the main terraces only; each octave \
                 adds terraces a third as thick, with crisp but slightly shallower ledges.",
            ),
            intensity(),
            shape(),
            ParamDef::float("uniformity", "Thickness uniformity", 0.3, 0.0, 1.0).describe(
                "How alike the terraces are in thickness: 1 makes every one Spacing thick; 0 mixes \
                 thick beds with bold ledges and thin ones from a tenth to nearly twice Spacing.",
            ),
            ParamDef::float("warp", "Warp amount", 0.3, 0.0, 1.0)
                .describe("How much the terraces wander up and down instead of following height exactly."),
            ParamDef::metres("warp_m", "Warp size", 600.0, 5.0, 100_000.0)
                .describe("Size of the wandering, in metres."),
            flats(),
            ParamDef::bool("apply_tilt", "Apply tilt", false).describe("Tilt the terraces in one direction."),
        ];
        params.extend(tilt(10.0));
        params.push(crate::common::seed_param());
        Self {
            schema: schema(
                "adjust.fractal_terraces",
                "Fractal Terraces",
                "Cuts terraces into the terrain in octaves, like noise: bold benches of varied \
                 thickness with finer steps and lines between them. For broken ledges that jump \
                 between plates, use Stratify. Layers gives each terrace its own value, for \
                 colouring the bands.",
                params,
            ),
        }
    }
}

impl NodeKind for FractalTerraces {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        // Slope reads the neighbouring samples.
        terrain_core::Reach::Local(crate::common::cell_m(ctx) * 2.0)
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let tilt = if ctx.bool("apply_tilt") { ctx.f64("tilt_deg") } else { 0.0 };
        let (dip, dip_dir) = dip(tilt, ctx.i64("direction_deg") as f64);
        Strata {
            spacing: ctx.f64("spacing_m"),
            levels: ctx.i64("octaves").clamp(1, 6) as u32,
            variation: 1.0 - ctx.f64("uniformity"),
            k: 1.0 + ctx.f64("shape") * 11.0,
            plates: None,
            wander: (ctx.f64("warp"), ctx.f64("warp_m")),
            noise_octaves: 3,
            dip,
            dip_dir,
            seed: ctx.seed,
        }
        .evaluate(ctx, ctx.f32("flats_deg"))
    }
}

// ---- Stratify -------------------------------------------------------------------------

pub struct Stratify {
    schema: NodeSchema,
}

impl Default for Stratify {
    fn default() -> Self {
        let mut params = vec![
            spacing(30.0),
            ParamDef::int("octaves", "Octaves", 4, 1, 8).describe(
                "Octaves of the noise that breaks the layers: more give smaller, more ragged \
                 fragments.",
            ),
            intensity(),
            shape(),
            ParamDef::metres("plate_m", "Plate size", 400.0, 5.0, 100_000.0)
                .describe("Size of the broken plates the layers are offset in, in metres."),
            flats(),
        ];
        params.extend(tilt(0.0));
        params.push(crate::common::seed_param());
        Self {
            schema: schema(
                "adjust.stratify",
                "Stratify",
                "Cuts broken rock layers into the terrain: each plate of rock has its own layers, \
                 so ledges jump at plate edges, wander and pinch out, like strata in fault \
                 blocks. For even, stepped layers, use Fractal Terraces. Layers gives each layer \
                 its own value, for colouring the bands.",
                params,
            ),
        }
    }
}

impl NodeKind for Stratify {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn reach(&self, ctx: &EvalContext) -> terrain_core::Reach {
        // Slope reads the neighbouring samples.
        terrain_core::Reach::Local(crate::common::cell_m(ctx) * 2.0)
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let (dip, dip_dir) = dip(ctx.f64("tilt_deg"), ctx.i64("direction_deg") as f64);
        let plate = ctx.f64("plate_m");
        Strata {
            spacing: ctx.f64("spacing_m"),
            // Main layers with one finer set, both broken.
            levels: 2,
            variation: 0.6,
            k: 1.0 + ctx.f64("shape") * 11.0,
            plates: Some((plate, 0.6)),
            wander: (0.5, plate),
            noise_octaves: ctx.i64("octaves").clamp(1, 8) as u32,
            dip,
            dip_dir,
            seed: ctx.seed,
        }
        .evaluate(ctx, ctx.f32("flats_deg"))
    }
}

#[cfg(test)]
mod tests {
    use super::{hash01, locate};

    #[test]
    fn layer_hash_is_in_range_and_varies() {
        let v: Vec<f32> = (-50..50).map(|i| hash01(i, 7)).collect();
        assert!(v.iter().all(|x| (0.0..1.0).contains(x)));
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        assert!((0.35..0.65).contains(&mean), "{mean}");
    }

    #[test]
    fn jittered_layers_cover_the_line_in_order() {
        // Walk up through the layers: indices never go back, positions stay
        // in 0..1, and thicknesses span 0.1..1.9.
        let (mut last, mut thin, mut thick) = (i64::MIN, f64::MAX, 0.0f64);
        for n in 0..20_000 {
            let (j, u, t) = locate(-50.0 + n as f64 * 0.005, 1.0, 3);
            assert!(j >= last && (0.0..=1.0).contains(&u), "{j} {u}");
            last = j;
            (thin, thick) = (thin.min(t), thick.max(t));
        }
        assert!(thin >= 0.1 - 1e-9 && thick <= 1.9 + 1e-9, "{thin} {thick}");
        assert!(thin < 0.5 && thick > 1.5, "too little variation: {thin} {thick}");
        // No variation: plain unit layers.
        assert_eq!(locate(2.25, 0.0, 3), (2, 0.25, 1.0));
    }
}
