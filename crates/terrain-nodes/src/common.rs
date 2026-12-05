//! Helpers shared by node implementations.

use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, GridSpec, Outputs, ParamDef, Params, Value};

/// A single `out` Heightfield output.
pub fn heightfield_out(grid: Grid) -> Result<Outputs> {
    Ok(Outputs::from([(
        "out".to_string(),
        Value::Heightfield(Arc::new(grid)),
    )]))
}

/// A single `out` Mask output (values clamped to 0..1).
pub fn mask_out(mut grid: Grid) -> Result<Outputs> {
    for v in &mut grid.data {
        *v = v.clamp(0.0, 1.0);
    }
    Ok(Outputs::from([("out".to_string(), Value::Mask(Arc::new(grid)))]))
}

/// "Position X/Y" parameters: an offset from the world centre, in metres.
pub fn position_params() -> Vec<ParamDef> {
    vec![
        ParamDef::metres("pos_x_m", "Position X", 0.0, -1_000_000.0, 1_000_000.0).scrub_world_position(0)
            .describe("East/west offset from the centre of the world, in metres."),
        ParamDef::metres("pos_y_m", "Position Y", 0.0, -1_000_000.0, 1_000_000.0).scrub_world_position(1)
            .describe("North/south offset from the centre of the world, in metres."),
    ]
}

/// World position (metres) set by [`position_params`].
pub fn position(ctx: &EvalContext) -> (f64, f64) {
    let c = ctx.world.centre();
    (c[0] + ctx.f64("pos_x_m"), c[1] + ctx.f64("pos_y_m"))
}

/// A direction parameter in degrees. 0° points along +X (right in the 2D
/// view and exported images), 90° along +Y (down).
pub fn angle_param(key: &str, label: &str, default: f64, description: &str) -> ParamDef {
    ParamDef::float(key, label, default, 0.0, 360.0)
        .unit("°")
        .describe(description)
}

/// Unit vector for an angle in degrees (see [`angle_param`]).
pub fn direction(deg: f64) -> (f64, f64) {
    let r = deg.to_radians();
    (libm::cos(r), libm::sin(r))
}

/// Seed parameter.
pub fn seed_param() -> ParamDef {
    ParamDef::int("seed", "Seed", 0, 0, 999_999).describe("Change for a different variation.")
}

/// Heights in metres: "Height" (drivable) and "Base".
pub fn height_params(height: f64, base: f64) -> Vec<ParamDef> {
    vec![
        ParamDef::metres("height_m", "Height", height, 0.0, 20_000.0)
            .describe("Height of the feature above its base, in metres.")
            .drivable(),
        ParamDef::metres("base_m", "Base", base, -10_000.0, 10_000.0)
            .describe("Height of the surrounding ground, in metres."),
    ]
}

/// Linear interpolation.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// A "Strength" parameter (0..1, drivable): how much of the effect to apply.
pub fn strength_param() -> ParamDef {
    ParamDef::float("strength", "Strength", 1.0, 0.0, 1.0)
        .describe("How much of the effect to apply. 0 = input unchanged.")
        .drivable()
}

/// Kernel parameters `f[12..16]`: grid origin and cell size in metres, so a
/// kernel can compute world positions (`origin + cell × index`).
pub fn grid_positions(p: Params, spec: GridSpec) -> Params {
    let cell = spec.cell_size_m();
    p.f(12, spec.origin_m[0] as f32)
        .f(13, cell[0] as f32)
        .f(14, spec.origin_m[1] as f32)
        .f(15, cell[1] as f32)
}

/// Cache salt for a node that reads the file in parameter key: its path,
/// size and modification time, so the node re-reads it when it changes.
pub fn file_salt(
    params: &std::collections::BTreeMap<String, terrain_core::ParamValue>,
    key: &str,
    base_dir: Option<&std::path::Path>,
) -> String {
    let path = params.get(key).and_then(|v| v.as_str()).unwrap_or_default();
    let Some(p) = terrain_core::node::resolve_path(path, base_dir) else {
        return String::new();
    };
    match std::fs::metadata(&p) {
        Ok(m) => {
            let modified = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!("{}|{}|{modified}", p.display(), m.len())
        }
        Err(_) => format!("{}|missing", p.display()),
    }
}

/// Largest distance between neighbouring samples of `ctx.spec`, in metres.
pub fn cell_m(ctx: &EvalContext) -> f64 {
    let c = ctx.spec.cell_size_m();
    c[0].max(c[1])
}

/// How far `terrain_core::ops::gaussian_blur` with `sigma_m` reads: 3.5 σ
/// covers both the exact kernel and the box-blur approximation.
pub fn blur_reach(sigma_m: f64) -> f64 {
    3.5 * sigma_m.max(0.0)
}

/// Reach of a node whose outputs only use inputs at the same position.
pub fn point_wise() -> terrain_core::Reach {
    terrain_core::Reach::Local(0.0)
}

/// Progress and cancellation of a node, for `terrain_sim`.
pub struct Progress<'a, 'b>(pub &'a EvalContext<'b>);

impl terrain_sim::Monitor for Progress<'_, '_> {
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
    fn report(&self, fraction: f32) {
        self.0.report_progress(fraction);
    }
}

/// A simulation's result as a node's: its errors become this node's failures.
pub fn solved<T>(ctx: &EvalContext, result: terrain_sim::Result<T>) -> Result<T> {
    use terrain_core::error::CoreError;
    use terrain_sim::SimError;
    result.map_err(|e| match e {
        SimError::Cancelled => CoreError::Cancelled,
        SimError::Invalid(message) => CoreError::NodeFailed {
            node: ctx.node_id.into(),
            message,
        },
        SimError::InvalidParam { param, reason } => CoreError::InvalidParam { param, reason },
    })
}
