//! **Insert** (`combine.insert`): set sparse shapes, such as rocks, onto a
//! terrain without bending them to it.
//!
//! After Gaea's Insert (now a mode of its Transpose node), which "lets you
//! insert a sparse heightfield into another heightfield while preserving the
//! target heightfield's relative heights", with rocks made on flat ground as
//! the example, and which unlike Add or Max "does not add artifacts or shapes
//! from the underlying heightfield". Gaea documents no method; this one is
//! ours:
//!
//! 1. The Shape input's flat ground (its lowest height) counts as nothing,
//!    and the optional Mask scales what stands above it;
//!    each connected patch standing above it by more than Threshold is one
//!    shape. With the optional Ids input (Rock Noise's Rocks), touching
//!    shapes with different ids stay separate.
//! 2. Each shape gets one base level: the average ground under it, lowered
//!    towards the lowest ground under it by Sink. The shape stands on that
//!    level unchanged, so a flat-topped rock stays flat on a slope: its
//!    uphill side is buried and its downhill side stands proud, as a block
//!    on a hillside would.
//! 3. Flatten levels the ground under each shape and around it (over Falloff
//!    times the shape's radius) towards its base level, bedding it in.
//! 4. Wherever the shape is higher than the ground it replaces the ground;
//!    elsewhere the ground is unchanged.
//!
//! Distances are in metres and shapes are found per cell, so results match
//! across resolutions as long as the shapes are several cells wide.

use std::collections::VecDeque;
use std::sync::Arc;

use terrain_core::error::Result;
use terrain_core::{EvalContext, Grid, NodeKind, NodeSchema, Outputs, ParamDef, PortDef, PortType, Value};

pub struct Insert {
    schema: NodeSchema,
}

impl Default for Insert {
    fn default() -> Self {
        Self {
            schema: NodeSchema {
                type_id: "combine.insert".into(),
                type_version: 1,
                label: "Insert".into(),
                category: "Combine".into(),
                description: "Sets sparse shapes, such as rocks from Rock Noise, onto a terrain without bending them to \
                              it: each shape stands on one level, the ground under it, so flat tops stay flat and \
                              rocks sit in a slope instead of draping over it. Unlike Add or Max, the shapes keep \
                              their own form. Ids (Rock Noise's Rocks) keeps touching rocks apart; Mask scales the shapes, so \
                              they shrink and vanish where it is dark. Rock gives the visible shapes as a mask, for \
                              colouring."
                    .into(),
                inputs: vec![
                    PortDef::new("in", "Terrain", PortType::Heightfield),
                    PortDef::new("shape", "Shape", PortType::Heightfield),
                    PortDef::new("ids", "Ids", PortType::Mask).optional(),
                    PortDef::new("mask", "Mask", PortType::Mask).optional(),
                ],
                outputs: vec![
                    PortDef::new("height", "Height", PortType::Heightfield),
                    PortDef::new("rock", "Rock", PortType::Mask),
                ],
                params: vec![
                    ParamDef::float("amount", "Amount", 1.0, 0.0, 4.0)
                        .describe("Scales the shapes' height: 1 keeps them as they are."),
                    ParamDef::float("sink", "Sink", 0.25, 0.0, 1.0).describe(
                        "How deep each shape sits: 0 stands it on the average ground under it, 1 sinks it to the \
                         lowest ground under it.",
                    ),
                    ParamDef::float("flatten", "Flatten", 0.5, 0.0, 1.0).describe(
                        "Levels the ground under and around each shape towards the shape's base: 0 leaves the \
                         ground alone, 1 cuts a flat seat.",
                    ),
                    ParamDef::float("falloff", "Falloff", 0.5, 0.0, 3.0).describe(
                        "How far around each shape Flatten reaches, as a multiple of the shape's radius.",
                    ),
                    ParamDef::metres("threshold_m", "Threshold", 0.05, 0.0, 1000.0).describe(
                        "Height above the Shape input's flat ground that counts as part of a shape, in metres.",
                    ),
                ],
                gpu: false,
            },
        }
    }
}

/// What Insert computes, before it is wrapped into grids.
pub struct Inserted {
    pub height: Vec<f32>,
    pub rock: Vec<f32>,
}

pub struct Settings {
    pub amount: f32,
    pub sink: f32,
    pub flatten: f32,
    pub falloff: f32,
    pub threshold_m: f32,
}

/// Insert `shape` into `ground` (both `w` × `h`, cells `cell_m` metres apart).
#[allow(clippy::too_many_arguments)]
pub fn insert(
    ground: &[f32],
    shape: &[f32],
    ids: Option<&[f32]>,
    mask: Option<&[f32]>,
    w: usize,
    h: usize,
    cell_m: f32,
    s: &Settings,
) -> Inserted {
    let n = w * h;
    let floor = shape.iter().copied().filter(|v| v.is_finite()).fold(f32::INFINITY, f32::min);
    let floor = if floor.is_finite() { floor } else { 0.0 };
    let lift: Vec<f32> = shape
        .iter()
        .enumerate()
        .map(|(i, v)| (v - floor).max(0.0) * mask.map_or(1.0, |m| m[i].clamp(0.0, 1.0)))
        .collect();
    let inside = |i: usize| lift[i] > s.threshold_m;

    // 1. Label shapes (4-connected; different ids don't join).
    const NONE: u32 = u32::MAX;
    let mut label = vec![NONE; n];
    let mut stats: Vec<(f64, f32, u32)> = Vec::new(); // (sum of ground, min ground, cells)
    let mut queue = VecDeque::new();
    let same = |a: usize, b: usize| ids.is_none_or(|ids| (ids[a] - ids[b]).abs() < 1e-5);
    for start in 0..n {
        if label[start] != NONE || !inside(start) {
            continue;
        }
        let k = stats.len() as u32;
        let mut st = (0.0f64, f32::INFINITY, 0u32);
        label[start] = k;
        queue.push_back(start);
        while let Some(i) = queue.pop_front() {
            st.0 += ground[i] as f64;
            st.1 = st.1.min(ground[i]);
            st.2 += 1;
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize| {
                if label[j] == NONE && inside(j) && same(i, j) {
                    label[j] = k;
                    queue.push_back(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        stats.push(st);
    }

    // 2. One base level per shape, and the radius Flatten reaches over.
    let base: Vec<f32> = stats
        .iter()
        .map(|&(sum, min, count)| {
            let mean = (sum / count as f64) as f32;
            mean - s.sink * (mean - min)
        })
        .collect();
    let reach_m: Vec<f32> = stats
        .iter()
        .map(|&(_, _, count)| s.falloff * (count as f32 * cell_m * cell_m / std::f32::consts::PI).sqrt())
        .collect();

    // 3. Distance to the nearest shape and which one it is (two-pass chamfer),
    // then level the ground towards that shape's base.
    let mut ground2 = ground.to_vec();
    if s.flatten > 0.0 && !stats.is_empty() {
        let (dist, near) = nearest_shape(&label, w, h, cell_m);
        for i in 0..n {
            let k = near[i];
            if k == NONE {
                continue;
            }
            let k = k as usize;
            let weight = if label[i] != NONE {
                1.0
            } else if reach_m[k] > 0.0 {
                let t = (1.0 - dist[i] / reach_m[k]).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            } else {
                0.0
            };
            ground2[i] += s.flatten * weight * (base[k] - ground2[i]);
        }
    }

    // 4. Shapes replace the ground where they are higher.
    let mut height = ground2;
    let mut rock = vec![0.0f32; n];
    for i in 0..n {
        let k = label[i];
        if k == NONE {
            continue;
        }
        let top = base[k as usize] + s.amount * lift[i];
        if top > height[i] {
            height[i] = top;
            rock[i] = 1.0;
        }
    }
    Inserted { height, rock }
}

/// For every cell, the distance in metres to the nearest labelled cell and
/// that cell's label: a two-pass chamfer (3-4) distance transform carrying
/// labels, accurate to a few percent.
fn nearest_shape(label: &[u32], w: usize, h: usize, cell_m: f32) -> (Vec<f32>, Vec<u32>) {
    const NONE: u32 = u32::MAX;
    let (a, b) = (cell_m, cell_m * std::f32::consts::SQRT_2);
    let mut dist: Vec<f32> = label.iter().map(|&l| if l == NONE { f32::INFINITY } else { 0.0 }).collect();
    let mut near = label.to_vec();
    let relax = |dist: &mut [f32], near: &mut [u32], i: usize, j: usize, step: f32| {
        let d = dist[j] + step;
        if d < dist[i] {
            dist[i] = d;
            near[i] = near[j];
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if x > 0 {
                relax(&mut dist, &mut near, i, i - 1, a);
            }
            if y > 0 {
                relax(&mut dist, &mut near, i, i - w, a);
                if x > 0 {
                    relax(&mut dist, &mut near, i, i - w - 1, b);
                }
                if x + 1 < w {
                    relax(&mut dist, &mut near, i, i - w + 1, b);
                }
            }
        }
    }
    for y in (0..h).rev() {
        for x in (0..w).rev() {
            let i = y * w + x;
            if x + 1 < w {
                relax(&mut dist, &mut near, i, i + 1, a);
            }
            if y + 1 < h {
                relax(&mut dist, &mut near, i, i + w, a);
                if x + 1 < w {
                    relax(&mut dist, &mut near, i, i + w + 1, b);
                }
                if x > 0 {
                    relax(&mut dist, &mut near, i, i + w - 1, b);
                }
            }
        }
    }
    (dist, near)
}

impl NodeKind for Insert {
    fn schema(&self) -> &NodeSchema {
        &self.schema
    }
    fn evaluate(&self, ctx: &EvalContext) -> Result<Outputs> {
        let ground = ctx.input_grid("in")?;
        let shape = ctx.input_grid("shape")?;
        let ids = ctx.input("ids").map(|v| v.grid().clone());
        let mask = ctx.input("mask").map(|v| v.grid().clone());
        let spec = ctx.spec;
        let [dx, dy] = spec.cell_size_m();
        let settings = Settings {
            amount: ctx.f32("amount"),
            sink: ctx.f32("sink"),
            flatten: ctx.f32("flatten"),
            falloff: ctx.f32("falloff"),
            threshold_m: ctx.f32("threshold_m"),
        };
        let out = insert(
            &ground.data,
            &shape.data,
            ids.as_ref().map(|g| g.data.as_slice()),
            mask.as_ref().map(|g| g.data.as_slice()),
            spec.width as usize,
            spec.height as usize,
            (0.5 * (dx + dy)) as f32,
            &settings,
        );
        Ok(Outputs::from([
            ("height".to_string(), Value::Heightfield(Arc::new(Grid { spec, data: out.height }))),
            ("rock".to_string(), Value::Mask(Arc::new(Grid { spec, data: out.rock }))),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings { amount: 1.0, sink: 0.0, flatten: 0.0, falloff: 0.5, threshold_m: 0.05 }
    }

    /// A 3 m tall, flat-topped block 5 × 5 cells in the middle of a 21² grid.
    fn block() -> Vec<f32> {
        (0..21 * 21)
            .map(|i| {
                let (x, y) = (i % 21, i / 21);
                if (8..13).contains(&x) && (8..13).contains(&y) { 3.0 } else { 0.0 }
            })
            .collect()
    }

    #[test]
    fn a_block_keeps_its_flat_top_on_a_slope() {
        // Ground rising 1 m per cell to the east.
        let ground: Vec<f32> = (0..21 * 21).map(|i| (i % 21) as f32).collect();
        let out = insert(&ground, &block(), None, None, 21, 21, 1.0, &settings());
        // Mean ground under the block is 10 m, so the top is flat at 13 m,
        // where Add would give 11..15.
        let top: Vec<f32> = (8..13).map(|x| out.height[10 * 21 + x]).collect();
        assert!(top.iter().all(|&v| (v - 13.0).abs() < 1e-4), "{top:?}");
        // Off the block the ground is untouched.
        assert_eq!(out.height[0], 0.0);
        assert_eq!(out.height[20], 20.0);
        assert_eq!(out.rock[10 * 21 + 10], 1.0);
        assert_eq!(out.rock[0], 0.0);
    }

    #[test]
    fn sink_lowers_the_block_and_buries_its_uphill_side() {
        let ground: Vec<f32> = (0..21 * 21).map(|i| (i % 21) as f32).collect();
        let out = insert(&ground, &block(), None, None, 21, 21, 1.0, &Settings { sink: 1.0, ..settings() });
        // Sunk to the lowest ground under it (8 m): top at 11 m, and at the
        // block's uphill edge (12 m of ground) the ground wins.
        assert!((out.height[10 * 21 + 8] - 11.0).abs() < 1e-4);
        assert_eq!(out.height[10 * 21 + 12], 12.0);
        assert_eq!(out.rock[10 * 21 + 12], 0.0);
    }

    #[test]
    fn flatten_levels_the_ground_around_the_block() {
        let ground: Vec<f32> = (0..21 * 21).map(|i| (i % 21) as f32).collect();
        let out = insert(&ground, &block(), None, None, 21, 21, 1.0, &Settings { flatten: 1.0, falloff: 1.0, ..settings() });
        // Just outside the block's west edge the ground rises toward its base
        // (10 m); far away it is unchanged.
        assert!(out.height[10 * 21 + 7] > 7.0 && out.height[10 * 21 + 7] <= 10.0);
        assert_eq!(out.height[10 * 21], 0.0);
    }

    #[test]
    fn ids_keep_touching_rocks_apart() {
        let ground: Vec<f32> = (0..21 * 21).map(|i| (i % 21) as f32).collect();
        // Two blocks side by side, touching at x = 10/11, with different ids.
        let shape: Vec<f32> = (0..21 * 21)
            .map(|i| if (6..16).contains(&(i % 21)) && (8..13).contains(&(i / 21)) { 3.0 } else { 0.0 })
            .collect();
        let ids: Vec<f32> = (0..21 * 21).map(|i| if i % 21 <= 10 { 0.3 } else { 0.7 }).collect();
        let joined = insert(&ground, &shape, None, None, 21, 21, 1.0, &settings());
        let split = insert(&ground, &shape, Some(&ids), None, 21, 21, 1.0, &settings());
        // Joined: one top at mean 10.5 + 3. Split: two tops, 8 + 3 and 13 + 3.
        assert!((joined.height[10 * 21 + 6] - 13.5).abs() < 1e-4);
        assert!((split.height[10 * 21 + 6] - 11.0).abs() < 1e-4);
        assert!((split.height[10 * 21 + 15] - 16.0).abs() < 1e-4);
    }

    #[test]
    fn a_raised_flat_shape_input_counts_from_its_floor() {
        // Rocks built on a clipped surface 100 m up insert the same as on 0 m.
        let ground = vec![5.0f32; 21 * 21];
        let raised: Vec<f32> = block().iter().map(|v| v + 100.0).collect();
        let a = insert(&ground, &block(), None, None, 21, 21, 1.0, &settings());
        let b = insert(&ground, &raised, None, None, 21, 21, 1.0, &settings());
        assert_eq!(a.height, b.height);
    }
}
