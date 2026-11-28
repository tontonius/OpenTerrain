//! Conservative, slope-limited diffusion of material above the talus angle
//! (after Musgrave, Kolb & Mace 1989, "The synthesis and rendering of eroded
//! fractal terrains", SIGGRAPH). Material moves to all eight neighbours, each
//! compared with the talus slope over its own distance, so the angle holds on
//! diagonals too: with only the four edge neighbours a 35° talus stands at
//! about 45° along the diagonals (atan(√2 · tan 35°)).
//!
//! Each face moves `weight · diffusivity · dt / d²` of its excess, with the
//! weights of the isotropic nine-point Laplacian (2/3 on edges, 1/3 on
//! diagonals; e.g. Patra & Karttunen 2006), so in the linear regime the
//! stencil diffuses at `diffusivity` in every direction, as the four-point
//! one did along the axes.
//!
//! This is the CPU reference; `shaders/thermal.comp` must match it.

use rayon::prelude::*;
use terrain_field::Grid;

use super::{Inputs, OPPOSITE, depth_mask, neighbours, time_steps};
use crate::{Monitor, Result, check};

/// Face weights for edge and diagonal neighbours.
pub const EDGE_WEIGHT: f32 = 2.0 / 3.0;
pub const DIAGONAL_WEIGHT: f32 = 1.0 / 3.0;

/// Settings, as on the Thermal Erosion node.
pub struct Settings {
    pub duration_s: f64,
    pub talus_angle_deg: f32,
    /// Diffusivity of loose material above the talus angle, m²/s.
    pub diffusivity_m2_s: f32,
}

/// Talus slope, diffusivity and time steps, shared by the CPU version and the
/// GPU kernel.
pub struct Steps {
    /// Tangent of the talus angle.
    pub talus: f32,
    pub diffusivity: f32,
    pub steps: usize,
    pub dt: f32,
}

impl Steps {
    /// Steps for cells `dx` × `dy` metres.
    pub fn new(s: &Settings, dx: f32, dy: f32) -> Result<Self> {
        let diffusivity = s.diffusivity_m2_s;
        let spacing = dx.min(dy);
        // With k = diffusivity · dt / spacing², an edge face moves 2k/3 of its
        // excess and a diagonal k/6. A peak above eight equal neighbours closes
        // 4k of its excess per step (8k/3 + 2k/3 lost, 2k/3 gained): at most
        // 0.8 with k ≤ 0.2, so it never overshoots.
        let max_dt = if diffusivity > 0.0 {
            (0.2 * spacing * spacing / diffusivity).min(1.0)
        } else {
            1.0
        };
        let (steps, dt) = time_steps(s.duration_s, max_dt)?;
        let talus = libm::tanf(s.talus_angle_deg * (std::f32::consts::PI / 180.0));
        Ok(Self {
            talus,
            diffusivity,
            steps,
            dt,
        })
    }
}

/// The settled terrain and where material collected.
pub struct Output {
    pub height: Grid,
    /// Net increase in height, as a mask (half brightness at 1 m).
    pub debris: Grid,
}

/// Let material above the talus angle slide down `inputs.terrain`.
pub fn solve(inputs: &Inputs, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    check(monitor)?;
    let d = inputs;
    let Steps {
        talus,
        diffusivity,
        steps,
        dt,
    } = Steps::new(s, d.distance[0], d.distance[2])?;
    let mut height = d.terrain.data.clone();
    let mut next = height.clone();
    let mut flux = vec![[0.0f32; 8]; d.len];
    monitor.report(0.0);
    for step in 0..steps {
        check(monitor)?;
        flux.par_iter_mut().enumerate().for_each(|(i, out)| {
            for (k, j) in neighbours(i, d.width, d.len).into_iter().enumerate() {
                let excess = (height[i] - height[j] - talus * d.distance[k]).max(0.0);
                // Face strength preserves a zero-mask cell exactly, including deposition.
                let weight = if k < 4 { EDGE_WEIGHT } else { DIAGONAL_WEIGHT };
                out[k] = excess * diffusivity * dt * weight / (d.distance[k] * d.distance[k])
                    * d.strength(i).min(d.strength(j))
                    * d.softness(i);
            }
        });
        check(monitor)?;
        next.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut delta = 0.0;
            for (k, j) in neighbours(i, d.width, d.len).into_iter().enumerate() {
                let incoming = if j == i { 0.0 } else { flux[j][OPPOSITE[k]] };
                delta += incoming - flux[i][k];
            }
            *out = height[i] + delta;
        });
        std::mem::swap(&mut height, &mut next);
        if step % (steps / 100).max(1) == 0 {
            monitor.report((step + 1) as f32 / steps as f32 * 0.99);
        }
    }
    check(monitor)?;
    let debris = height
        .par_iter()
        .zip(&d.terrain.data)
        .map(|(a, b)| (a - b).max(0.0))
        .collect();
    let spec = d.terrain.spec;
    let output = Output {
        height: Grid { spec, data: height },
        debris: depth_mask(spec, debris, 1.0),
    };
    monitor.report(1.0);
    Ok(output)
}
