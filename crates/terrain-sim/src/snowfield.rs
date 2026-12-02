//! Snowfield: thick snow built up over several cascades (periods of
//! snowfall). The snow changes the terrain's shape: it buries small detail
//! under smooth surfaces, banks up in walls below cliffs, and leaves only
//! steep rock showing.
//!
//! Each cascade:
//!
//! 1. **Fall.** A layer `intensity` thick lands above the snow line (more on
//!    slopes facing away from the wind). Later cascades can drop less
//!    (taper).
//! 2. **Flow.** Snow steeper than the slip-off angle runs downhill, for a
//!    limited time (duration). Flows that run out of time stop part-way, as
//!    lobes with steep fronts, and the next cascade's snow stacks on them,
//!    building embankments. A layer of adhered snow never moves, but it
//!    thins out on ground much steeper than the slip-off angle: cliff faces
//!    shed all their snow and show rock, while the snow above their edges
//!    keeps a lip. With Sharp buildup, deep snow holds a steeper angle than
//!    thin snow, so piles end in crisp walls.
//! 3. **Settle.** Snow drifts into small hollows, filling them towards the
//!    level of the snow around them, so it buries small detail while ridges
//!    keep their shape.
//! 4. **Melt.** An even share of the cascade's snow melts everywhere, so
//!    thin snow clears first.
//!
//! Then, at full resolution, Surface details crumple the snow a little, and
//! Flows cut fine furrows down the fall line where snow drains off steep
//! slopes.
//!
//! Fine grids run the cascades on a coarser grid first and are refined at
//! full resolution (see [`Pyramid`]), so a preview and a build agree.

use rayon::prelude::*;
use terrain_field::ops::{gaussian_blur, gradient, smoothstep};
use terrain_field::seed::derive;
use terrain_field::{Grid, GridSpec};

use crate::erosion::sediments::{Part, Pyramid, downsample, upsample, value_noise};
use crate::erosion::thermal::{DIAGONAL_WEIGHT, EDGE_WEIGHT};
use crate::erosion::{Inputs, OPPOSITE, neighbours};
use crate::{Monitor, Result, check, invalid};

/// Share of the excess above the slip-off slope moved across a face per
/// iteration (as Sediments' RATE).
const FLOW_RATE: f32 = 0.2;
/// Adhered snow thins out from ADHERED_FROM_DEG below the slip-off angle
/// to ADHERED_TO_DEG above it.
const ADHERED_FROM_DEG: f32 = 5.0;
const ADHERED_TO_DEG: f32 = 10.0;
/// Settle 1 fills hollows up to the snow level around them within about
/// this distance, metres.
const SETTLE_RADIUS_M: f64 = 40.0;
/// Grids larger than this run the cascades on a coarser grid first.
const COARSE_MAX: u32 = 513;
/// Steepest slope any snow holds, even deep snow with Sharp buildup.
const MAX_SLIP_DEG: f32 = 85.0;
/// Sharp buildup 1: deep snow holds this much steeper than the slip-off angle.
const SHARP_DEG: f32 = 20.0;
/// Sharp buildup: snow this many intensities deep holds the steepest angle.
const SHARP_DEPTH: f32 = 2.0;
/// Flows: drained area (m²) where furrows begin and where they are full depth.
const FLOW_AREA_FROM_M2: f64 = 2.0e4;
const FLOW_AREA_FULL_M2: f64 = 4.0e5;
/// Flows only cut snow on slopes steeper than this (degrees), fully from FLOW_STEEP_FULL.
const FLOW_STEEP_FROM: f32 = 12.0;
const FLOW_STEEP_FULL: f32 = 28.0;
/// Surface details: the crumples' size, metres, and depth as a share of
/// the intensity.
const DETAIL_M: f64 = 35.0;
const DETAIL_DEPTH: f32 = 0.35;

/// Settings, as on the Snowfield node.
pub struct Settings {
    /// Periods of snowfall.
    pub cascades: u32,
    /// Snow that lands in the first cascade, metres.
    pub intensity_m: f32,
    /// How long each cascade's snow flows, 0..1: longer runs further and
    /// builds deeper piles.
    pub duration: f32,
    /// Each cascade drops this much less than the one before (0..0.9).
    pub taper: f32,
    /// How much the snow surface relaxes into a smooth blanket, 0..1.
    pub settle: f32,
    /// Height above which snow falls.
    pub snow_line_m: f32,
    /// Height over which snowfall fades in around the snow line.
    pub transition_m: f32,
    /// Snow slides off slopes steeper than this.
    pub slip_angle_deg: f32,
    /// Snow that never moves, metres; none on ground ADHERED_TO_DEG
    /// steeper than the slip-off angle.
    pub adhesion_m: f32,
    /// How much steeper deep snow holds than thin snow, 0..1.
    pub sharp: f32,
    /// Share of each cascade's snow that melts, evenly, 0..1.
    pub melt: f32,
    /// How much more snow lands on slopes facing away from the wind, 0..1.
    pub wind: f32,
    /// Direction the wind blows towards (0° = +X, 90° = +Y).
    pub wind_direction_deg: f64,
    /// Depth of the furrows Flows cut, metres (0: none).
    pub flows_depth_m: f32,
    /// Crumpled surface detail, 0..1.
    pub surface: f32,
    pub seed: u64,
}

/// The snowy terrain and the snow's depth.
pub struct Output {
    pub height: Grid,
    /// Snow depth, metres.
    pub depth: Grid,
}

/// Build up snow on `terrain`.
pub fn solve(terrain: &Grid, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    check(monitor)?;
    if !(0.0..=10_000.0).contains(&s.intensity_m)
        || !(1.0..90.0).contains(&s.slip_angle_deg)
        || !(0.0..=10_000.0).contains(&s.adhesion_m)
        || !(0.0..=10_000.0).contains(&s.flows_depth_m)
    {
        return Err(invalid(
            "snowfield needs an intensity, adhered snow and flow depth of 0 to 10,000 m and a slip-off angle of 1 to 90°",
        ));
    }
    let spec = terrain.spec;
    monitor.report(0.0);
    let mut depth = match Pyramid::with_max(spec, COARSE_MAX) {
        None => {
            let inputs = Inputs::new(spec, terrain, None, None)?;
            let mut depth = vec![0.0f32; inputs.len];
            let part = Part { inner: monitor, from: 0.0, to: 0.9 };
            Level::new(&inputs, s).cascades(&inputs, s, &mut depth, &part)?;
            depth
        }
        Some(p) => {
            let bed = Grid { spec: p.coarse, data: downsample(&terrain.data, spec, p.coarse, p.half) };
            let coarse = Inputs::new(p.coarse, &bed, None, None)?;
            let mut depth = vec![0.0f32; coarse.len];
            let part = Part { inner: monitor, from: 0.0, to: 0.75 };
            Level::new(&coarse, s).cascades(&coarse, s, &mut depth, &part)?;
            let mut depth = upsample_without_dips(&depth, p.coarse, spec);
            // At full resolution the snow only moves locally, off the detail
            // the coarse grid could not see.
            let fine = Inputs::new(spec, terrain, None, None)?;
            let fine_level = Level::new(&fine, s);
            let part = Part { inner: monitor, from: 0.75, to: 0.9 };
            fine_level.flow(&fine, &mut depth, p.refine_iterations, &part)?;
            depth
        }
    };
    check(monitor)?;
    if s.surface > 0.0 {
        crumple(terrain, s, &mut depth);
    }
    if s.flows_depth_m > 0.0 {
        flows(terrain, s, &mut depth);
    }
    check(monitor)?;
    let height = terrain.data.par_iter().zip(&depth).map(|(b, d)| b + d).collect();
    monitor.report(1.0);
    Ok(Output { height: Grid { spec, data: height }, depth: Grid { spec, data: depth } })
}

/// What one grid's simulation works from.
struct Level {
    /// Where snow lands (0..): altitude times wind loading.
    fall: Vec<f32>,
    /// Tangent of the slip-off angle.
    slip: f32,
    /// Sharp buildup: extra tangent at full depth, and that depth.
    sharp: f32,
    sharp_depth: f32,
    /// Snow that never moves at each sample, metres.
    adhered: Vec<f32>,
    /// Settle, 0..1.
    settle: f64,
    flow_iterations: u32,
}

/// How much each sample faces `direction_deg`: +1 for a slope facing it, -1
/// facing away, 0 on level ground.
fn facing(gx: &Grid, gy: &Grid, direction_deg: f64) -> Vec<f32> {
    let r = direction_deg.to_radians();
    let (fx, fy) = (libm::cos(r) as f32, libm::sin(r) as f32);
    gx.data
        .par_iter()
        .zip(&gy.data)
        .map(|(&dx, &dy)| {
            let steep = (dx * dx + dy * dy).sqrt();
            if steep > 0.0 { (-dx * fx - dy * fy) / steep * smoothstep(0.0, 0.1, steep) } else { 0.0 }
        })
        .collect()
}

impl Level {
    fn new(d: &Inputs, s: &Settings) -> Self {
        let bed = d.terrain;
        let (gx, gy) = gradient(bed);
        let lee = facing(&gx, &gy, s.wind_direction_deg);
        let (line, band) = (s.snow_line_m, s.transition_m.max(1.0e-3));
        let wind = s.wind.clamp(0.0, 1.0);
        let fall = bed
            .data
            .par_iter()
            .zip(&lee)
            .map(|(&h, &lee)| smoothstep(line - 0.5 * band, line + 0.5 * band, h) * (1.0 + wind * lee).max(0.0))
            .collect();
        let size = d.width.max(d.len / d.width) as f32;
        let slip = libm::tanf(s.slip_angle_deg.to_radians());
        let sharpest = (s.slip_angle_deg + SHARP_DEG * s.sharp.clamp(0.0, 1.0)).min(MAX_SLIP_DEG);
        let sharpest = libm::tanf(sharpest.to_radians());
        let step = |share: f32| if share > 0.0 { (share * size).ceil().max(1.0) as u32 } else { 0 };
        Self {
            fall,
            slip,
            sharp: (sharpest - slip).max(0.0),
            sharp_depth: (SHARP_DEPTH * s.intensity_m).max(0.01),
            adhered: {
                let adhesion = s.adhesion_m.max(0.0);
                let (a, b) = (s.slip_angle_deg - ADHERED_FROM_DEG, s.slip_angle_deg + ADHERED_TO_DEG);
                gx.data
                    .par_iter()
                    .zip(&gy.data)
                    .map(|(x, y)| {
                        let deg = libm::atanf((x * x + y * y).sqrt()).to_degrees();
                        adhesion * (1.0 - smoothstep(a, b, deg))
                    })
                    .collect()
            },
            settle: s.settle.clamp(0.0, 1.0) as f64,
            // Duration 1: flows can cross the grid once per cascade.
            flow_iterations: step(s.duration.clamp(0.0, 1.0)),
        }
    }

    /// Every cascade: fall, flow, settle, melt.
    fn cascades(&self, d: &Inputs, s: &Settings, depth: &mut [f32], monitor: &dyn Monitor) -> Result<()> {
        let cascades = s.cascades.clamp(1, 64);
        let keep = 1.0 - s.taper.clamp(0.0, 0.9);
        let melt = s.melt.clamp(0.0, 1.0);
        let n = cascades as f32;
        for c in 0..cascades {
            check(monitor)?;
            let amount = s.intensity_m * keep.powi(c as i32);
            depth.par_iter_mut().zip(&self.fall).for_each(|(v, f)| *v += amount * f);
            let at = |share: f32| (c as f32 + share) / n;
            let part = Part { inner: monitor, from: at(0.0), to: at(1.0) };
            self.flow(d, depth, self.flow_iterations, &part)?;
            self.settle(d, depth);
            if melt > 0.0 {
                let gone = melt * amount;
                depth.par_iter_mut().for_each(|v| *v = (*v - gone).max(0.0));
            }
        }
        Ok(())
    }

    /// Snow steeper than the slip-off angle (steeper still for deep snow,
    /// with Sharp buildup) runs downhill.
    fn flow(&self, d: &Inputs, depth: &mut [f32], iterations: u32, monitor: &dyn Monitor) -> Result<()> {
        let bed = &d.terrain.data;
        relax(d, depth, &self.adhered, iterations, monitor, |depth, i, j, k| {
            let dh = bed[i] + depth[i] - bed[j] - depth[j];
            let holds = self.slip + self.sharp * smoothstep(0.0, self.sharp_depth, depth[i]);
            let w = if k < 4 { EDGE_WEIGHT } else { DIAGONAL_WEIGHT };
            FLOW_RATE * (dh - holds * d.distance[k]).max(0.0) * w
        })
    }

    /// Settling: snow drifts into small hollows, filling them up towards
    /// the level of the snow around them, so the snow buries detail smaller
    /// than about SETTLE_RADIUS_M. Ridges keep their shape, and whole slopes
    /// don't slump into the valleys.
    fn settle(&self, d: &Inputs, depth: &mut [f32]) {
        if self.settle <= 0.0 {
            return;
        }
        let bed = d.terrain;
        let surface = Grid { spec: bed.spec, data: bed.data.par_iter().zip(&*depth).map(|(b, v)| b + v).collect() };
        let around = gaussian_blur(&surface, self.settle * SETTLE_RADIUS_M);
        depth.par_iter_mut().enumerate().for_each(|(i, v)| {
            if self.fall[i] > 0.0 {
                *v += (around.data[i] - surface.data[i]).max(0.0) * self.fall[i].min(1.0);
            }
        });
    }
}

/// Move snow for `iterations` by `flux` (what crosses from sample `i` to its
/// neighbour `j` through face `k`), never more than a sample holds above
/// its `adhered` snow.
fn relax<F>(d: &Inputs, depth: &mut [f32], adhered: &[f32], iterations: u32, monitor: &dyn Monitor, flux: F) -> Result<()>
where
    F: Fn(&[f32], usize, usize, usize) -> f32 + Sync,
{
    if iterations == 0 {
        return Ok(());
    }
    let mut next = vec![0.0f32; d.len];
    let mut scale = vec![0.0f32; d.len];
    let outflow = |depth: &[f32], i: usize| -> f32 {
        neighbours(i, d.width, d.len)
            .into_iter()
            .enumerate()
            .filter(|&(_, j)| j != i)
            .map(|(k, j)| flux(depth, i, j, k))
            .sum()
    };
    let mut current = depth.to_vec();
    for done in 1..=iterations {
        check(monitor)?;
        scale.par_iter_mut().enumerate().for_each(|(i, out)| {
            let free = (current[i] - adhered[i]).max(0.0);
            let o = outflow(&current, i);
            *out = if o > free { if o > 0.0 { free / o } else { 0.0 } } else { 1.0 };
        });
        next.par_iter_mut().enumerate().for_each(|(i, out)| {
            let mut v = current[i] - outflow(&current, i) * scale[i];
            for (k, j) in neighbours(i, d.width, d.len).into_iter().enumerate() {
                if j != i {
                    v += flux(&current, j, i, OPPOSITE[k]) * scale[j];
                }
            }
            *out = v.max(0.0);
        });
        std::mem::swap(&mut current, &mut next);
        if done.is_multiple_of((iterations / 20).max(1)) {
            monitor.report(done as f32 / iterations as f32);
        }
    }
    depth.copy_from_slice(&current);
    Ok(())
}

/// Scale the coarse depth up smoothly (Catmull-Rom), but never below the
/// least of the four coarse samples around: the cubic dips between a deep
/// drift and a thin adhered layer, which would leave a row of bare holes a
/// coarse sample apart along every ridge.
fn upsample_without_dips(coarse: &[f32], cs: GridSpec, fs: GridSpec) -> Vec<f32> {
    let mut fine = upsample(coarse, cs, fs);
    let at = |f: usize, fine_n: u32, coarse_n: u32| -> (usize, usize) {
        let (num, den) = (f as u64 * (coarse_n - 1) as u64, (fine_n - 1).max(1) as u64);
        let lo = (num / den) as usize;
        (lo, (lo + 1).min(coarse_n as usize - 1))
    };
    let cw = cs.width as usize;
    fine.par_chunks_mut(fs.width as usize).enumerate().for_each(|(y, row)| {
        let (y0, y1) = at(y, fs.height, cs.height);
        for (x, v) in row.iter_mut().enumerate() {
            let (x0, x1) = at(x, fs.width, cs.width);
            let lo = coarse[y0 * cw + x0].min(coarse[y0 * cw + x1]).min(coarse[y1 * cw + x0]).min(coarse[y1 * cw + x1]);
            *v = v.max(lo);
        }
    });
    fine
}

/// Surface details: crumple the snow with ridged noise, more where it is
/// deep. The same place gets the same crumples at any resolution.
fn crumple(terrain: &Grid, s: &Settings, depth: &mut [f32]) {
    let amount = s.surface.clamp(0.0, 1.0) * DETAIL_DEPTH * s.intensity_m;
    let (a, b) = (derive(s.seed, 11), derive(s.seed, 12));
    let noise = Grid::from_fn(terrain.spec, |x, y| {
        let n = 0.65 * value_noise(a, x / DETAIL_M, y / DETAIL_M) + 0.35 * value_noise(b, x / (0.4 * DETAIL_M), y / (0.4 * DETAIL_M));
        // Ridged: sharp creases at the noise's middle.
        1.0 - (2.0 * n - 1.0).abs() - 0.5
    });
    depth.par_iter_mut().zip(&noise.data).for_each(|(v, n)| {
        if *v > 0.0 {
            *v = (*v + amount * n * smoothstep(0.0, amount.max(1.0e-3), *v)).max(0.0);
        }
    });
}

/// Flows: furrows down the fall line where snow drains off steep slopes.
/// Water-style routing over the snow surface (each sample to its steepest
/// lower neighbour) gives the drained area; furrows deepen with it.
fn flows(terrain: &Grid, s: &Settings, depth: &mut [f32]) {
    let spec = terrain.spec;
    let (w, len) = (spec.width as usize, spec.len());
    let surface = Grid { spec, data: terrain.data.par_iter().zip(&*depth).map(|(b, d)| b + d).collect() };
    let [dx, dy] = spec.cell_size_m();
    let diag = (dx * dx + dy * dy).sqrt();
    let dist = [dx, dx, dy, dy, diag, diag, diag, diag].map(|v| v as f32);
    let mut order: Vec<usize> = (0..len).collect();
    order.par_sort_unstable_by(|&a, &b| surface.data[b].total_cmp(&surface.data[a]).then(a.cmp(&b)));
    let mut area = vec![(dx * dy) as f64; len];
    for &i in &order {
        let h = surface.data[i];
        let mut best = (0.0f32, i);
        for (k, j) in neighbours(i, w, len).into_iter().enumerate() {
            let drop = (h - surface.data[j]) / dist[k];
            if j != i && drop > best.0 {
                best = (drop, j);
            }
        }
        if best.1 != i {
            area[best.1] += area[i];
        }
    }
    let (gx, gy) = gradient(&surface);
    let (from, full) = (FLOW_AREA_FROM_M2.ln() as f32, FLOW_AREA_FULL_M2.ln() as f32);
    let (s0, s1) = (libm::tanf(FLOW_STEEP_FROM.to_radians()), libm::tanf(FLOW_STEEP_FULL.to_radians()));
    let cut = Grid {
        spec,
        data: (0..len)
            .into_par_iter()
            .map(|i| {
                let steep = (gx.data[i] * gx.data[i] + gy.data[i] * gy.data[i]).sqrt();
                smoothstep(from, full, area[i].ln() as f32)
                    * smoothstep(s0, s1, steep)
                    * smoothstep(0.0, 1.0, depth[i])
            })
            .collect(),
    };
    // A sample wide is too sharp: soften the furrows to about two.
    let cut = gaussian_blur(&cut, 0.8 * dx.min(dy));
    let amount = s.flows_depth_m;
    depth.par_iter_mut().zip(&cut.data).for_each(|(v, c)| *v = (*v - amount * c).max(0.0));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Unmonitored;

    fn settings() -> Settings {
        Settings {
            cascades: 4,
            intensity_m: 4.0,
            duration: 0.5,
            taper: 0.0,
            settle: 0.5,
            snow_line_m: 0.0,
            transition_m: 1.0,
            slip_angle_deg: 40.0,
            adhesion_m: 0.5,
            sharp: 0.0,
            melt: 0.0,
            wind: 0.0,
            wind_direction_deg: 0.0,
            flows_depth_m: 0.0,
            surface: 0.0,
            seed: 1,
        }
    }

    /// A 64 × 64 cone, 300 m high with 50° flanks, on a 640 m square.
    fn cone() -> Grid {
        let spec = GridSpec::new(64, 64, [0.0, 0.0], [640.0, 640.0]);
        Grid::from_fn(spec, |x, y| {
            let r = ((x - 320.0).powi(2) + (y - 320.0).powi(2)).sqrt();
            (300.0 - 1.2 * r).max(0.0) as f32 + 1000.0
        })
    }

    fn mean(g: &Grid) -> f64 {
        g.data.iter().map(|&v| v as f64).sum::<f64>() / g.data.len() as f64
    }

    #[test]
    fn flowing_snow_is_conserved() {
        // Settling fills hollows with snow drifted in from outside the grid.
        let out = solve(&cone(), &Settings { settle: 0.0, ..settings() }, &Unmonitored).unwrap();
        assert!((mean(&out.depth) - 16.0).abs() < 1.0e-2, "mean depth {}", mean(&out.depth));
        assert!(out.depth.data.iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn snow_slides_off_steep_slopes_and_banks_up_below() {
        let out = solve(&cone(), &Settings { duration: 1.0, ..settings() }, &Unmonitored).unwrap();
        let flank = out.depth.get(32, 32 + 12);
        let foot = out.depth.get(32, 32 + 26);
        assert!(flank < 8.0, "the 50° flank sheds most of its snow: {flank}");
        assert!(foot > 16.0, "snow banks up at the foot: {foot}");
    }

    #[test]
    fn adhered_snow_stays_on_slopes_but_not_on_cliffs() {
        let base = Settings { duration: 1.0, adhesion_m: 2.0, ..settings() };
        // The 50° flank is within ADHERED_TO_DEG of 48°: it keeps some.
        let out = solve(&cone(), &Settings { slip_angle_deg: 48.0, ..base }, &Unmonitored).unwrap();
        assert!(out.depth.get(32, 32 + 12) > 0.5);
        // 20° past a 30° slip-off angle, it keeps none.
        let out = solve(&cone(), &Settings { slip_angle_deg: 30.0, ..base }, &Unmonitored).unwrap();
        assert!(out.depth.get(32, 32 + 12) < 0.5);
    }

    #[test]
    fn a_high_slip_off_angle_keeps_snow_on_the_flanks() {
        let out = solve(&cone(), &Settings { slip_angle_deg: 60.0, ..settings() }, &Unmonitored).unwrap();
        assert!(out.depth.get(32, 32 + 12) > 10.0);
    }

    #[test]
    fn sharp_buildup_holds_deep_snow_on_steeper_ground() {
        let base = Settings { slip_angle_deg: 35.0, duration: 1.0, ..settings() };
        let soft = solve(&cone(), &base, &Unmonitored).unwrap();
        let sharp = solve(&cone(), &Settings { sharp: 1.0, ..base }, &Unmonitored).unwrap();
        let (a, b) = (soft.depth.get(32, 32 + 12), sharp.depth.get(32, 32 + 12));
        assert!(b > a + 1.0, "flank soft {a}, sharp {b}");
    }

    #[test]
    fn melt_clears_thin_snow_but_piles_last() {
        let plain = solve(&cone(), &Settings { duration: 1.0, ..settings() }, &Unmonitored).unwrap();
        let melted = solve(&cone(), &Settings { duration: 1.0, melt: 1.0, ..settings() }, &Unmonitored).unwrap();
        // The even blanket on the plain is gone; the pile at the foot is not.
        assert!(melted.depth.get(2, 2) < 0.01);
        assert!(melted.depth.get(32, 32 + 26) > 0.0);
        assert!(mean(&melted.depth) < 0.5 * mean(&plain.depth));
    }

    #[test]
    fn nothing_falls_below_the_snow_line() {
        let s = Settings { snow_line_m: 1200.0, transition_m: 10.0, slip_angle_deg: 60.0, ..settings() };
        let out = solve(&cone(), &s, &Unmonitored).unwrap();
        assert_eq!(out.depth.get(2, 2), 0.0);
        assert!(out.depth.get(32, 32) > 0.0);
    }

    #[test]
    fn flows_cut_into_the_snow_only() {
        // A 35° slope 1.3 km long with a shallow V down the middle.
        let spec = GridSpec::new(64, 64, [0.0, 0.0], [1280.0, 1280.0]);
        let slope = Grid::from_fn(spec, |x, y| (0.7 * y + 0.15 * (x - 640.0).abs()) as f32);
        let s = Settings { slip_angle_deg: 60.0, flows_depth_m: 2.0, ..settings() };
        let plain = solve(&slope, &Settings { flows_depth_m: 0.0, ..s }, &Unmonitored).unwrap();
        let cut = solve(&slope, &s, &Unmonitored).unwrap();
        assert!(mean(&cut.depth) < mean(&plain.depth), "flows cut furrows");
        assert!(cut.depth.data.iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn same_inputs_same_snow() {
        let s = Settings { surface: 0.8, flows_depth_m: 1.0, melt: 0.2, sharp: 0.5, ..settings() };
        let a = solve(&cone(), &s, &Unmonitored).unwrap();
        let b = solve(&cone(), &s, &Unmonitored).unwrap();
        assert_eq!(a.depth.data, b.depth.data);
    }
}
