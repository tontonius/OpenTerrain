//! Flow: drained area (D-infinity or D8), flow direction and drainage
//! basins on the drainage grid.

use rayon::prelude::*;
use terrain_field::Grid;
use terrain_field::ops::gaussian_blur;

use crate::hydrology::drainage::Drainage;
use crate::hydrology::routing::{
    FLOW_HI_M2, FLOW_LO_M2, LINK_OUTLET, Routing, accumulate_d8, log_mask, unit_hash,
};
use crate::{Monitor, Result, check};

/// Settings, as on the Flow node.
pub struct Settings {
    /// D-infinity (true) or D8 (false).
    pub d_inf: bool,
    /// Drainage grid cell size.
    pub detail_m: f64,
}

/// Flow masks on the terrain's grid.
pub struct Output {
    /// Drained area, log scale.
    pub accumulation: Grid,
    /// Flow direction, 0..1 = 0..360° (0° = +X).
    pub direction: Grid,
    /// Each drainage basin's own value.
    pub basins: Grid,
}

/// Tarboton's D-infinity facets: (cardinal neighbour, diagonal neighbour).
const FACETS: [((i64, i64), (i64, i64)); 8] = [
    ((1, 0), (1, -1)),
    ((0, -1), (1, -1)),
    ((0, -1), (-1, -1)),
    ((-1, 0), (-1, -1)),
    ((-1, 0), (-1, 1)),
    ((0, 1), (-1, 1)),
    ((0, 1), (1, 1)),
    ((1, 0), (1, 1)),
];

/// Where D-infinity sends a cell's water: up to two neighbours with shares,
/// and the flow direction in degrees (0° = +X, 90° = +Y).
struct Split {
    to: [usize; 2],
    share: [f64; 2],
    angle_deg: f64,
}

/// D-infinity (Tarboton 1997) on the filled surface `z`, for an interior cell.
fn dinf(z: &[f64], i: usize, w: usize, dx: f64, dy: f64) -> Option<Split> {
    let (cx, cy) = ((i % w) as i64, (i / w) as i64);
    let at = |(ox, oy): (i64, i64)| (cy + oy) as usize * w + (cx + ox) as usize;
    let mut best: Option<(f64, Split)> = None;
    for (card, diag) in FACETS {
        let along_x = card.0 != 0;
        let (d1, d2) = if along_x { (dx, dy) } else { (dy, dx) };
        let (e0, e1, e2) = (z[i], z[at(card)], z[at(diag)]);
        let s1 = (e0 - e1) / d1;
        let s2 = (e1 - e2) / d2;
        let r_max = libm::atan2(d2, d1);
        let (r, s) = {
            let r = libm::atan2(s2, s1);
            if r < 0.0 {
                (0.0, s1)
            } else if r > r_max {
                (r_max, (e0 - e2) / (d1 * d1 + d2 * d2).sqrt())
            } else {
                (r, (s1 * s1 + s2 * s2).sqrt())
            }
        };
        if s <= 0.0 || best.as_ref().is_some_and(|(b, _)| s <= *b) {
            continue;
        }
        let to_diag = r / r_max;
        // Direction: along the cardinal step, turned by r towards the diagonal.
        let card_angle = libm::atan2(card.1 as f64, card.0 as f64);
        let perp = (diag.0 - card.0, diag.1 - card.1);
        let perp_angle = libm::atan2(perp.1 as f64, perp.0 as f64);
        let (vx, vy) = (
            libm::cos(card_angle) * libm::cos(r) + libm::cos(perp_angle) * libm::sin(r),
            libm::sin(card_angle) * libm::cos(r) + libm::sin(perp_angle) * libm::sin(r),
        );
        best = Some((
            s,
            Split {
                to: [at(card), at(diag)],
                share: [1.0 - to_diag, to_diag],
                angle_deg: degrees(vx, vy),
            },
        ));
    }
    best.map(|(_, split)| split)
}

/// Angle of (x, y) in degrees, 0..360.
fn degrees(x: f64, y: f64) -> f64 {
    let a = libm::atan2(y, x).to_degrees();
    if a < 0.0 { a + 360.0 } else { a }
}

/// Drained area (m²) and flow direction (degrees) of every cell.
pub(crate) fn accumulate(
    r: &Routing,
    z: &[f64],
    w: usize,
    ht: usize,
    dx: f64,
    dy: f64,
    d_inf: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = z.len();
    let d8_angle = |i: usize| -> f64 {
        let j = r.receiver[i];
        if j == i {
            // Outlets drain off the nearest edge.
            let (x, y) = (i % w, i / w);
            let edges = [(x, 180.0), (w - 1 - x, 0.0), (y, 270.0), (ht - 1 - y, 90.0)];
            return edges.iter().min_by_key(|e| e.0).unwrap().1;
        }
        let (ox, oy) = ((j % w) as f64 - (i % w) as f64, (j / w) as f64 - (i / w) as f64);
        degrees(ox * dx, oy * dy)
    };
    if !d_inf {
        let angles = (0..n).into_par_iter().map(d8_angle).collect();
        return (accumulate_d8(r, dx * dy), angles);
    }
    let splits: Vec<Option<Split>> = (0..n)
        .into_par_iter()
        .map(|i| {
            if r.link[i] == LINK_OUTLET {
                None
            } else {
                dinf(z, i, w, dx, dy)
            }
        })
        .collect();
    // Receivers are strictly lower on the filled surface, so they come
    // earlier in the routing stack: walk it backwards.
    let mut area = vec![dx * dy; n];
    for &i in r.stack.iter().rev() {
        match &splits[i] {
            Some(s) => {
                let a = area[i];
                for k in 0..2 {
                    if s.share[k] > 0.0 {
                        area[s.to[k]] += a * s.share[k];
                    }
                }
            }
            None => {
                let j = r.receiver[i];
                if j != i {
                    let a = area[i];
                    area[j] += a;
                }
            }
        }
    }
    let angles = (0..n)
        .into_par_iter()
        .map(|i| splits[i].as_ref().map_or_else(|| d8_angle(i), |s| s.angle_deg))
        .collect();
    (area, angles)
}

/// Largest value in each cell's 3×3 neighbourhood.
fn dilate(grid: &Grid) -> Grid {
    let (w, h) = (grid.spec.width as i64, grid.spec.height as i64);
    grid.map_indexed(|i, _| {
        let (x, y) = ((i as i64) % w, (i as i64) / w);
        let mut v = f32::MIN;
        for oy in -1..=1 {
            for ox in -1..=1 {
                if (0..w).contains(&(x + ox)) && (0..h).contains(&(y + oy)) {
                    v = v.max(grid.get_clamped(x + ox, y + oy));
                }
            }
        }
        v
    })
}

/// Flow over `t`.
pub fn solve(t: &Grid, s: &Settings, monitor: &dyn Monitor) -> Result<Output> {
    let d = Drainage::new(t, s.detail_m);
    let (w, ht) = d.size();
    let [dx, dy] = d.spec.cell_size_m();
    let r = d.route();
    check(monitor)?;
    monitor.report(0.5);
    let (area, angle) = accumulate(&r, &r.filled, w, ht, dx, dy, s.d_inf);
    check(monitor)?;

    // Basins: every cell takes its outlet's (fixed, pseudo-random) value.
    let mut basin = vec![0usize; area.len()];
    for &i in &r.stack {
        let j = r.receiver[i];
        basin[i] = if j == i { i } else { basin[j] };
    }
    let flow = Grid {
        spec: d.spec,
        data: area
            .iter()
            .map(|&a| log_mask(a, FLOW_LO_M2, FLOW_HI_M2))
            .collect(),
    };
    // Streams are one drainage cell wide: widen them to about three,
    // keeping their brightness, so they resample cleanly.
    let flow = gaussian_blur(&dilate(&flow), 0.5 * d.spec.cell_size_m()[0]);
    Ok(Output {
        accumulation: d.to_output(t.spec, flow.data, true),
        direction: d.to_output(t.spec, angle.iter().map(|&a| (a / 360.0) as f32).collect(), false),
        basins: d.to_output(
            t.spec,
            basin
                .iter()
                .map(|&o| unit_hash(o as u64 ^ 0xba51_5eed) as f32)
                .collect(),
            false,
        ),
    })
}
