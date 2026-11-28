//! Lakes: every depression filled with water up to where it would spill
//! (Priority-Flood), found on the drainage grid and drawn at full resolution.

use rayon::prelude::*;
use terrain_field::{Grid, GridSpec};

use crate::common::waterline_band;
use crate::hydrology::drainage::{Drainage, sample_nearest_m};
use crate::hydrology::routing::{D8, fill_depressions};
use crate::{Monitor, Result, check};

/// Settings, as on the Lakes node.
pub struct Settings {
    /// Hollows shallower than this at their deepest point stay dry.
    pub min_depth_m: f64,
    /// Lakes smaller than this stay dry.
    pub min_area_m2: f64,
    /// Share of each lake's depth filled with sediment, 0..1.
    pub infill: f64,
    /// Width of the Shore mask on each side of the waterline.
    pub shore_width_m: f64,
}

/// Lake beds, surfaces and masks.
pub struct Output {
    /// Lake beds (flattened by sediment), the terrain elsewhere.
    pub height: Grid,
    /// Lake level, the ground elsewhere.
    pub water_surface: Grid,
    pub lakes: Grid,
    pub shore: Grid,
}

/// One lake on the drainage grid.
pub(crate) struct Lake {
    level: f64,
    depth: f64,
}

/// Lakes on the drainage grid: the lake id of every cell (or `usize::MAX`),
/// grown by one cell so the waterline can be found at full resolution.
fn find_lakes(
    heights: &[f64],
    filled: &[f64],
    w: usize,
    ht: usize,
    cell_area: f64,
    min_depth: f64,
    min_area: f64,
) -> (Vec<usize>, Vec<Lake>) {
    const NONE: usize = usize::MAX;
    let n = heights.len();
    let flooded = |i: usize| filled[i] > heights[i];
    let mut id = vec![NONE; n];
    let mut lakes = Vec::new();
    let mut queue = Vec::new();
    // Connected flooded cells at the same level form one lake (8-neighbour),
    // found in index order so ids are deterministic.
    for start in 0..n {
        if id[start] != NONE || !flooded(start) {
            continue;
        }
        let this = lakes.len();
        let level = filled[start];
        let (mut count, mut depth) = (0usize, 0.0f64);
        id[start] = this;
        queue.push(start);
        while let Some(c) = queue.pop() {
            count += 1;
            depth = depth.max(level - heights[c]);
            let (cx, cy) = ((c % w) as i64, (c / w) as i64);
            for (ox, oy) in D8 {
                let (x, y) = (cx + ox, cy + oy);
                if x < 0 || y < 0 || x >= w as i64 || y >= ht as i64 {
                    continue;
                }
                let j = y as usize * w + x as usize;
                if id[j] == NONE && flooded(j) && filled[j] == level {
                    id[j] = this;
                    queue.push(j);
                }
            }
        }
        lakes.push(Lake { level, depth });
        if depth < min_depth || count as f64 * cell_area < min_area {
            lakes[this].depth = -1.0; // Too small: dropped below.
        }
    }
    for v in id.iter_mut() {
        if *v != NONE && lakes[*v].depth < 0.0 {
            *v = NONE;
        }
    }
    // Grow by one cell (towards the higher lake where two meet).
    let grown: Vec<usize> = (0..n)
        .into_par_iter()
        .map(|i| {
            if id[i] != NONE {
                return id[i];
            }
            let (cx, cy) = ((i % w) as i64, (i / w) as i64);
            let mut best = NONE;
            for (ox, oy) in D8 {
                let (x, y) = (cx + ox, cy + oy);
                if x < 0 || y < 0 || x >= w as i64 || y >= ht as i64 {
                    continue;
                }
                let j = id[y as usize * w + x as usize];
                if j != NONE && (best == NONE || lakes[j].level > lakes[best].level) {
                    best = j;
                }
            }
            best
        })
        .collect();
    (grown, lakes)
}

/// Where the lakes are, from the drainage grid.
pub struct Plan {
    /// Lake id of each drainage cell (-1: none).
    id_grid: Grid,
    lakes: Vec<Lake>,
}

/// Find the lakes of `d`.
pub fn plan(d: &Drainage, s: &Settings, monitor: &dyn Monitor) -> Result<Plan> {
    let (w, ht) = d.size();
    let [dx, dy] = d.spec.cell_size_m();
    let filled = fill_depressions(&d.heights, w, ht);
    check(monitor)?;
    monitor.report(0.5);
    let (ids, lakes) = find_lakes(&d.heights, &filled, w, ht, dx * dy, s.min_depth_m, s.min_area_m2);
    check(monitor)?;
    Ok(Plan {
        id_grid: Grid {
            spec: d.spec,
            data: ids
                .iter()
                .map(|&i| if i == usize::MAX { -1.0 } else { i as f32 })
                .collect(),
        },
        lakes,
    })
}

/// Lake beds, surfaces and masks over `spec` (terrain `t`).
pub fn draw(spec: GridSpec, t: &Grid, plan: &Plan, s: &Settings) -> Output {
    let (id_grid, lakes) = (&plan.id_grid, &plan.lakes);
    // Lake id at full resolution: nearest drainage cell.
    let infill = s.infill;
    let n = spec.len();
    let mut bed = vec![0.0f32; n];
    let mut surface = vec![0.0f32; n];
    let mut water = vec![false; n];
    let mut lake_mask = vec![0.0f32; n];
    let rows = bed
        .par_chunks_mut(spec.width as usize)
        .zip(surface.par_chunks_mut(spec.width as usize))
        .zip(water.par_chunks_mut(spec.width as usize))
        .zip(lake_mask.par_chunks_mut(spec.width as usize));
    rows.enumerate().for_each(|(j, (((bed, surface), water), mask))| {
        let y = spec.y_m(j as u32);
        for i in 0..bed.len() {
            let h = t.data[j * spec.width as usize + i] as f64;
            let x = spec.x_m(i as u32);
            let id = sample_nearest_m(id_grid, x, y);
            let (mut b, mut s, mut m) = (h, h, 0.0);
            if id >= 0.0 {
                let lake = &lakes[id as usize];
                if lake.level > h {
                    b = h.max(lake.level - (1.0 - infill) * lake.depth);
                    s = lake.level;
                    // Soft only over the last 10 cm, so shallow edges stay water.
                    m = ((lake.level - h) / 0.1).min(1.0);
                }
            }
            bed[i] = b as f32;
            surface[i] = s as f32;
            water[i] = m >= 0.5;
            mask[i] = m as f32;
        }
    });
    let shore = waterline_band(spec, &water, s.shore_width_m);
    Output {
        height: Grid { spec, data: bed },
        water_surface: Grid { spec, data: surface },
        lakes: Grid {
            spec,
            data: lake_mask,
        },
        shore,
    }
}
