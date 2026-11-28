//! Deterministic annual individual-based authoring model. Resource, shade,
//! mortality and dispersal coefficients are explicit artistic estimates.
//! Conceptual reference: Deussen et al., SIGGRAPH 1998; see docs/growth-competition.md.
use crate::{Monitor, Result, check, invalid};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use terrain_field::points::{PlantAttributes, Point, PointSet};
use terrain_field::seed::mix64;
use terrain_field::{Grid, GridSpec};

pub const MAX_NEIGHBOUR_PAIRS: usize = 20_000_000;
pub const MAX_CANDIDATES: usize = 2_000_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Species {
    pub name: String,
    pub maximum_height_m: f32,
    pub canopy_radius_m: f32,
    pub lifespan_yr: f32,
    pub growth_rate_m_per_yr: f32,
    pub maturity_yr: f32,
    pub shade_tolerance: f32,
    pub drought_tolerance: f32,
    pub optimum_temperature_c: f32,
    pub temperature_tolerance_c: f32,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub estimated: bool,
}
impl Species {
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() || self.name.len() > 256 {
            return Err(invalid("species name must contain 1..256 bytes"));
        }
        if self.source.trim().is_empty() && !self.estimated {
            return Err(invalid(&format!(
                "species {} needs a source or estimated:true",
                self.name
            )));
        }
        for (key, v, max) in [
            ("maximum_height_m", self.maximum_height_m, 150.),
            ("canopy_radius_m", self.canopy_radius_m, 100.),
            ("lifespan_yr", self.lifespan_yr, 10000.),
            ("growth_rate_m_per_yr", self.growth_rate_m_per_yr, 100.),
            ("maturity_yr", self.maturity_yr, 10000.),
            ("temperature_tolerance_c", self.temperature_tolerance_c, 100.),
        ] {
            if !v.is_finite() || v <= 0. || v > max {
                return Err(invalid(&format!(
                    "species {}: {key} must be positive and <= {max}",
                    self.name
                )));
            }
        }
        for v in [self.shade_tolerance, self.drought_tolerance] {
            if !v.is_finite() || !(0. ..=1.).contains(&v) {
                return Err(invalid("species tolerance must be in 0..1"));
            }
        }
        if !self.optimum_temperature_c.is_finite() || !(-80. ..=60.).contains(&self.optimum_temperature_c) {
            return Err(invalid("species temperature optimum must be in -80..60 Celsius"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Environment<'a> {
    pub world_size_m: Option<[f64; 2]>,
    pub terrain: &'a Grid,
    pub temperature: Option<&'a Grid>,
    pub moisture: Option<&'a Grid>,
    pub light: Option<&'a Grid>,
    pub suitability: Option<&'a Grid>,
    pub growing_season: Option<&'a Grid>,
    pub exposure: Option<&'a Grid>,
    pub snow: Option<&'a Grid>,
    pub seed_area: Option<&'a Grid>,
    pub disturbance: Option<&'a Grid>,
    pub disturbance_year: Option<&'a Grid>,
    pub grazing: Option<&'a Grid>,
}
impl Environment<'_> {
    fn event_year(&self, x: f64, y: f64, fallback: u32) -> u32 {
        self.disturbance_year
            .map_or(fallback, |g| g.sample_nearest_m(x, y).round() as u32)
    }
    pub fn at(grid: Option<&Grid>, x: f64, y: f64, default: f32) -> f32 {
        grid.map_or(default, |g| g.sample_bilinear_m(x, y))
    }
    pub fn validate(&self) -> Result<()> {
        if self
            .world_size_m
            .is_some_and(|size| size.iter().any(|v| !v.is_finite() || *v <= 0.))
        {
            return Err(invalid("physical world bounds must be positive and finite"));
        }
        crate::check_terrain(self.terrain.spec, self.terrain)?;
        for grid in [
            self.temperature,
            self.moisture,
            self.light,
            self.suitability,
            self.growing_season,
            self.exposure,
            self.snow,
            self.seed_area,
            self.disturbance,
            self.disturbance_year,
            self.grazing,
        ]
        .into_iter()
        .flatten()
        {
            if grid.spec != self.terrain.spec || grid.data.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "ecosystem fields must be finite and share the canonical grid",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub self_thinning: bool,
    pub interaction_m: f64,
    pub seed_rain: f32,
    pub seed_spacing_m: f64,
    pub dispersal_m: f64,
    pub seeds_per_parent: u32,
    pub wind_to_deg: f32,
    pub wind_strength: f32,
    pub treeline: bool,
    pub minimum_gdd: f32,
    pub exposure_strength: f32,
    pub snow_strength: f32,
    pub event_year: u32,
    pub grazing_start: u32,
    pub grazing_duration: u32,
    pub grazing_selectivity: f32,
    pub max_plants: usize,
    pub initialize_legacy: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            self_thinning: true,
            interaction_m: 20.,
            seed_rain: 0.,
            seed_spacing_m: 100.,
            dispersal_m: 50.,
            seeds_per_parent: 0,
            wind_to_deg: 90.,
            wind_strength: 0.,
            treeline: false,
            minimum_gdd: 300.,
            exposure_strength: 0.5,
            snow_strength: 0.5,
            event_year: 0,
            grazing_start: 0,
            grazing_duration: 0,
            grazing_selectivity: 1.,
            max_plants: 250_000,
            initialize_legacy: true,
        }
    }
}
impl Settings {
    pub fn validate(&self) -> Result<()> {
        for v in [self.interaction_m, self.seed_spacing_m, self.dispersal_m] {
            if !v.is_finite() || v < 0. {
                return Err(invalid("ecosystem distances must be finite and nonnegative"));
            }
        }
        if self.interaction_m > 200.
            || self.seed_spacing_m < 1.
            || self.dispersal_m > 10_000.
            || self.seeds_per_parent > 16
            || self.max_plants > 2_000_000
        {
            return Err(invalid("ecosystem settings exceed work limits"));
        }
        for v in [
            self.seed_rain,
            self.wind_strength,
            self.exposure_strength,
            self.snow_strength,
            self.grazing_selectivity,
        ] {
            if !v.is_finite() || !(0. ..=1.).contains(&v) {
                return Err(invalid("ecosystem strengths must be in 0..1"));
            }
        }
        if !self.wind_to_deg.is_finite() || !self.minimum_gdd.is_finite() || self.minimum_gdd <= 0. {
            return Err(invalid("invalid ecosystem wind or growing-season threshold"));
        }
        Ok(())
    }
}

pub fn random(key: u64) -> f32 {
    ((mix64(key) >> 40) as f32) / (1u32 << 24) as f32
}
pub fn child_id(parent: u64, year: u32, slot: u32) -> u64 {
    terrain_field::seed::plant_child_id(parent, year, slot)
}

fn attributes(points: &PointSet, i: usize, species: &Species, s: &Settings) -> Result<PlantAttributes> {
    let old = points.attributes_at(i).copied();
    if old.is_none() && !s.initialize_legacy {
        return Err(invalid(
            "legacy plants need Initialize legacy points enabled before simulation",
        ));
    }
    let id = points.stable_id_at(i);
    let mut a = old.unwrap_or(PlantAttributes {
        stable_id: id,
        ..Default::default()
    });
    a.age_yr = Some(a.age_yr.unwrap_or(0.));
    a.height_m = Some(a.height_m.unwrap_or(species.maximum_height_m.min(0.1)));
    a.canopy_radius_m = Some(a.canopy_radius_m.unwrap_or(species.canopy_radius_m.min(0.05)));
    a.health = Some(a.health.unwrap_or(1.));
    a.validate().map_err(|e| invalid(&e.to_string()))?;
    Ok(a)
}

pub fn initialize(points: &PointSet, species: &[Species], s: &Settings) -> Result<PointSet> {
    points.validate().map_err(|e| invalid(&e.to_string()))?;
    s.validate()?;
    for sp in species {
        sp.validate()?;
    }
    let map: BTreeMap<_, _> = species.iter().map(|sp| (sp.name.as_str(), sp)).collect();
    if map.len() != species.len() {
        return Err(invalid("duplicate simulation species name"));
    }
    let mut out = PointSet::new(points.spec, "");
    out.species = points.species.clone();
    if points.len() > s.max_plants {
        return Err(invalid("initial plant count exceeds the simulation limit"));
    }
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_unstable_by_key(|&i| points.stable_id_at(i));
    for i in order {
        let sp = map.get(points.species_of(i)).ok_or_else(|| {
            invalid(&format!(
                "missing simulation traits for species '{}'",
                points.species_of(i)
            ))
        })?;
        out.push_with_attributes(points.get(i), attributes(points, i, sp, s)?)
            .map_err(|e| invalid(&e.to_string()))?;
    }
    if (1..out.len()).any(|i| out.stable_id_at(i - 1) == out.stable_id_at(i)) {
        return Err(invalid("duplicate initial plant identity"));
    }
    Ok(out)
}

/// Shared optical attenuation for growth and downstream ground-light maps.
pub fn crown_light(overlap: f32) -> f32 {
    libm::expf(-2. * overlap.max(0.))
}

fn habitat(env: &Environment, x: f64, y: f64, sp: &Species, s: &Settings) -> f32 {
    let at = |g, d| Environment::at(g, x, y, d);
    let temp = at(env.temperature, sp.optimum_temperature_c);
    let t = libm::expf(-0.5 * ((temp - sp.optimum_temperature_c) / sp.temperature_tolerance_c).powi(2));
    let water = at(env.moisture, 1.).clamp(0., 1.);
    let water = water + (1. - water) * sp.drought_tolerance;
    let mut value = t * water * at(env.suitability, 1.).clamp(0., 1.);
    if s.treeline {
        // GDD threshold is an editable authoring estimate, not the 6.7°C
        // root-zone seasonal mean from Körner & Paulsen (2004).
        value *= (at(env.growing_season, s.minimum_gdd * 2.) / s.minimum_gdd).clamp(0., 1.);
        value *= 1. - s.exposure_strength * at(env.exposure, 0.).clamp(0., 1.);
        value *= 1. - s.snow_strength * at(env.snow, 0.).clamp(0., 1.);
    }
    value.clamp(0., 1.)
}

/// One synchronous year, with bounded spatial-index queries and ID-ordered
/// conflict resolution. Survivors never move; only new recruits are dispersed.
pub fn advance(
    points: &PointSet,
    species: &[Species],
    env: &Environment,
    s: &Settings,
    year: u32,
    seed: u64,
    monitor: &dyn Monitor,
) -> Result<PointSet> {
    advance_observed(points, species, env, s, year, seed, monitor, &|_, _, _| {})
}

#[derive(Clone, Copy, Debug)]
pub enum RecruitmentEvent {
    Arrival,
    Unsuitable,
    Crowded,
    Established,
}

#[allow(clippy::too_many_arguments)]
pub fn advance_observed(
    points: &PointSet,
    species: &[Species],
    env: &Environment,
    s: &Settings,
    year: u32,
    seed: u64,
    monitor: &dyn Monitor,
    observe: &(dyn Fn(f64, f64, RecruitmentEvent) + Sync),
) -> Result<PointSet> {
    check(monitor)?;
    s.validate()?;
    env.validate()?;
    let points = initialize(points, species, s)?;
    let by_name: BTreeMap<_, _> = species.iter().map(|sp| (sp.name.as_str(), sp)).collect();
    let matched: Vec<_> = points
        .species
        .iter()
        .map(|name| {
            by_name
                .get(name.as_str())
                .copied()
                .ok_or_else(|| invalid(&format!("missing traits for {name}")))
        })
        .collect::<Result<_>>()?;
    let bin_size = s.interaction_m.max(0.01);
    let cell = |p: Point| {
        (
            (f64::from(p.x_m) / bin_size).floor() as i64,
            (f64::from(p.y_m) / bin_size).floor() as i64,
        )
    };
    let mut bins: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (i, p) in points.iter().enumerate() {
        bins.entry(cell(p)).or_default().push(i);
    }
    let mut output = PointSet::new(points.spec, "");
    output.species = points.species.clone();
    let mut pairs = 0usize;
    for (i, p) in points.iter().enumerate() {
        if i % 128 == 0 {
            check(monitor)?;
            monitor.report(0.6 * i as f32 / points.len().max(1) as f32);
        }
        let sp = matched[usize::from(p.species)];
        let mut a = *points.attributes_at(i).expect("initialized");
        let (x, y) = (f64::from(p.x_m), f64::from(p.y_m));
        let (bx, by) = cell(p);
        let mut shade = 0.;
        let mut roots = 0.;
        let mut overtopped_cohort = false;
        if s.interaction_m > 0. {
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(indices) = bins.get(&(bx + dx, by + dy)) {
                        for &j in indices {
                            if i == j {
                                continue;
                            }
                            pairs += 1;
                            if pairs > MAX_NEIGHBOUR_PAIRS {
                                return Err(invalid(
                                    "ecosystem neighbour-pair work limit exceeded; reduce density/radius",
                                ));
                            }
                            if pairs.is_multiple_of(4096) {
                                check(monitor)?;
                            }
                            let q = points.get(j);
                            let b = points.attributes_at(j).expect("initialized");
                            let dist =
                                ((x - f64::from(q.x_m)).powi(2) + (y - f64::from(q.y_m)).powi(2)).sqrt();
                            if dist > s.interaction_m {
                                continue;
                            }
                            // Synchronous local Matérn-like exclusion within
                            // an even-aged conspecific cohort. All decisions
                            // read the old state, so no greedy priority chain
                            // can extend the declared interaction radius.
                            if s.self_thinning
                                && p.species == q.species
                                && (a.age_yr.unwrap() - b.age_yr.unwrap()).abs() <= 1.
                                && dist < f64::from(a.canopy_radius_m.unwrap() + b.canopy_radius_m.unwrap())
                                && (b.height_m > a.height_m
                                    || b.height_m == a.height_m && b.stable_id < a.stable_id)
                            {
                                overtopped_cohort = true;
                            }
                            let radius = f64::from(b.canopy_radius_m.unwrap());
                            if dist < radius
                                && (b.height_m > a.height_m
                                    || b.height_m == a.height_m && b.stable_id < a.stable_id)
                            {
                                shade += (1. - dist / radius.max(0.001)) as f32;
                            }
                            let reach = f64::from(a.canopy_radius_m.unwrap() + b.canopy_radius_m.unwrap())
                                .min(s.interaction_m);
                            if dist < reach {
                                roots += (1. - dist / reach.max(0.001)) as f32;
                            }
                        }
                    }
                }
            }
        }
        let external_light = Environment::at(env.light, x, y, 1.).clamp(0., 1.);
        let light = (crown_light(shade) * external_light).clamp(0., 1.);
        let usable_light = light + (1. - light) * sp.shade_tolerance * 0.9;
        let resource = habitat(env, x, y, sp, s) * usable_light / (1. + roots * 0.25);
        let mut health = (a.health.unwrap() + 0.2 * (resource - a.health.unwrap())).clamp(0., 1.);
        if year == env.event_year(x, y, s.event_year) {
            health *= 1. - Environment::at(env.disturbance, x, y, 0.).clamp(0., 1.);
        }
        if year >= s.grazing_start && year < s.grazing_start.saturating_add(s.grazing_duration) {
            let pressure = Environment::at(env.grazing, x, y, 0.).clamp(0., 1.);
            let browsing = (1. - a.height_m.unwrap() / sp.maximum_height_m).clamp(0., 1.);
            health *= 1. - pressure * ((1. - s.grazing_selectivity) + s.grazing_selectivity * browsing);
        }
        let age = a.age_yr.unwrap() + 1.;
        let mortality = ((1. - usable_light) * 0.06 + roots / (1. + roots) * 0.025) * (1. - health);
        if overtopped_cohort
            || health <= 0.02
            || age >= sp.lifespan_yr
            || random(seed ^ a.stable_id ^ u64::from(year) << 32) < mortality
        {
            continue;
        }
        let limit = sp.maximum_height_m
            * if s.treeline {
                habitat(env, x, y, sp, s).sqrt().max(0.02)
            } else {
                1.
            };
        let height = (a.height_m.unwrap()
            + sp.growth_rate_m_per_yr
                * resource
                * health
                * (1. - a.height_m.unwrap() / limit.max(0.01)).max(0.))
        .min(limit);
        a.age_yr = Some(age);
        a.height_m = Some(height);
        a.canopy_radius_m = Some(sp.canopy_radius_m * (height / sp.maximum_height_m).clamp(0., 1.));
        a.health = Some(health);
        output
            .push_with_attributes(p, a)
            .map_err(|e| invalid(&e.to_string()))?;
    }
    let mut candidates = Vec::new();
    if s.seeds_per_parent > 0 && s.dispersal_m > 0. {
        for (i, p) in points.iter().enumerate() {
            if i % 128 == 0 {
                check(monitor)?;
            }
            let sp = matched[usize::from(p.species)];
            let a = points.attributes_at(i).unwrap();
            if a.age_yr.unwrap() < sp.maturity_yr || a.health.unwrap() < 0.3 {
                continue;
            }
            for slot in 0..s.seeds_per_parent {
                let id = child_id(a.stable_id, year, slot);
                let distance = s.dispersal_m * f64::from(random(id).sqrt());
                let angle = f64::from(random(id ^ 1)) * std::f64::consts::TAU;
                let wind = f64::from(s.wind_to_deg).to_radians();
                let (dx, dy) = (
                    libm::cos(angle) * (1. - f64::from(s.wind_strength))
                        + libm::sin(wind) * f64::from(s.wind_strength),
                    libm::sin(angle) * (1. - f64::from(s.wind_strength))
                        + libm::cos(wind) * f64::from(s.wind_strength),
                );
                let norm = (dx * dx + dy * dy).sqrt().max(1.);
                candidates.push((
                    id,
                    p.species,
                    x64(p.x_m) + distance * dx / norm,
                    x64(p.y_m) + distance * dy / norm,
                ));
                if candidates.len() > MAX_CANDIDATES {
                    return Err(invalid("seed candidate work limit exceeded"));
                }
            }
        }
    }
    if s.seed_rain > 0. && !points.species.is_empty() {
        let g = env.terrain.spec.whole();
        let nx = (g.extent_m[0] / s.seed_spacing_m).ceil() as usize;
        let ny = (g.extent_m[1] / s.seed_spacing_m).ceil() as usize;
        if nx.checked_mul(ny).is_none_or(|n| n > MAX_CANDIDATES) {
            return Err(invalid("ambient seed grid exceeds candidate limit"));
        }
        for y in 0..ny {
            check(monitor)?;
            for x in 0..nx {
                let id =
                    mix64(seed ^ (x as u64).wrapping_mul(0x9e3779b9) ^ (y as u64) << 32 ^ u64::from(year));
                if random(id) > s.seed_rain {
                    continue;
                }
                let species = (mix64(id ^ 2) % points.species.len() as u64) as u16;
                candidates.push((
                    id,
                    species,
                    g.origin_m[0] + (x as f64 + f64::from(random(id ^ 3))) * s.seed_spacing_m,
                    g.origin_m[1] + (y as f64 + f64::from(random(id ^ 4))) * s.seed_spacing_m,
                ));
            }
        }
    }
    candidates.sort_unstable_by_key(|c| c.0);
    let mut domain = env.terrain.spec.whole();
    if let Some(size) = env.world_size_m {
        domain.extent_m = size;
    }
    let mut occupied: BTreeMap<(i64, i64), Vec<(f64, f64)>> = BTreeMap::new();
    let collision_cell = 1.;
    for p in output.iter() {
        occupied
            .entry((
                (f64::from(p.x_m) / collision_cell).floor() as i64,
                (f64::from(p.y_m) / collision_cell).floor() as i64,
            ))
            .or_default()
            .push((f64::from(p.x_m), f64::from(p.y_m)));
    }
    for (n, (id, index, x, y)) in candidates.into_iter().enumerate() {
        if n % 128 == 0 {
            check(monitor)?;
            monitor.report(0.6 + 0.4 * n as f32 / MAX_CANDIDATES as f32);
        }
        if x < domain.origin_m[0]
            || y < domain.origin_m[1]
            || x > domain.origin_m[0] + domain.extent_m[0]
            || y > domain.origin_m[1] + domain.extent_m[1]
        {
            continue;
        }
        observe(x, y, RecruitmentEvent::Arrival);
        let sp = matched[usize::from(index)];
        let mut suitable = habitat(env, x, y, sp, s) * Environment::at(env.seed_area, x, y, 1.).clamp(0., 1.);
        if year == env.event_year(x, y, s.event_year) {
            suitable *= 1. - Environment::at(env.disturbance, x, y, 0.).clamp(0., 1.);
        }
        if random(id ^ 5) >= suitable {
            observe(x, y, RecruitmentEvent::Unsuitable);
            continue;
        }
        let key = (
            (x / collision_cell).floor() as i64,
            (y / collision_cell).floor() as i64,
        );
        let mut crowded = false;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if occupied.get(&(key.0 + dx, key.1 + dy)).is_some_and(|ps| {
                    ps.iter()
                        .any(|(px, py)| (x - px).powi(2) + (y - py).powi(2) < 0.25)
                }) {
                    crowded = true;
                }
            }
        }
        if crowded {
            observe(x, y, RecruitmentEvent::Crowded);
            continue;
        }
        if output.len() >= s.max_plants {
            return Err(invalid(
                "recruitment exceeds plant limit; reduce seeds or density",
            ));
        }
        let p = Point {
            x_m: x as f32,
            y_m: y as f32,
            z_m: env.terrain.sample_bilinear_m(x, y),
            rotation_deg: 360. * random(id ^ 6),
            scale: 1.,
            species: index,
        };
        let a = PlantAttributes {
            stable_id: id,
            age_yr: Some(0.),
            height_m: Some(sp.maximum_height_m.min(0.1)),
            canopy_radius_m: Some(sp.canopy_radius_m.min(0.05)),
            health: Some(suitable),
            ..Default::default()
        };
        output
            .push_with_attributes(p, a)
            .map_err(|e| invalid(&e.to_string()))?;
        occupied.entry(key).or_default().push((x, y));
        observe(x, y, RecruitmentEvent::Established);
    }
    let mut sorted = PointSet::new(points.spec, "");
    sorted.species = output.species.clone();
    let mut order: Vec<_> = (0..output.len()).collect();
    order.sort_unstable_by_key(|&i| output.stable_id_at(i));
    for i in order {
        sorted
            .push_with_attributes(output.get(i), *output.attributes_at(i).unwrap())
            .map_err(|e| invalid(&e.to_string()))?;
    }
    if (1..sorted.len()).any(|i| sorted.stable_id_at(i - 1) == sorted.stable_id_at(i)) {
        return Err(invalid("recruitment identity collision"));
    }
    check(monitor)?;
    monitor.report(1.);
    Ok(sorted)
}
fn x64(v: f32) -> f64 {
    f64::from(v)
}

/// Canopy rasters use the same crown optical attenuation as competition.
pub struct Canopy {
    pub cover: Grid,
    pub height: Grid,
    pub light: Grid,
    pub age: Grid,
}
pub fn canopy(points: &PointSet, spec: GridSpec, max_radius: f64, monitor: &dyn Monitor) -> Result<Canopy> {
    points.validate().map_err(|e| invalid(&e.to_string()))?;
    if !max_radius.is_finite() || !(0. ..=100.).contains(&max_radius) || spec.len() > 4_000_000 {
        return Err(invalid("canopy grid or radius exceeds limits"));
    }
    let mut cover = Grid::filled(spec, 0.);
    let mut height = Grid::filled(spec, 0.);
    let mut age = Grid::filled(spec, 0.);
    let mut ties = vec![u64::MAX; spec.len()];
    let mut work = 0usize;
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_unstable_by_key(|&i| points.stable_id_at(i));
    for (n, i) in order.into_iter().enumerate() {
        if n % 128 == 0 {
            check(monitor)?;
            monitor.report(n as f32 / points.len().max(1) as f32);
        }
        let p = points.get(i);
        let Some(a) = points.attributes_at(i) else {
            continue;
        };
        let Some(radius) = a.canopy_radius_m else {
            continue;
        };
        let Some(h) = a.height_m else {
            continue;
        };
        if f64::from(radius) > max_radius {
            return Err(invalid("plant crown exceeds declared canopy reach"));
        }
        if radius <= 0. {
            continue;
        }
        let (x, y) = (f64::from(p.x_m), f64::from(p.y_m));
        let r = f64::from(radius);
        let x0 = (spec.column_at(x - r).floor() as i64).max(0);
        let x1 = (spec.column_at(x + r).ceil() as i64).min(i64::from(spec.width) - 1);
        let y0 = (spec.row_at(y - r).floor() as i64).max(0);
        let y1 = (spec.row_at(y + r).ceil() as i64).min(i64::from(spec.height) - 1);
        for row in y0..=y1 {
            check(monitor)?;
            for col in x0..=x1 {
                work += 1;
                if work > 50_000_000 {
                    return Err(invalid("canopy footprint work limit exceeded"));
                }
                let d = ((spec.x_m(col as u32) - x).powi(2) + (spec.y_m(row as u32) - y).powi(2)).sqrt();
                if d > r {
                    continue;
                }
                let idx = row as usize * spec.width as usize + col as usize;
                cover.data[idx] += (1. - d / r) as f32;
                if h > height.data[idx] || h == height.data[idx] && a.stable_id < ties[idx] {
                    height.data[idx] = h;
                    ties[idx] = a.stable_id;
                    let years = a.age_yr.unwrap_or(0.);
                    age.data[idx] = if years < 5. {
                        1.
                    } else if years < 20. {
                        2.
                    } else if years < 80. {
                        3.
                    } else {
                        4.
                    };
                }
            }
        }
    }
    let light = cover.map(crown_light);
    let cover = light.map(|l| 1. - l);
    check(monitor)?;
    monitor.report(1.);
    Ok(Canopy {
        cover,
        height,
        light,
        age,
    })
}
