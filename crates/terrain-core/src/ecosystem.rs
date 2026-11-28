//! Bounded, deterministic point-state execution for future ecosystem nodes.
//!
//! A canonical PointSet is assembled from physical analysis tiles before any
//! state step. Local simulations use a complete multi-year halo; simulations
//! whose reach is too wide run once over the guarded world point state. The
//! result is returned atomically, so cancellation cannot expose partial years.

use std::collections::BTreeMap;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{CoreError, Result};
use crate::eval::EvalOptions;
use crate::graph::Graph;
use crate::grid::GridSpec;
use crate::node::{NodeRegistry, Value};
use crate::points::{PlantAttributes, Point, PointSet};
use crate::tiled::{Tile, evaluate_analysis_tiled, tiles};
use crate::world::World;

/// Maximum default state size: exact global fallback remains bounded.
pub const DEFAULT_MAX_PLANTS: usize = 2_000_000;
pub const DEFAULT_MAX_STATE_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_STATE_YEARS: u32 = 256;

/// A plant's stable identity and current transform. Later tickets add
/// attributes without changing the identity or species table semantics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlantState {
    pub id: u64,
    pub point: Point,
    pub attributes: Option<PlantAttributes>,
}

/// Canonical point state, sorted by plant ID with no duplicate identities.
#[derive(Clone, Debug, PartialEq)]
pub struct EcosystemState {
    pub spec: GridSpec,
    pub species: Vec<String>,
    pub plants: Vec<PlantState>,
}

impl EcosystemState {
    pub fn empty(spec: GridSpec) -> Self {
        Self {
            spec,
            species: Vec::new(),
            plants: Vec::new(),
        }
    }

    pub fn bytes(&self) -> usize {
        self.plants.capacity() * size_of::<PlantState>()
            + self.species.iter().map(|s| s.capacity()).sum::<usize>()
    }

    /// Convert the final state back to the existing point format.
    pub fn to_point_set(&self) -> PointSet {
        let mut out = PointSet {
            spec: self.spec,
            data: Vec::with_capacity(self.plants.len() * terrain_field::points::STRIDE),
            species_index: Vec::with_capacity(self.plants.len()),
            species: self.species.clone(),
            attributes: None,
        };
        for p in &self.plants {
            if let Some(attributes) = p.attributes {
                out.push_with_attributes(p.point, attributes)
                    .expect("valid ecosystem attributes");
            } else {
                out.push(p.point);
            }
        }
        out
    }
}

/// Limits apply to initial assembly, every intermediate year and the final
/// state. The byte estimate reserves room for input, output and tile copies.
#[derive(Clone, Copy, Debug)]
pub struct StateLimits {
    pub max_plants: usize,
    pub max_bytes: usize,
}

impl Default for StateLimits {
    fn default() -> Self {
        Self {
            max_plants: DEFAULT_MAX_PLANTS,
            max_bytes: DEFAULT_MAX_STATE_BYTES,
        }
    }
}

impl StateLimits {
    fn check(self, count: usize, species_bytes: usize) -> Result<()> {
        let estimated = count
            .checked_mul(size_of::<PlantState>() * 4)
            .and_then(|n| n.checked_add(species_bytes))
            .ok_or_else(|| CoreError::Project("ecosystem state size overflow".into()))?;
        if count > self.max_plants || estimated > self.max_bytes {
            return Err(CoreError::Project(format!(
                "ecosystem state needs {count} plants and approximately {estimated} bytes; limits are {} plants and {} bytes",
                self.max_plants, self.max_bytes
            )));
        }
        Ok(())
    }
}

/// Input to the reach derivation. Each synchronous year may read within
/// `interaction_reach_m` and move or seed within `dispersal_reach_m`.
#[derive(Clone, Copy, Debug)]
pub struct StateConfig {
    pub years: u32,
    pub initial_reach_m: f64,
    pub interaction_reach_m: f64,
    pub dispersal_reach_m: f64,
    pub tile_size: u32,
    pub limits: StateLimits,
}

/// Validated execution choice and complete influence radius.
#[derive(Clone, Copy, Debug)]
pub struct StatePlan {
    pub config: StateConfig,
    pub full: GridSpec,
    pub total_reach_m: f64,
    pub global_fallback: bool,
}

impl StatePlan {
    pub fn new(full: GridSpec, config: StateConfig) -> Result<Self> {
        let full = full.whole();
        if config.years > MAX_STATE_YEARS || !(2..=4097).contains(&config.tile_size) {
            return Err(CoreError::Project(
                "ecosystem years or tile size exceed the bounded limits".into(),
            ));
        }
        for reach in [
            config.initial_reach_m,
            config.interaction_reach_m,
            config.dispersal_reach_m,
        ] {
            if !reach.is_finite() || reach < 0.0 {
                return Err(CoreError::Project(
                    "ecosystem reach must be finite and nonnegative".into(),
                ));
            }
        }
        let total_reach_m = config.initial_reach_m
            + f64::from(config.years) * (config.interaction_reach_m + config.dispersal_reach_m);
        if !total_reach_m.is_finite() {
            return Err(CoreError::Project("ecosystem multi-year reach overflow".into()));
        }
        let world_side = full.extent_m[0].max(full.extent_m[1]);
        let cell = full.cell_size_m()[0].min(full.cell_size_m()[1]);
        let halo_cells = (total_reach_m / cell).ceil();
        let global_fallback =
            total_reach_m > 0.25 * world_side || halo_cells * 2.0 + f64::from(config.tile_size) > 4097.0;
        Ok(Self {
            config,
            full,
            total_reach_m,
            global_fallback,
        })
    }

    /// Hash every field that determines this state result, including canonical
    /// initial state and a caller-provided trait/solver fingerprint.
    pub fn cache_key(&self, initial: &EcosystemState, solver_fingerprint: u128) -> u128 {
        let mut state_hash = StateHash::new();
        for name in &initial.species {
            state_hash.add(&(name.len() as u64).to_le_bytes());
            state_hash.add(name.as_bytes());
        }
        for p in &initial.plants {
            for bits in [
                p.id,
                u64::from(p.point.x_m.to_bits()),
                u64::from(p.point.y_m.to_bits()),
                u64::from(p.point.z_m.to_bits()),
                u64::from(p.point.rotation_deg.to_bits()),
                u64::from(p.point.scale.to_bits()),
                u64::from(p.point.species),
            ] {
                state_hash.add(&bits.to_le_bytes());
            }
            hash_attributes(&mut state_hash, p.attributes);
        }
        crate::cache::key_of(&format!(
            "ecosystem-state-v1|{:?}|{}|{}|{}|{}|{}|{}|{solver_fingerprint:032x}|{:032x}",
            self.full,
            self.config.years,
            self.config.initial_reach_m,
            self.config.interaction_reach_m,
            self.config.dispersal_reach_m,
            self.config.tile_size,
            self.total_reach_m,
            state_hash.finish(),
        ))
    }
}

fn hash_attributes(hash: &mut StateHash, attributes: Option<PlantAttributes>) {
    let Some(attributes) = attributes else {
        hash.add(&[0]);
        return;
    };
    hash.add(&[1]);
    hash.add(&attributes.stable_id.to_le_bytes());
    for value in [
        attributes.age_yr,
        attributes.height_m,
        attributes.canopy_radius_m,
        attributes.health,
        attributes.wind_stiffness,
        attributes.size_factor,
    ] {
        hash.add(&[u8::from(value.is_some())]);
        if let Some(value) = value {
            hash.add(&value.to_bits().to_le_bytes());
        }
    }
}

/// Incremental fingerprint: hashing a large world state never allocates a
/// second serialized copy of every plant.
struct StateHash(u64, u64);

impl StateHash {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325, 0x243f_6a88_85a3_08d3)
    }

    fn add(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            self.1 = self.1.rotate_left(7) ^ u64::from(byte);
            self.1 = self.1.wrapping_mul(0x9e37_79b1_85eb_ca87);
        }
    }

    fn finish(self) -> u128 {
        ((self.0 as u128) << 64) | u128::from(self.1)
    }
}

/// A deterministic child identity from a parent, year and local birth slot.
pub fn child_id(parent: u64, year: u32, slot: u32) -> u64 {
    crate::seed::plant_child_id(parent, year, slot)
}

/// For state solvers to report work inside a year and stop promptly.
pub trait StateMonitor {
    fn is_cancelled(&self) -> bool;
    fn report(&self, fraction: f32);
}

/// One synchronous year. The solver must respect the declared interaction
/// and dispersal bounds, use `child_id` or another deterministic ID scheme for
/// births, and return a valid species index for every plant.
pub trait StateStep: Sync {
    fn advance(
        &self,
        year: u32,
        plants: &[PlantState],
        species: &[String],
        monitor: &dyn StateMonitor,
    ) -> Result<Vec<PlantState>>;
}

struct YearMonitor<'a> {
    cancel: Option<&'a AtomicBool>,
    progress: Option<&'a (dyn Fn(f32) + Sync)>,
    unit_year: usize,
    total_years: usize,
}

impl StateMonitor for YearMonitor<'_> {
    fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::Relaxed))
    }

    fn report(&self, fraction: f32) {
        if let Some(progress) = self.progress {
            progress(
                ((self.unit_year as f64 + f64::from(fraction.clamp(0.0, 1.0))) / self.total_years as f64)
                    as f32,
            );
        }
    }
}

fn validate(
    plants: &mut [PlantState],
    species_count: usize,
    limits: StateLimits,
    species_bytes: usize,
) -> Result<()> {
    limits.check(plants.len(), species_bytes)?;
    plants.sort_unstable_by_key(|p| p.id);
    for p in plants.iter() {
        if usize::from(p.point.species) >= species_count
            || ![
                p.point.x_m,
                p.point.y_m,
                p.point.z_m,
                p.point.rotation_deg,
                p.point.scale,
            ]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(CoreError::Project("ecosystem state has an invalid plant".into()));
        }
        if let Some(attributes) = p.attributes {
            attributes.validate()?;
            if attributes.stable_id != p.id {
                return Err(CoreError::Project(
                    "plant attribute ID differs from state ID".into(),
                ));
            }
        }
    }
    if plants.windows(2).any(|w| w[0].id == w[1].id) {
        return Err(CoreError::Project(
            "ecosystem state has duplicate plant IDs".into(),
        ));
    }
    Ok(())
}

/// Assemble canonical initial points streamed from owned physical tiles.
pub struct PointAssembler {
    spec: GridSpec,
    world_size_m: [f64; 2],
    limits: StateLimits,
    species: Vec<String>,
    species_lookup: BTreeMap<String, u16>,
    species_bytes: usize,
    plants: Vec<PlantState>,
}

impl PointAssembler {
    pub fn new(spec: GridSpec, world_size_m: [f64; 2], limits: StateLimits) -> Self {
        Self {
            spec: spec.whole(),
            world_size_m,
            limits,
            species: Vec::new(),
            species_lookup: BTreeMap::new(),
            species_bytes: 0,
            plants: Vec::new(),
        }
    }

    pub fn push(&mut self, tile: &Tile, points: &PointSet) -> Result<()> {
        points.validate()?;
        for (i, point) in points.iter().enumerate() {
            let (x, y) = (f64::from(point.x_m), f64::from(point.y_m));
            if !tile.owns(x, y)
                || !(0.0..=self.world_size_m[0]).contains(&x)
                || !(0.0..=self.world_size_m[1]).contains(&y)
            {
                continue;
            }
            let name = points
                .species
                .get(usize::from(point.species))
                .ok_or_else(|| CoreError::Project("point set has an invalid species index".into()))?;
            let index = match self.species_lookup.get(name) {
                Some(&index) => index,
                None => {
                    let index = u16::try_from(self.species.len())
                        .map_err(|_| CoreError::Project("too many ecosystem species".into()))?;
                    self.species_bytes += name.len();
                    self.species.push(name.clone());
                    self.species_lookup.insert(name.clone(), index);
                    index
                }
            };
            let mut point = point;
            point.species = index;
            let id = points.stable_id_at(i);
            self.plants.push(PlantState {
                id,
                point,
                attributes: points.attributes_at(i).copied(),
            });
            self.limits.check(self.plants.len(), self.species_bytes)?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<EcosystemState> {
        let mut ordered = self.species.clone();
        ordered.sort();
        let indices: BTreeMap<&str, u16> = ordered
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i as u16))
            .collect();
        for p in &mut self.plants {
            let name = &self.species[usize::from(p.point.species)];
            p.point.species = indices[name.as_str()];
        }
        self.plants.sort_unstable_by_key(|p| p.id);
        for pair in self.plants.windows(2) {
            if pair[0].id == pair[1].id && pair[0] != pair[1] {
                return Err(CoreError::Project("initial plant ID collision".into()));
            }
        }
        self.plants.dedup_by_key(|p| p.id);
        let species_bytes = ordered.iter().map(String::len).sum();
        validate(&mut self.plants, ordered.len(), self.limits, species_bytes)?;
        Ok(EcosystemState {
            spec: self.spec,
            species: ordered,
            plants: self.plants,
        })
    }
}

/// Evaluate a graph PointSet on the canonical physical grid and assemble an
/// exact, owned world point state. No preview image is resampled.
#[allow(clippy::too_many_arguments)]
pub fn collect_initial_points(
    graph: &Graph,
    registry: &NodeRegistry,
    world: &World,
    spacing_m: f64,
    node: &str,
    port: &str,
    tile_size: u32,
    limits: StateLimits,
    opts: &EvalOptions,
) -> Result<EcosystemState> {
    let spec = GridSpec::analysis_world(world, spacing_m)?;
    let mut accumulator = PointAssembler::new(spec, world.size_m, limits);
    evaluate_analysis_tiled(
        graph,
        registry,
        world,
        spacing_m,
        &[(node.into(), port.into())],
        tile_size,
        opts,
        &mut |tile, _, _, value: Value| {
            let points = value
                .points()
                .ok_or_else(|| CoreError::Project("ecosystem source must be a PointSet".into()))?;
            accumulator.push(tile, points)
        },
    )?;
    accumulator.finish()
}

/// Simulate synchronously and return a complete new state. No result is
/// exposed if a step fails, exceeds limits or is cancelled.
pub fn simulate_state(
    initial: &EcosystemState,
    plan: &StatePlan,
    step: &dyn StateStep,
    cancel: Option<&AtomicBool>,
    progress: Option<&(dyn Fn(f32) + Sync)>,
) -> Result<EcosystemState> {
    if initial.spec != plan.full {
        return Err(CoreError::Project(
            "ecosystem state and analysis grid differ".into(),
        ));
    }
    let species_bytes: usize = initial.species.iter().map(String::len).sum();
    plan.config.limits.check(initial.plants.len(), species_bytes)?;
    let tiles = tiles(plan.full, plan.config.tile_size);
    let work_units = if plan.global_fallback { 1 } else { tiles.len() };
    let years = plan.config.years.max(1) as usize;
    let total = work_units * years;
    let mut result = Vec::new();
    // Index once by x so every local tile visits only candidates in its
    // multi-year halo, rather than scanning the whole world for each tile.
    let mut by_x: Vec<&PlantState> = if plan.global_fallback {
        Vec::new()
    } else {
        initial.plants.iter().collect()
    };
    by_x.sort_unstable_by(|a, b| a.point.x_m.total_cmp(&b.point.x_m));

    let work_tiles = std::iter::once(None)
        .take(usize::from(plan.global_fallback))
        .chain(tiles.iter().map(Some))
        .take(work_units);
    for (unit, tile) in work_tiles.enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(CoreError::Cancelled);
        }
        let mut plants: Vec<PlantState> = match tile {
            None => initial.plants.clone(),
            Some(tile) => {
                let [x0, y0] = tile.core.origin_m;
                let [dx, dy] = tile.core.extent_m;
                let reach = plan.total_reach_m;
                let start = by_x.partition_point(|p| f64::from(p.point.x_m) < x0 - reach);
                let end = by_x.partition_point(|p| f64::from(p.point.x_m) <= x0 + dx + reach);
                by_x[start..end]
                    .iter()
                    .map(|p| **p)
                    .filter(|p| {
                        let y = f64::from(p.point.y_m);
                        y >= y0 - reach && y <= y0 + dy + reach
                    })
                    .collect()
            }
        };
        plan.config.limits.check(plants.len(), species_bytes)?;
        for year in 0..plan.config.years {
            let monitor = YearMonitor {
                cancel,
                progress,
                unit_year: unit * years + year as usize,
                total_years: total,
            };
            if monitor.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            monitor.report(0.0);
            plants = step.advance(year, &plants, &initial.species, &monitor)?;
            if monitor.is_cancelled() {
                return Err(CoreError::Cancelled);
            }
            validate(
                &mut plants,
                initial.species.len(),
                plan.config.limits,
                species_bytes,
            )?;
            monitor.report(1.0);
        }
        match tile {
            None => result = plants,
            Some(tile) => result.extend(
                plants
                    .into_iter()
                    .filter(|p| tile.owns(f64::from(p.point.x_m), f64::from(p.point.y_m))),
            ),
        }
        plan.config.limits.check(result.len(), species_bytes)?;
        if plan.config.years == 0
            && let Some(progress) = progress
        {
            progress((unit + 1) as f32 / work_units as f32);
        }
    }
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(CoreError::Cancelled);
    }
    validate(
        &mut result,
        initial.species.len(),
        plan.config.limits,
        species_bytes,
    )?;
    if let Some(progress) = progress {
        progress(1.0);
    }
    Ok(EcosystemState {
        spec: plan.full,
        species: initial.species.clone(),
        plants: result,
    })
}
