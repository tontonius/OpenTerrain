//! Cause-based disturbance masks. The bounded cellular transport model and
//! numerical coefficients are artistic estimates, not hazard forecasts.
use crate::growth::random;
use crate::{Monitor, Result, check, invalid};
use terrain_field::seed::mix64;
use terrain_field::{Grid, GridSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    Fire,
    Flood,
    Avalanche,
    Landslide,
    Grazing,
}
pub struct Inputs<'a> {
    pub terrain: &'a Grid,
    pub trigger: Option<&'a Grid>,
    pub fuel: Option<&'a Grid>,
    pub moisture: Option<&'a Grid>,
    pub snow: Option<&'a Grid>,
    pub depth: Option<&'a Grid>,
    pub allowed: Option<&'a Grid>,
}
pub struct Settings {
    pub cause: Cause,
    pub steps: u32,
    pub runout_m: f64,
    pub strength: f32,
    pub wind_to_deg: f32,
    pub wind_strength: f32,
    pub slope_threshold_deg: f32,
    pub duration: f32,
    pub event_year: u32,
    pub observation_year: u32,
}
pub struct Output {
    pub severity: Grid,
    pub event_year: Grid,
    pub time_since: Grid,
}

pub fn solve(input: &Inputs, s: &Settings, seed: u64, monitor: &dyn Monitor) -> Result<Output> {
    let spec = input.terrain.spec;
    crate::check_terrain(spec, input.terrain)?;
    if spec.len() > 1_000_000
        || s.steps > 256
        || u64::from(s.steps) * spec.len() as u64 > 30_000_000
        || !s.runout_m.is_finite()
        || !(0. ..=10000.).contains(&s.runout_m)
    {
        return Err(invalid(
            "disturbance grid, duration or runout exceeds work limits",
        ));
    }
    for v in [s.strength, s.wind_strength] {
        if !v.is_finite() || !(0. ..=1.).contains(&v) {
            return Err(invalid("disturbance strength must be in 0..1"));
        }
    }
    if !s.duration.is_finite()
        || !(0. ..=1000.).contains(&s.duration)
        || !s.wind_to_deg.is_finite()
        || !s.slope_threshold_deg.is_finite()
    {
        return Err(invalid("invalid disturbance duration, slope or wind"));
    }
    for g in [
        input.trigger,
        input.fuel,
        input.moisture,
        input.snow,
        input.depth,
        input.allowed,
    ]
    .into_iter()
    .flatten()
    {
        if g.spec != spec || g.data.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "disturbance fields must be finite on the same canonical grid",
            ));
        }
    }
    let mut severity = Grid::filled(spec, 0.);
    let mut travelled = vec![f64::INFINITY; spec.len()];
    let at = |g: Option<&Grid>, i: usize, default: f32| g.map_or(default, |g| g.data[i]);
    let permitted = |i| at(input.allowed, i, 1.).clamp(0., 1.);
    let flammable = |i| {
        let moisture = at(input.moisture, i, 0.).clamp(0., 1.);
        if moisture >= 0.8 {
            0.
        } else {
            at(input.fuel, i, 0.).clamp(0., 1.) * (1. - moisture)
        }
    };
    for (i, v) in severity.data.iter_mut().enumerate() {
        if i % 4096 == 0 {
            check(monitor)?;
        }
        let trigger = at(input.trigger, i, 0.).clamp(0., 1.);
        *v = s.strength
            * permitted(i)
            * match s.cause {
                Cause::Fire => trigger * flammable(i),
                Cause::Flood => {
                    let depth = at(input.depth, i, 0.).max(0.);
                    (depth / (depth + 1.)) * (s.duration / 24.).clamp(0., 1.)
                }
                Cause::Avalanche => trigger * at(input.snow, i, 0.).clamp(0., 1.),
                Cause::Landslide => {
                    let x = (i % spec.width as usize) as i64;
                    let y = (i / spec.width as usize) as i64;
                    let cell = spec.cell_size_m();
                    let dx = (input.terrain.get_clamped(x + 1, y) - input.terrain.get_clamped(x - 1, y))
                        / (2. * cell[0] as f32);
                    let dy = (input.terrain.get_clamped(x, y + 1) - input.terrain.get_clamped(x, y - 1))
                        / (2. * cell[1] as f32);
                    let slope = libm::atanf((dx * dx + dy * dy).sqrt()).to_degrees();
                    if slope >= s.slope_threshold_deg {
                        trigger * at(input.moisture, i, 0.).clamp(0., 1.)
                    } else {
                        0.
                    }
                }
                Cause::Grazing => trigger * (s.duration / 24.).clamp(0., 1.),
            };
        if *v > 0. {
            travelled[i] = 0.;
        }
    }
    let transport = matches!(s.cause, Cause::Fire | Cause::Avalanche | Cause::Landslide);
    if transport {
        for step in 0..s.steps {
            check(monitor)?;
            let mut next = severity.data.clone();
            let mut next_distance = travelled.clone();
            let mut changed = false;
            for y in 0..spec.height {
                check(monitor)?;
                for x in 0..spec.width {
                    let i = y as usize * spec.width as usize + x as usize;
                    if permitted(i) <= 0. {
                        continue;
                    }
                    for (dx, dy) in [
                        (-1, -1),
                        (0, -1),
                        (1, -1),
                        (-1, 0),
                        (1, 0),
                        (-1, 1),
                        (0, 1),
                        (1, 1),
                    ] {
                        let px = i64::from(x) + dx;
                        let py = i64::from(y) + dy;
                        if px < 0 || py < 0 || px >= i64::from(spec.width) || py >= i64::from(spec.height) {
                            continue;
                        }
                        let j = py as usize * spec.width as usize + px as usize;
                        if severity.data[j] <= 0.01 {
                            continue;
                        }
                        let distance = edge_distance(spec, dx, dy);
                        let path = travelled[j] + distance;
                        if path > s.runout_m {
                            continue;
                        }
                        let slope = (input.terrain.data[j] - input.terrain.data[i]) / distance as f32;
                        let value = match s.cause {
                            Cause::Fire => {
                                if flammable(i) <= 0. || at(input.moisture, i, 0.) >= 0.8 {
                                    continue;
                                }
                                let direction = libm::atan2f(-dy as f32, -dx as f32);
                                let wind = libm::cosf(
                                    s.wind_to_deg.to_radians() - std::f32::consts::FRAC_PI_2 - direction,
                                );
                                let speed = (0.65 + 0.3 * s.wind_strength * wind
                                    - 0.15 * slope.clamp(-1., 1.))
                                .clamp(0.05, 1.);
                                let key = mix64(
                                    seed ^ ((x as u64) << 32)
                                        ^ y as u64
                                        ^ u64::from(step).wrapping_mul(0x9e3779b9),
                                );
                                if random(key) > speed {
                                    continue;
                                }
                                severity.data[j].min(flammable(i)) * speed
                            }
                            _ => {
                                if slope <= 0. {
                                    continue;
                                }
                                severity.data[j] * 0.95
                            }
                        } * permitted(i);
                        if value > next[i] {
                            next[i] = value;
                            next_distance[i] = path;
                            changed = true;
                        }
                    }
                }
            }
            severity.data = next;
            travelled = next_distance;
            monitor.report((step + 1) as f32 / s.steps.max(1) as f32);
            if !changed {
                break;
            }
        }
    }
    if s.observation_year < s.event_year {
        severity.data.fill(0.);
    }
    // This is event metadata, not a damage mask. Keep the date constant even
    // outside the footprint: bilinearly sampled severity can be nonzero where
    // nearest-sampled dates would otherwise read an undamaged cell's zero and
    // incorrectly apply a future event in simulation year zero.
    let event_year = Grid::filled(spec, s.event_year as f32);
    let time_since = severity.map(|v| {
        if v > 0. {
            s.observation_year.saturating_sub(s.event_year) as f32
        } else {
            0.
        }
    });
    check(monitor)?;
    monitor.report(1.);
    Ok(Output {
        severity,
        event_year,
        time_since,
    })
}
fn edge_distance(spec: GridSpec, dx: i64, dy: i64) -> f64 {
    let c = spec.cell_size_m();
    ((dx as f64 * c[0]).powi(2) + (dy as f64 * c[1]).powi(2)).sqrt()
}
