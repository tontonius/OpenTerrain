// Physical atmosphere: shared by the lookup-table passes (atmosphere.wgsl)
// and the terrain and sky (terrain.wgsl), which are each compiled with this
// file in front.
//
// After Hillaire, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique" (EGSR 2020): Earth's air (Rayleigh), aerosols (Mie)
// and ozone around a spherical planet. Distances in kilometres; light per
// unit of sunlight at the top of the atmosphere.

const PI: f32 = 3.14159265;
const PLANET_R: f32 = 6360.0;
const TOP_R: f32 = 6460.0;
const RAYLEIGH_SCATTER: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_H: f32 = 8.0;
const MIE_SCATTER: f32 = 3.996e-3;
const MIE_EXTINCT: f32 = 4.40e-3;
const MIE_H: f32 = 1.2;
const MIE_G: f32 = 0.8;
const OZONE_ABSORB: vec3<f32> = vec3<f32>(0.650e-3, 1.881e-3, 0.085e-3);
const GROUND_ALBEDO: f32 = 0.3;
// Sunlight at the top of the atmosphere, in the shader's light units (lit
// white ground shows about this bright at noon).
const SUN_ILLUMINANCE: f32 = 3.1;
// The sun's angular radius, radians.
const SUN_RADIUS: f32 = 0.004654;

struct Medium {
    // Scattering by air and by aerosols, and all extinction, per km.
    rayleigh: vec3<f32>,
    mie: f32,
    extinction: vec3<f32>,
};

// The air at `h` km above the ground; `aerosols` scales the Mie density
// (the Haze setting).
fn medium(h: f32, aerosols: f32) -> Medium {
    let hh = max(h, 0.0);
    let r = exp(-hh / RAYLEIGH_H);
    let m = exp(-hh / MIE_H) * aerosols;
    let o = max(0.0, 1.0 - abs(hh - 25.0) / 15.0);
    var out: Medium;
    out.rayleigh = RAYLEIGH_SCATTER * r;
    out.mie = MIE_SCATTER * m;
    out.extinction = RAYLEIGH_SCATTER * r + vec3<f32>(MIE_EXTINCT * m) + OZONE_ABSORB * o;
    return out;
}

fn rayleigh_phase(c: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

// Cornette-Shanks.
fn mie_phase(c: f32) -> f32 {
    let g2 = MIE_G * MIE_G;
    return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + c * c)) / ((2.0 + g2) * pow(1.0 + g2 - 2.0 * MIE_G * c, 1.5));
}

// Distance from radius `r` along a ray at cosine `mu` from the zenith to the
// sphere of radius `big`, from inside it.
fn to_sphere(r: f32, mu: f32, big: f32) -> f32 {
    let disc = r * r * (mu * mu - 1.0) + big * big;
    return max(0.0, -r * mu + sqrt(max(disc, 0.0)));
}

// Distance to the ground, or −1 when the ray misses it.
fn to_ground(r: f32, mu: f32) -> f32 {
    let disc = r * r * (mu * mu - 1.0) + PLANET_R * PLANET_R;
    if (mu >= 0.0 || disc < 0.0) { return -1.0; }
    return max(0.0, -r * mu - sqrt(disc));
}

// Transmittance table coordinates (Bruneton's mapping): radius and view
// cosine to uv, and back.
fn transmittance_uv(r: f32, mu: f32) -> vec2<f32> {
    let h = sqrt(TOP_R * TOP_R - PLANET_R * PLANET_R);
    let rho = sqrt(max(r * r - PLANET_R * PLANET_R, 0.0));
    let d = to_sphere(r, mu, TOP_R);
    let d_min = TOP_R - r;
    let d_max = rho + h;
    return vec2<f32>((d - d_min) / max(d_max - d_min, 1e-6), rho / h);
}

fn transmittance_r_mu(uv: vec2<f32>) -> vec2<f32> {
    let h = sqrt(TOP_R * TOP_R - PLANET_R * PLANET_R);
    let rho = h * uv.y;
    let r = sqrt(rho * rho + PLANET_R * PLANET_R);
    let d_min = TOP_R - r;
    let d_max = rho + h;
    let d = d_min + uv.x * (d_max - d_min);
    var mu = 1.0;
    if (d > 0.0) {
        mu = (h * h - rho * rho - d * d) / (2.0 * r * d);
    }
    return vec2<f32>(r, clamp(mu, -1.0, 1.0));
}

// The share of the sun's disc above the horizon seen from radius `r`, for
// the sun at cosine `mu_s` from the zenith: the planet's shadow, softened
// over the disc.
fn sun_above_horizon(r: f32, mu_s: f32) -> f32 {
    let sin_h = PLANET_R / r;
    let mu_h = -sqrt(max(1.0 - sin_h * sin_h, 0.0));
    return smoothstep(-SUN_RADIUS, SUN_RADIUS, mu_s - mu_h);
}

// Sky-view table: a direction's azimuth and elevation to uv, and back. Rows
// crowd towards the horizon, where the sky changes fastest.
fn sky_view_uv(dir: vec3<f32>) -> vec2<f32> {
    let az = atan2(dir.z, dir.x);
    let el = asin(clamp(dir.y, -1.0, 1.0));
    let s = sign(el) * sqrt(abs(el) / (0.5 * PI));
    return vec2<f32>(az / (2.0 * PI) + 0.5, s * 0.5 + 0.5);
}

fn sky_view_dir(uv: vec2<f32>) -> vec3<f32> {
    let az = (uv.x - 0.5) * 2.0 * PI;
    let s = uv.y * 2.0 - 1.0;
    let el = sign(s) * s * s * 0.5 * PI;
    return vec3<f32>(cos(el) * cos(az), sin(el), cos(el) * sin(az));
}
