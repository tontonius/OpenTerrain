// Physical atmosphere: the lookup tables (atmosphere_common.wgsl in front).
//
// - transmittance: how much sunlight gets through from any height and
//   direction to space (recomputed when the haze changes);
// - multiple scattering: light scattered more than once, per height and sun
//   angle (likewise);
// - sky view: the sky's radiance around the camera, for the sky itself,
//   with the aerosols' single scattering apart and without its phase, so
//   the tight glow around the sun is added per pixel, sharp at any lens;
// - irradiance: the light the sky (and the distant ground) casts on a
//   surface, by its normal, for shading.
// The last two follow the sun and the camera's height.

struct AtmosphereParams {
    // xyz: towards the sun.
    sun_dir: vec4<f32>,
    // x: the camera's height in km, y: aerosol (haze) density, 1 normal.
    camera: vec4<f32>,
};

@group(0) @binding(0) var<uniform> atmo: AtmosphereParams;
@group(0) @binding(1) var transmittance_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var multi_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var sky_view_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var irradiance_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var transmittance_tex: texture_2d<f32>;
@group(0) @binding(6) var multi_tex: texture_2d<f32>;
@group(0) @binding(7) var sky_view_tex: texture_2d<f32>;
@group(0) @binding(8) var atmo_lin: sampler;
@group(0) @binding(9) var sky_mie_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var sky_mie_tex: texture_2d<f32>;

fn sun_through(r: f32, mu_s: f32) -> vec3<f32> {
    let t = textureSampleLevel(transmittance_tex, atmo_lin, transmittance_uv(r, mu_s), 0.0).rgb;
    return t * sun_above_horizon(r, mu_s);
}

fn multi_at(r: f32, mu_s: f32) -> vec3<f32> {
    let uv = vec2<f32>(mu_s * 0.5 + 0.5, (r - PLANET_R) / (TOP_R - PLANET_R));
    return textureSampleLevel(multi_tex, atmo_lin, uv, 0.0).rgb;
}

// Light that scatters along a step of transmittance `step_t` through a
// medium of `extinction`, per unit of in-scattered light: ∫ T dt.
fn step_integral(step_t: vec3<f32>, extinction: vec3<f32>, dt: f32) -> vec3<f32> {
    return select((vec3<f32>(1.0) - step_t) / extinction, vec3<f32>(dt), extinction < vec3<f32>(1e-7));
}

@compute @workgroup_size(8, 8)
fn transmittance_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(transmittance_out);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let rm = transmittance_r_mu((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size));
    let r = rm.x;
    let mu = rm.y;
    let d = to_sphere(r, mu, TOP_R);
    let steps = 40;
    let dt = d / f32(steps);
    var depth = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let t = (f32(i) + 0.5) * dt;
        let rr = sqrt(r * r + t * t + 2.0 * r * mu * t);
        depth += medium(rr - PLANET_R, atmo.camera.y).extinction * dt;
    }
    textureStore(transmittance_out, vec2<i32>(id.xy), vec4<f32>(exp(-depth), 1.0));
}

// Hillaire's multiple scattering: second-order light from all round (with
// an isotropic phase), and the share f of light scattered again, summed as
// the series L2 (1 + f + f² + …).
@compute @workgroup_size(8, 8)
fn multi_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(multi_out);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let mu_s = uv.x * 2.0 - 1.0;
    let r = PLANET_R + max(uv.y * (TOP_R - PLANET_R), 0.01);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    let origin = vec3<f32>(0.0, r, 0.0);
    let iso = 1.0 / (4.0 * PI);
    var l2 = vec3<f32>(0.0);
    var f = vec3<f32>(0.0);
    let n = 8;
    for (var i = 0; i < n; i++) {
        for (var j = 0; j < n; j++) {
            let cos_t = 1.0 - 2.0 * (f32(j) + 0.5) / f32(n);
            let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
            let phi = 2.0 * PI * (f32(i) + 0.5) / f32(n);
            let dir = vec3<f32>(sin_t * cos(phi), cos_t, sin_t * sin(phi));
            let ground = to_ground(r, dir.y);
            let t_max = select(to_sphere(r, dir.y, TOP_R), ground, ground >= 0.0);
            let steps = 20;
            let dt = t_max / f32(steps);
            var trans = vec3<f32>(1.0);
            for (var k = 0; k < steps; k++) {
                let x = origin + dir * ((f32(k) + 0.5) * dt);
                let rx = length(x);
                let mus = dot(x / rx, sun);
                let m = medium(rx - PLANET_R, atmo.camera.y);
                let scatter = m.rayleigh + vec3<f32>(m.mie);
                let step_t = exp(-m.extinction * dt);
                let s = step_integral(step_t, m.extinction, dt) * scatter;
                l2 += trans * s * sun_through(rx, mus) * iso;
                f += trans * s;
                trans *= step_t;
            }
            if (ground >= 0.0) {
                let x = origin + dir * ground;
                let mus = dot(normalize(x), sun);
                l2 += trans * sun_through(PLANET_R, mus) * max(mus, 0.0) * GROUND_ALBEDO / PI;
            }
        }
    }
    let count = f32(n * n);
    l2 /= count;
    f /= count;
    textureStore(multi_out, vec2<i32>(id.xy), vec4<f32>(l2 / (vec3<f32>(1.0) - f), 1.0));
}

@compute @workgroup_size(8, 8)
fn sky_view_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(sky_view_out);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let dir = sky_view_dir((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size));
    let sun = atmo.sun_dir.xyz;
    let r = PLANET_R + clamp(atmo.camera.x, 0.001, TOP_R - PLANET_R - 1.0);
    let origin = vec3<f32>(0.0, r, 0.0);
    let ground = to_ground(r, dir.y);
    let t_max = select(to_sphere(r, dir.y, TOP_R), ground, ground >= 0.0);
    let pr = rayleigh_phase(dot(dir, sun));
    // Steps grow with distance: the air near the camera matters most.
    let steps = 32;
    var trans = vec3<f32>(1.0);
    var light = vec3<f32>(0.0);
    var mie = vec3<f32>(0.0);
    var t0 = 0.0;
    for (var i = 0; i < steps; i++) {
        let a = f32(i + 1) / f32(steps);
        let t1 = t_max * a * a;
        let dt = t1 - t0;
        let x = origin + dir * (0.5 * (t0 + t1));
        t0 = t1;
        let rx = length(x);
        let mus = dot(x / rx, sun);
        let m = medium(rx - PLANET_R, atmo.camera.y);
        let sun_here = sun_through(rx, mus);
        let s = m.rayleigh * pr * sun_here + (m.rayleigh + vec3<f32>(m.mie)) * multi_at(rx, mus);
        let step_t = exp(-m.extinction * dt);
        let integral = step_integral(step_t, m.extinction, dt);
        light += trans * s * integral;
        mie += trans * m.mie * sun_here * integral;
        trans *= step_t;
    }
    if (ground >= 0.0) {
        let x = origin + dir * ground;
        let mus = dot(normalize(x), sun);
        light += trans * sun_through(PLANET_R, mus) * max(mus, 0.0) * GROUND_ALBEDO / PI;
    }
    textureStore(sky_view_out, vec2<i32>(id.xy), vec4<f32>(light, 1.0));
    textureStore(sky_mie_out, vec2<i32>(id.xy), vec4<f32>(mie, 1.0));
}

// Normal of an irradiance texel: azimuth across, elevation up.
fn irradiance_normal(uv: vec2<f32>) -> vec3<f32> {
    let az = (uv.x - 0.5) * 2.0 * PI;
    let el = (uv.y - 0.5) * PI;
    return vec3<f32>(cos(el) * cos(az), sin(el), cos(el) * sin(az));
}

@compute @workgroup_size(8, 8)
fn irradiance_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(irradiance_out);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let n = irradiance_normal((vec2<f32>(id.xy) + 0.5) / vec2<f32>(size));
    let na = 64;
    let ne = 32;
    let d_az = 2.0 * PI / f32(na);
    let d_el = PI / f32(ne);
    var e = vec3<f32>(0.0);
    for (var j = 0; j < ne; j++) {
        let el = (f32(j) + 0.5) * d_el - 0.5 * PI;
        let weight = cos(el) * d_el * d_az;
        for (var i = 0; i < na; i++) {
            let az = (f32(i) + 0.5) * d_az - PI;
            let w = vec3<f32>(cos(el) * cos(az), sin(el), cos(el) * sin(az));
            let cos_n = dot(n, w);
            if (cos_n > 0.0) {
                let uv = sky_view_uv(w);
                let l = textureSampleLevel(sky_view_tex, atmo_lin, uv, 0.0).rgb
                    + textureSampleLevel(sky_mie_tex, atmo_lin, uv, 0.0).rgb * mie_phase(dot(w, atmo.sun_dir.xyz));
                e += l * cos_n * weight;
            }
        }
    }
    textureStore(irradiance_out, vec2<i32>(id.xy), vec4<f32>(e, 1.0));
}
