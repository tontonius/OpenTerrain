// Terrain (geometry clipmap) and sky.
//
// Positions are in metres: x and z across the terrain, y up. Heightmap
// coordinates `t` are in texels, 0..res-1.

const GRID_N: u32 = 256u;
const MORPH_CELLS: f32 = 32.0;

struct Frame {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    // xyz: towards the sun. w: 1 to use the shadow map.
    sun_dir: vec4<f32>,
    // x: resolution in texels, y: texel size in metres, z: vertical
    // exaggeration, w: number of height mips.
    terrain: vec4<f32>,
    // x, y: the world's height range in metres (for the material),
    // z: 1 to use the albedo texture, 2 to show it flat (a mask's colours,
    // to read as values), w: terrain width in metres.
    heights: vec4<f32>,
    // x: 1 to colour from the erosion masks, y: snow line (0..1 of the
    // height range), z: 1 for the natural material, 0 for clay, w: cavity
    // shading strength.
    material: vec4<f32>,
    // Linear RGB tints, with transition depth (metres) in water_shallow.w;
    // water_deep.w: 1 to reflect the terrain.
    water_shallow: vec4<f32>,
    water_deep: vec4<f32>,
    // x: aerosol (haze) density, 1 normal, y: ripple strength, z: sky occlusion strength,
    // w: 1 for light shafts.
    look: vec4<f32>,
    // Valley fog. x: density (0 for none), y: how fast it thins with height
    // (metres), z: the height it starts from (metres). w: strength of the
    // warm light bounced from sunlit ground (0 none, 1 normal).
    fog: vec4<f32>,
    // x: 1 when snow_tex holds the snow nodes' cover (the built-in snow line
    // is then off), y: sparkle strength.
    snow: vec4<f32>,
    // x: exposure compensation, a multiplier on the light before
    // tonemapping; y: 1 to meter the light (auto exposure); z: the height
    // to meter at (metres).
    camera: vec4<f32>,
};

struct Level {
    center: vec2<f32>,
    spacing: f32,
    morph: f32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> levels: array<Level>;
@group(0) @binding(2) var height_tex: texture_2d<f32>;
@group(0) @binding(3) var shadow_tex: texture_2d<f32>;
@group(0) @binding(4) var albedo_tex: texture_2d<f32>;
@group(0) @binding(5) var lin: sampler;
// Erosion masks: r flow, g deposition, b strata band, a rock hardness.
@group(0) @binding(6) var mask_tex: texture_2d<f32>;
// Water: r depth over 4 m, g depth over 64 m, b 1 where wet (all 0: dry).
@group(0) @binding(7) var water_tex: texture_2d<f32>;
// Share of the sky each point sees past the surrounding terrain, 0..1.
@group(0) @binding(8) var sky_vis_tex: texture_2d<f32>;
// Snow cover from Snow and Snowfield nodes: r 0..1.
@group(0) @binding(9) var snow_tex: texture_2d<f32>;
// The atmosphere's tables (see atmosphere.wgsl).
@group(0) @binding(10) var transmittance_tex: texture_2d<f32>;
@group(0) @binding(11) var multi_tex: texture_2d<f32>;
@group(0) @binding(12) var sky_view_tex: texture_2d<f32>;
@group(0) @binding(13) var irradiance_tex: texture_2d<f32>;

fn res() -> f32 { return frame.terrain.x; }

fn height_at(t: vec2<f32>, mip: f32) -> f32 {
    let m = clamp(mip, 0.0, frame.terrain.w - 1.0);
    return textureSampleLevel(height_tex, lin, (t + 0.5) / res(), m).r;
}

struct TerrainOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) t: vec2<f32>,
};

@vertex
fn terrain_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) li: u32) -> TerrainOut {
    let lvl = levels[li];
    let n = f32(GRID_N);
    let ij = vec2<f32>(f32(vid % (GRID_N + 1u)), f32(vid / (GRID_N + 1u)));
    var p = ij - vec2<f32>(n * 0.5);
    // Near the edge, slide odd vertices onto the next level's grid.
    let d = max(abs(p.x), abs(p.y));
    let alpha = lvl.morph * clamp((d - (n * 0.5 - MORPH_CELLS)) / (MORPH_CELLS - 2.0), 0.0, 1.0);
    p = p - fract(p * 0.5) * 2.0 * alpha;
    let t = lvl.center + p * lvl.spacing;
    // Blend towards the next level's mip in the same band, so heights match
    // exactly where the levels meet.
    let mip = log2(lvl.spacing);
    let h = mix(height_at(t, mip), height_at(t, mip + 1.0), alpha);
    let world = vec3<f32>(t.x * frame.terrain.y, h * frame.terrain.z, t.y * frame.terrain.y);
    var out: TerrainOut;
    out.pos = frame.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.t = t;
    return out;
}

// ---- light from the atmosphere (atmosphere_common.wgsl) ----

fn aerosols() -> f32 { return frame.look.x; }

// Height above the ground in km, for the atmosphere.
fn altitude_km(y: f32) -> f32 { return max(y, 0.0) * 0.001; }

// Sunlight that reaches radius `r` (km), shadowed by the planet.
fn sun_through(r: f32, mu_s: f32) -> vec3<f32> {
    let t = textureSampleLevel(transmittance_tex, lin, transmittance_uv(r, mu_s), 0.0).rgb;
    return t * sun_above_horizon(r, mu_s);
}

// Sunlight at height `y` (metres): reddened by the air it came through,
// and gone once the sun is below that height's horizon. Peaks keep it
// longest (alpenglow).
fn sun_light_at(y: f32) -> vec3<f32> {
    return SUN_ILLUMINANCE * sun_through(PLANET_R + altitude_km(y), frame.sun_dir.y);
}

// Light the sky (and the distant ground) casts on a surface facing `n`.
fn sky_irradiance(n: vec3<f32>) -> vec3<f32> {
    let uv = vec2<f32>(atan2(n.z, n.x) / (2.0 * PI) + 0.5, asin(clamp(n.y, -1.0, 1.0)) / PI + 0.5);
    return SUN_ILLUMINANCE * textureSampleLevel(irradiance_tex, lin, uv, 0.0).rgb;
}

// The sky along `dir` from the camera, with the sun's disc. Light here is
// π × radiance, so that lit white ground and the sky compare as in a photo.
fn sky(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let l = textureSampleLevel(sky_view_tex, lin, sky_view_uv(d), 0.0).rgb;
    var c = PI * SUN_ILLUMINANCE * l;
    let r = PLANET_R + altitude_km(frame.cam_pos.y);
    let angle = acos(clamp(dot(d, frame.sun_dir.xyz), -1.0, 1.0));
    if (angle < SUN_RADIUS * 1.2 && to_ground(r, d.y) < 0.0) {
        // Limb darkened, and dimmed and reddened by the air in front.
        let x = clamp(angle / SUN_RADIUS, 0.0, 1.0);
        let limb = sqrt(max(1.0 - x * x, 0.0)) * 0.6 + 0.4;
        let edge = smoothstep(1.2, 0.95, angle / SUN_RADIUS);
        c += SUN_ILLUMINANCE / (SUN_RADIUS * SUN_RADIUS) * limb * edge
            * textureSampleLevel(transmittance_tex, lin, transmittance_uv(r, d.y), 0.0).rgb;
    }
    return c;
}

// ---- aerial perspective: the air, and fog in the valleys ----

fn fog_s0() -> f32 { return frame.fog.x * 4.0 / max(frame.heights.w, 1.0); }
fn fog_scale() -> f32 { return max(frame.fog.y, 1.0); }

// How sunlit the air is at `p` (metres), from the shadow map's height above
// which each column sees the sun.
fn air_lit(p: vec3<f32>) -> f32 {
    if (frame.sun_dir.w < 0.5) { return 1.0; }
    let t = p.xz / frame.terrain.y;
    let r = res();
    if (t.x < 0.0 || t.y < 0.0 || t.x > r - 1.0 || t.y > r - 1.0) { return 1.0; }
    let lit_above = textureSampleLevel(shadow_tex, lin, (t + 0.5) / r, 0.0).g;
    return clamp((p.y - lit_above) / (frame.terrain.y * 3.0) + 0.5, 0.0, 1.0);
}

// `color` seen from `eye` at `p` (metres) through the air and the valley
// fog: marched, so the air thins with height and the light it scatters
// takes the sun's colour there. With shafts, air in the terrain's shadow
// stays dark; `jitter` (0..1) offsets the samples per pixel to hide banding.
fn atmosphere(color: vec3<f32>, eye: vec3<f32>, p: vec3<f32>, jitter: f32, shafts: bool) -> vec3<f32> {
    if (aerosols() <= 0.0 && frame.fog.x <= 0.0) { return color; }
    let v = p - eye;
    let len = length(v);
    if (len < 1e-3) { return color; }
    let dir = v / len;
    let c = dot(dir, frame.sun_dir.xyz);
    let pr = rayleigh_phase(c);
    let pm = mie_phase(c);
    // Fog: Henyey-Greenstein, g = 0.55.
    let g = 0.55;
    let pf = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * c, 1.5) / (4.0 * PI);
    let mu_s = frame.sun_dir.y;
    // Sky light on the fog from all round, per unit of sunlight.
    let fog_ambient = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0)) / (2.0 * PI * SUN_ILLUMINANCE);
    let end_lit = air_lit(p);
    let steps = select(12, 24, shafts);
    let ds_m = len / f32(steps);
    let ds = ds_m * 0.001;
    var trans = vec3<f32>(1.0);
    var light = vec3<f32>(0.0);
    for (var i = 0; i < steps; i++) {
        let q = eye + dir * ((f32(i) + jitter) * ds_m);
        let h = altitude_km(q.y);
        let r = PLANET_R + h;
        // Haze scales all the air seen through (0: a perfectly clear view),
        // where for the sky it sets only the aerosols.
        var m = medium(h, 1.0);
        m.rayleigh *= aerosols();
        m.mie *= aerosols();
        m.extinction *= aerosols();
        let sun = sun_through(r, mu_s);
        let ms = textureSampleLevel(multi_tex, lin, vec2<f32>(mu_s * 0.5 + 0.5, h / (TOP_R - PLANET_R)), 0.0).rgb;
        let lit = select(1.0, air_lit(q), shafts);
        let fog = fog_s0() * 1000.0 * exp(-max(q.y - frame.fog.z, 0.0) / fog_scale());
        let s = (m.rayleigh * pr + vec3<f32>(m.mie * pm)) * sun * lit
            + (m.rayleigh + vec3<f32>(m.mie)) * ms
            + fog * (pf * sun * select(end_lit, lit, shafts) + fog_ambient);
        let extinction = m.extinction + vec3<f32>(fog);
        let step_t = exp(-extinction * ds);
        let integral = select((vec3<f32>(1.0) - step_t) / extinction, vec3<f32>(ds), extinction < vec3<f32>(1e-7));
        light += trans * s * integral;
        trans *= step_t;
    }
    return color * trans + light * PI * SUN_ILLUMINANCE;
}

// AgX (Troy Sobotka's display transform, after Benjamin Wrensch's fit):
// bright light rolls off to white smoothly and loses saturation as film
// does, instead of clipping or skewing hue, so sunlit snow keeps its shading.
// Linear Rec.709 in, linear out (the target encodes sRGB).
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

const AGX_POWER: f32 = 1.25;
const AGX_SATURATION: f32 = 1.3;

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    let inset = mat3x3<f32>(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104,
    );
    let outset = mat3x3<f32>(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116,
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = inset * max(c, vec3<f32>(0.0));
    v = (clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev)) - min_ev) / (max_ev - min_ev);
    v = agx_contrast(v);
    // A little more contrast and colour than base AgX, which reads flat.
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(AGX_POWER));
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = outset * (luma + AGX_SATURATION * (v - luma));
    return pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

// Auto exposure meters the light falling on the scene (sun and sky on level
// ground at the camera's target), as a photographer's incident meter does,
// so snow stays white and dark rock dark. It compensates only partly for
// dim light, so dusk still reads as dusk.
const METER_KEY: f32 = 1.5;
const METER_POWER: f32 = 0.7;

fn exposure() -> f32 {
    var k = frame.camera.x;
    if (frame.camera.y > 0.5) {
        let e = sun_light_at(frame.camera.z) * max(frame.sun_dir.y, 0.0) + sky_irradiance(vec3<f32>(0.0, 1.0, 0.0));
        let lum = dot(e, vec3<f32>(0.2126, 0.7152, 0.0722));
        k *= METER_KEY / pow(max(lum, 1e-5), METER_POWER);
    }
    return k;
}

fn procedural_albedo(height01: f32, slope: f32, n: vec3<f32>) -> vec3<f32> {
    let lowland = vec3<f32>(0.16, 0.22, 0.09);
    let upland = vec3<f32>(0.33, 0.31, 0.20);
    let rock = vec3<f32>(0.30, 0.27, 0.24);
    let cliff = vec3<f32>(0.22, 0.20, 0.19);
    let snow = vec3<f32>(0.90, 0.92, 0.96);
    var a = mix(lowland, upland, smoothstep(0.2, 0.55, height01));
    a = mix(a, rock, smoothstep(0.25, 0.45, slope));
    a = mix(a, cliff, smoothstep(0.55, 0.8, slope));
    let snowline = frame.material.y - 0.08 * n.z;
    a = mix(a, snow, smoothstep(snowline, snowline + 0.06, height01) * (1.0 - smoothstep(0.4, 0.6, slope)));
    return a;
}

// Banded sedimentary rock: reds, ochres, cream and grey by layer.
fn rock_color(band: f32) -> vec3<f32> {
    let c0 = vec3<f32>(0.47, 0.22, 0.14);
    let c1 = vec3<f32>(0.64, 0.38, 0.22);
    let c2 = vec3<f32>(0.76, 0.60, 0.44);
    let c3 = vec3<f32>(0.42, 0.37, 0.34);
    let t = fract(band) * 4.0;
    let i = floor(t);
    let f = smoothstep(0.75, 1.0, t - i);
    var a = c0; var b = c1;
    if (i >= 1.0) { a = c1; b = c2; }
    if (i >= 2.0) { a = c2; b = c3; }
    if (i >= 3.0) { a = c3; b = c0; }
    return mix(a, b, f);
}

// Colour from the erosion masks `m` (flow, deposition, strata band, rock).
fn masked_albedo(height01: f32, slope: f32, n: vec3<f32>, m: vec4<f32>) -> vec3<f32> {
    let flow = m.r;
    let deposition = m.g;
    let rock_hard = m.a;
    let grass = mix(vec3<f32>(0.17, 0.21, 0.08), vec3<f32>(0.30, 0.30, 0.15), smoothstep(0.2, 0.6, height01));
    let sediment = vec3<f32>(0.58, 0.47, 0.34);
    // Rock shows where it is steep, and sooner where it is hard.
    let exposed = clamp(smoothstep(0.22, 0.45, slope) + rock_hard * smoothstep(0.06, 0.2, slope), 0.0, 1.0);
    var a = grass;
    a = mix(a, sediment, smoothstep(0.05, 0.4, deposition) * (1.0 - exposed));
    a = mix(a, rock_color(m.b), exposed);
    // Channels: wet, darker soil, and open water in the largest rivers.
    a = mix(a, a * 0.55, smoothstep(0.55, 0.8, flow) * (1.0 - exposed));
    a = mix(a, vec3<f32>(0.05, 0.11, 0.12), smoothstep(0.88, 0.93, flow));
    let snowline = frame.material.y - 0.08 * n.z;
    let snow = vec3<f32>(0.90, 0.92, 0.96);
    a = mix(a, snow, smoothstep(snowline, snowline + 0.05, height01) * (1.0 - smoothstep(0.35, 0.6, slope)));
    return a;
}

// Lit ground at heightmap position `t`, without water or haze.
struct Ground {
    color: vec3<f32>,
    albedo: vec3<f32>,
    n: vec3<f32>,
    // Direct sun, shadowed: 0..1.
    sun: f32,
    cavity: f32,
    sky_light: vec3<f32>,
    sun_color: vec3<f32>,
    // Snow cover from the snow nodes, 0..1.
    snow: f32,
};

// Snow cover at heightmap position `t` (metres `xz`): the snow nodes' cover,
// with its edges sharpened and broken up a little below the grid.
fn snow_cover(uv: vec2<f32>, xz: vec2<f32>) -> f32 {
    if (frame.snow.x < 0.5 || frame.heights.z > 1.5) { return 0.0; }
    let c = textureSampleLevel(snow_tex, lin, uv, 0.0).r;
    if (c <= 0.002) { return 0.0; }
    let texel = frame.terrain.y;
    let wobble = (noised(xz / (texel * 1.3)).x - 0.5) * 0.2 + (noised(xz / (texel * 0.45)).x - 0.5) * 0.08;
    return smoothstep(0.2, 0.7, c + wobble);
}

// Snow's colour: bright, a little blue in hollows and where it thins.
fn snow_albedo(cover: f32, cavity: f32) -> vec3<f32> {
    let fresh = vec3<f32>(0.88, 0.91, 0.95);
    let packed = vec3<f32>(0.74, 0.81, 0.90);
    return mix(packed, fresh, clamp(cover * (0.4 + 0.6 * smoothstep(0.85, 1.05, cavity)), 0.0, 1.0));
}

fn shade_ground(t: vec2<f32>, world_y: f32, mip: f32) -> Ground {
    let e = exp2(floor(mip));
    let hl = height_at(t - vec2<f32>(e, 0.0), mip);
    let hr = height_at(t + vec2<f32>(e, 0.0), mip);
    let hd = height_at(t - vec2<f32>(0.0, e), mip);
    let hu = height_at(t + vec2<f32>(0.0, e), mip);
    let ex = frame.terrain.z;
    var g: Ground;
    let n = normalize(vec3<f32>((hl - hr) * ex, 2.0 * e * frame.terrain.y, (hd - hu) * ex));
    g.n = n;

    let uv = (t + 0.5) / res();
    let h = world_y / max(ex, 1e-6);
    let height01 = clamp((h - frame.heights.x) / max(frame.heights.y - frame.heights.x, 1e-3), 0.0, 1.0);
    let slope = 1.0 - n.y;
    // Clay: one neutral grey, to judge the shape.
    var albedo = vec3<f32>(0.22, 0.23, 0.25);
    if (frame.material.z > 0.5) {
        albedo = procedural_albedo(height01, slope, n);
        if (frame.material.x > 0.5) {
            albedo = masked_albedo(height01, slope, n, textureSampleLevel(mask_tex, lin, uv, 0.0));
        }
    }
    if (frame.heights.z > 0.5) {
        albedo = textureSampleLevel(albedo_tex, lin, uv, 0.0).rgb;
    }
    let xz = t * frame.terrain.y;
    g.snow = snow_cover(uv, xz);

    var sun = max(dot(n, frame.sun_dir.xyz), 0.0);
    if (frame.sun_dir.w > 0.5) {
        sun *= textureSampleLevel(shadow_tex, lin, uv, 0.0).r;
    }
    g.sun = sun;
    // Cavity: height against the surroundings (eight times coarser), as a
    // slope. Hollows and the foot of ledges see less sky; ridges and lips
    // catch a little more.
    let around = height_at(t, mip + 3.0);
    let here = height_at(t, mip);
    let cavity = mix(1.0, clamp(1.0 + 0.8 * (here - around) * ex / (8.0 * e * frame.terrain.y), 0.6, 1.1), frame.material.w);
    if (g.snow > 0.0) {
        albedo = mix(albedo, snow_albedo(g.snow, cavity), g.snow);
    }
    g.albedo = albedo;
    // Valleys and the foot of big slopes see less of the sky.
    let open_sky = mix(1.0, mix(0.3, 1.0, textureSampleLevel(sky_vis_tex, lin, uv, 0.0).r), frame.look.z);
    g.cavity = cavity;
    // Sky light by the surface's facing, dimmer in hollows: blue at noon,
    // violet at dusk; shadows take its colour.
    let tint = frame.fog.w;
    g.sky_light = sky_irradiance(n);
    g.sun_color = sun_light_at(world_y);
    // Bounce: sunlit ground around lights the slopes facing it, warm from
    // the sun and the ground's own colour; none on level ground.
    let bounce = g.sun_color * albedo * max(frame.sun_dir.y, 0.0) * (0.5 - 0.5 * n.y) * 0.8 * tint;
    g.color = albedo
        * (g.sun_color * sun * mix(1.0, cavity, 0.3)
            + (g.sky_light * open_sky + bounce) * cavity);
    return g;
}

// What a ray from `origin` (metres) along `dir` sees of the terrain: rgb the
// lit ground it hits, a 1 where it escapes to the sky (0 on a hit; between,
// how narrowly it clears the ground, to soften the sun glint).
fn trace_reflection(origin: vec3<f32>, dir: vec3<f32>, mip0: f32) -> vec4<f32> {
    let len_xz = length(dir.xz);
    if (len_xz < 1e-4) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let texel_m = frame.terrain.y;
    let ex = frame.terrain.z;
    let r = res();
    let step_dir = dir.xz / len_xz;
    // Metres risen per texel travelled.
    let rise = dir.y / len_xz * texel_m;
    let t0 = origin.xz / texel_m;
    let h0 = origin.y + 0.3;
    let top = frame.heights.y * ex;
    var vis = 1.0;
    var dist = 1.0;
    var prev_dist = 0.0;
    var prev_gap = 0.3;
    // Steps grow by a tenth, so 80 of them cross a 4k heightfield.
    for (var i = 0; i < 80; i++) {
        let p = t0 + step_dir * dist;
        if (p.x < 0.0 || p.y < 0.0 || p.x > r - 1.0 || p.y > r - 1.0) { break; }
        let mip = clamp(max(log2(dist) - 3.0, mip0), 0.0, frame.terrain.w - 1.0);
        let ray = h0 + rise * dist;
        let gap = ray - height_at(p, mip) * ex;
        if (gap < 0.0) {
            // Between the last two samples, where the ray met the ground.
            let d = mix(prev_dist, dist, prev_gap / max(prev_gap - gap, 1e-5));
            let hit_t = t0 + step_dir * d;
            let hit_y = h0 + rise * d;
            let g = shade_ground(hit_t, hit_y, mip);
            // The same haze and fog as the ground seen directly, over the
            // bounce.
            let hit = vec3<f32>(hit_t.x * texel_m, hit_y, hit_t.y * texel_m);
            let c = atmosphere(g.color, origin, hit, 0.5, false);
            return vec4<f32>(c, 0.0);
        }
        vis = min(vis, clamp(gap / (dist * texel_m * 0.02) + 0.5, 0.0, 1.0));
        if (ray > top) { break; }
        prev_dist = dist;
        prev_gap = gap;
        dist += max(1.0, dist * 0.1);
    }
    return vec4<f32>(0.0, 0.0, 0.0, vis);
}

// ---- water surface detail ----

fn hash2(p: vec2<f32>) -> f32 {
    var h = bitcast<u32>(i32(p.x)) * 1597334673u ^ bitcast<u32>(i32(p.y)) * 3812015801u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = h ^ (h >> 13u);
    return f32(h) / 4294967295.0;
}

// Value noise 0..1 with its gradient: (value, d/dx, d/dy).
fn noised(x: vec2<f32>) -> vec3<f32> {
    let i = floor(x);
    let f = x - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash2(i);
    let b = hash2(i + vec2<f32>(1.0, 0.0));
    let c = hash2(i + vec2<f32>(0.0, 1.0));
    let d = hash2(i + vec2<f32>(1.0, 1.0));
    let k1 = b - a;
    let k2 = c - a;
    let k4 = a - b - c + d;
    return vec3<f32>(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2<f32>(k1 + k4 * u.y, k2 + k4 * u.x));
}

// Ripples on still water at `xz` (metres), for a pixel `pixel_m` across:
// xyz the surface normal, w the share of the ripples too fine to draw
// (they roughen the glint instead).
fn ripples(xz: vec2<f32>, pixel_m: f32) -> vec4<f32> {
    var slope = vec2<f32>(0.0);
    var lost = 0.0;
    var wavelength = 24.0;
    var angle = 0.0;
    for (var i = 0; i < 4; i++) {
        let c = cos(angle);
        let s = sin(angle);
        let rot = mat2x2<f32>(c, s, -s, c);
        let n = noised(rot * xz / wavelength + vec2<f32>(f32(i) * 17.3));
        // Resolved when a wave spans a few pixels.
        let seen = smoothstep(2.0, 6.0, wavelength / max(pixel_m, 1e-3));
        // Height A·n(R·p/λ), so its slope is A/λ · Rᵀ∇n; A/λ is the same
        // steepness for every octave.
        slope += transpose(rot) * n.yz * 0.035 * frame.look.y * seen;
        lost += (1.0 - seen) * 0.25 * min(frame.look.y, 1.0);
        wavelength *= 0.4;
        angle += 1.9;
    }
    return vec4<f32>(normalize(vec3<f32>(-slope.x, 1.0, -slope.y)), lost);
}

@fragment
fn terrain_fs(in: TerrainOut) -> @location(0) vec4<f32> {
    // Footprint of a pixel in texels picks the mip for normals (before any
    // discard, since derivatives need uniform control flow).
    let footprint = max(length(dpdx(in.t)), length(dpdy(in.t)));
    let r = res();
    if (in.t.x < -0.5 || in.t.y < -0.5 || in.t.x > r - 0.5 || in.t.y > r - 0.5) {
        discard;
    }
    let mip = clamp(log2(max(footprint, 1.0)), 0.0, frame.terrain.w - 1.0);
    let uv = (in.t + 0.5) / r;
    let g = shade_ground(in.t, in.world.y, mip);
    var color = g.color;

    // Snow: a soft sheen towards the sun, and sparkles where tiny facets
    // catch it (one in several cells about a pixel across).
    if (g.snow > 0.0 && frame.heights.z < 1.5) {
        let to_eye = normalize(frame.cam_pos.xyz - in.world);
        let half_v = normalize(frame.sun_dir.xyz + to_eye);
        let sheen = pow(max(dot(g.n, half_v), 0.0), 24.0) * 0.12;
        let pixel_m = max(footprint * frame.terrain.y, 0.05);
        let cell = floor(in.world.xz / pixel_m);
        let r1 = hash2(cell + vec2<f32>(17.0, 3.0));
        let r2 = hash2(cell + vec2<f32>(5.0, 41.0));
        let r3 = hash2(cell + vec2<f32>(29.0, 11.0));
        let facet = normalize(g.n + (vec3<f32>(r1, r2, r3) - 0.5) * 0.9);
        let glint = pow(max(dot(facet, half_v), 0.0), 600.0) * step(0.9, hash2(cell)) * 12.0;
        color += g.sun_color * g.sun * g.snow * (sheen + glint * frame.snow.y);
    }

    // A mask: its colours are values, so show them as they are with just
    // enough shading to see the landform (no tonemapping or haze).
    if (frame.heights.z > 1.5) {
        let shade = 0.78 + 0.22 * g.sun + 0.05 * g.n.y;
        return vec4<f32>(g.albedo * shade * mix(1.0, g.cavity, 0.5), 1.0);
    }

    // Water: the heightfield is the water surface here. Shallow water shows
    // the ground through its tint; at grazing angles it reflects the sky,
    // or the terrain around it when reflections are on.
    let wt = textureSampleLevel(water_tex, lin, uv, 0.0);
    if (wt.b > 0.02) {
        let depth = select(wt.r * 4.0, wt.g * 64.0, wt.r > 0.99);
        let wet = smoothstep(0.02, 0.5, wt.b);
        let to_eye = normalize(frame.cam_pos.xyz - in.world);
        let up = vec3<f32>(0.0, 1.0, 0.0);
        let tint = mix(frame.water_shallow.rgb, frame.water_deep.rgb, 1.0 - exp(-depth / frame.water_shallow.w));
        let light = g.sun_color * g.sun * 0.35 + g.sky_light * 0.9;
        let body = mix(color, tint * light, 1.0 - exp(-depth / 1.5));
        // Fine ripples: they wobble the reflection and break the glint into
        // sparkles; too fine to see, they stretch it into a path of light.
        let rip = ripples(in.world.xz, footprint * frame.terrain.y);
        let wn = rip.xyz;
        let fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(to_eye, wn), 0.0), 5.0);
        var dir = reflect(-to_eye, wn);
        dir = normalize(vec3<f32>(dir.x, max(dir.y, 0.005), dir.z));
        var refl = sky(dir);
        // The sun glints only where the reflected ray reaches the sky.
        var open_sky = 1.0;
        if (frame.water_deep.w > 0.5) {
            let hit = trace_reflection(in.world, dir, mip);
            refl = mix(hit.rgb, refl, hit.a);
            open_sky = hit.a;
        }
        let half_v = normalize(frame.sun_dir.xyz + to_eye);
        // Rougher where ripples are lost, with the same total energy.
        let power = mix(600.0, 70.0, rip.w);
        let glint = g.sun_color * pow(max(dot(wn, half_v), 0.0), power) * 3.0 * (power + 8.0) / 608.0 * g.sun * open_sky;
        var water = mix(body, refl, fresnel * smoothstep(0.0, 0.4, depth)) + glint;
        // Foam where the water thins out at the shore, broken up by noise.
        let edge = 1.0 - smoothstep(0.03, 0.35, depth);
        let speckle = noised(in.world.xz / 1.7).x * 0.6 + noised(in.world.xz / 0.6).x * 0.4;
        let foam = edge * smoothstep(0.3, 0.7, speckle + edge * 0.25);
        water = mix(water, vec3<f32>(0.85) * (g.sun_color * g.sun + g.sky_light), foam * 0.55);
        color = mix(color, water, wet);
    } else {
        // Wet ground just above the waterline: darker, a few texels wide.
        var shore = 0.0;
        for (var k = 0; k < 8; k++) {
            let a = f32(k) * 0.7853982;
            let tt = in.t + vec2<f32>(cos(a), sin(a)) * select(3.0, 1.5, k % 2 == 0);
            let w = textureSampleLevel(water_tex, lin, (tt + 0.5) / r, 0.0).b;
            if (w > 0.01) {
                let rise = in.world.y - height_at(tt, 0.0) * frame.terrain.z;
                // Nearer taps count fully, farther ones fade the band out.
                let near = select(0.6, 1.0, k % 2 == 0);
                shore = max(shore, smoothstep(0.0, 0.6, w) * near * (1.0 - smoothstep(0.2, 2.5, rise)));
            }
        }
        color *= mix(1.0, 0.55, shore);
    }

    // Aerial perspective and valley fog, with light shafts when on.
    let jitter = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    color = atmosphere(color, frame.cam_pos.xyz, in.world, jitter, frame.look.w > 0.5);
    return vec4<f32>(tonemap(color * exposure()), 1.0);
}

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> SkyOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var out: SkyOut;
    // Reversed depth: the sky sits at the far plane, depth 0.
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let far = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0001, 1.0);
    let dir = normalize(far.xyz / far.w - frame.cam_pos.xyz);
    return vec4<f32>(tonemap(sky(dir) * exposure()), 1.0);
}
