// Heightfield terrain and sky for the M0 spike.

struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    // xyz: direction towards the sun; w: 1 to cast heightfield shadows.
    sun_dir: vec4<f32>,
    // x: vertical scale (heights to world units), y: heightmap resolution,
    // z: lowest height, w: highest height (both in heightmap units).
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var heights: texture_2d<f32>;
// Sun visibility per heightmap sample, from `shadow_cs`.
@group(0) @binding(2) var shadow_tex: texture_2d<f32>;
@group(0) @binding(3) var shadow_out: texture_storage_2d<r32float, write>;

fn h_at(p: vec2<i32>) -> f32 {
    let last = i32(u.params.y) - 1;
    return textureLoad(heights, clamp(p, vec2<i32>(0), vec2<i32>(last)), 0).r;
}

// Bilinear height at a continuous texel position.
fn h_bilinear(t: vec2<f32>) -> f32 {
    let p = vec2<i32>(floor(t));
    let f = fract(t);
    let a = mix(h_at(p), h_at(p + vec2<i32>(1, 0)), f.x);
    let b = mix(h_at(p + vec2<i32>(0, 1)), h_at(p + vec2<i32>(1, 1)), f.x);
    return mix(a, b, f.y);
}

fn world_at(t: vec2<f32>) -> vec3<f32> {
    let r = u.params.y - 1.0;
    let uv = t / r;
    return vec3<f32>(uv.x * 2.0 - 1.0, h_bilinear(t) * u.params.x, uv.y * 2.0 - 1.0);
}

struct TerrainOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) texel: vec2<f32>,
};

@vertex
fn terrain_vs(@location(0) uv: vec2<f32>) -> TerrainOut {
    let t = uv * (u.params.y - 1.0);
    let world = world_at(t);
    var out: TerrainOut;
    out.pos = u.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.texel = t;
    return out;
}

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, -1.0, 1.0);
    let horizon = vec3<f32>(0.72, 0.80, 0.90);
    let zenith = vec3<f32>(0.22, 0.42, 0.75);
    var c = mix(horizon, zenith, pow(max(up, 0.0), 0.6));
    let sun = max(dot(normalize(dir), u.sun_dir.xyz), 0.0);
    c += vec3<f32>(1.0, 0.85, 0.6) * (pow(sun, 600.0) * 8.0 + pow(sun, 12.0) * 0.25);
    return c;
}

// March towards the sun over the heightfield: 0 in shadow, 1 lit.
fn sun_visibility(start: vec2<f32>, h0: f32) -> f32 {
    let r = u.params.y - 1.0;
    let dir_xz = u.sun_dir.xz;
    let len_xz = max(length(dir_xz), 1e-4);
    // Texels per step along the ground, and height gained per texel.
    let step_dir = dir_xz / len_xz;
    let rise_per_texel = (u.sun_dir.y / len_xz) * (2.0 / r) / max(u.params.x, 1e-6);
    var t = 1.5;
    var light = 1.0;
    for (var i = 0; i < 64; i++) {
        let p = start + step_dir * t;
        if (p.x < 0.0 || p.y < 0.0 || p.x > r || p.y > r) { break; }
        let ray_h = h0 + rise_per_texel * t;
        let ground = h_bilinear(p);
        light = min(light, clamp((ray_h - ground) * u.params.x * 400.0 / t + 1.0, 0.0, 1.0));
        if (light <= 0.0) { break; }
        t *= 1.12;
    }
    return light;
}

// One thread per heightmap sample; rerun only when the sun or heights change.
@compute @workgroup_size(8, 8)
fn shadow_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let r = u32(u.params.y);
    if (id.x >= r || id.y >= r) { return; }
    let p = vec2<i32>(id.xy);
    textureStore(shadow_out, p, vec4<f32>(sun_visibility(vec2<f32>(id.xy), h_at(p)), 0.0, 0.0, 1.0));
}

fn shadow_bilinear(t: vec2<f32>) -> f32 {
    let last = i32(u.params.y) - 1;
    let p = vec2<i32>(floor(t));
    let f = fract(t);
    let s00 = textureLoad(shadow_tex, clamp(p, vec2<i32>(0), vec2<i32>(last)), 0).r;
    let s10 = textureLoad(shadow_tex, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), vec2<i32>(last)), 0).r;
    let s01 = textureLoad(shadow_tex, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), vec2<i32>(last)), 0).r;
    let s11 = textureLoad(shadow_tex, clamp(p + vec2<i32>(1, 1), vec2<i32>(0), vec2<i32>(last)), 0).r;
    return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    // ACES fit (Narkowicz).
    let a = 2.51; let b = 0.03; let cc = 2.43; let d = 0.59; let e = 0.14;
    return clamp((c * (a * c + b)) / (c * (cc * c + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn terrain_fs(in: TerrainOut) -> @location(0) vec4<f32> {
    let r = u.params.y - 1.0;
    let texel_world = 2.0 / r;
    let hl = h_bilinear(in.texel - vec2<f32>(1.0, 0.0));
    let hr = h_bilinear(in.texel + vec2<f32>(1.0, 0.0));
    let hd = h_bilinear(in.texel - vec2<f32>(0.0, 1.0));
    let hu = h_bilinear(in.texel + vec2<f32>(0.0, 1.0));
    let n = normalize(vec3<f32>((hl - hr) * u.params.x, 2.0 * texel_world, (hd - hu) * u.params.x));

    let h = h_bilinear(in.texel);
    let height01 = clamp((h - u.params.z) / max(u.params.w - u.params.z, 1e-6), 0.0, 1.0);
    let slope = 1.0 - n.y;

    let grass = vec3<f32>(0.20, 0.27, 0.12);
    let dry = vec3<f32>(0.42, 0.38, 0.26);
    let rock = vec3<f32>(0.34, 0.31, 0.29);
    let snow = vec3<f32>(0.92, 0.94, 0.97);
    var albedo = mix(grass, dry, smoothstep(0.25, 0.6, height01));
    albedo = mix(albedo, rock, smoothstep(0.18, 0.35, slope));
    albedo = mix(albedo, snow, smoothstep(0.72, 0.82, height01) * (1.0 - smoothstep(0.35, 0.55, slope)));

    var sun = max(dot(n, u.sun_dir.xyz), 0.0);
    if (u.sun_dir.w > 0.5) { sun *= shadow_bilinear(in.texel); }
    let sky_light = mix(vec3<f32>(0.30, 0.28, 0.25), vec3<f32>(0.45, 0.55, 0.70), n.y * 0.5 + 0.5);
    var color = albedo * (vec3<f32>(3.0, 2.8, 2.5) * sun + sky_light * 0.9);

    let view = in.world - u.cam_pos.xyz;
    let fog = 1.0 - exp(-length(view) * 0.12);
    color = mix(color, sky(normalize(view)), fog * 0.6);
    return vec4<f32>(tonemap(color), 1.0);
}

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> SkyOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var out: SkyOut;
    out.pos = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let far = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(far.xyz / far.w - u.cam_pos.xyz);
    return vec4<f32>(tonemap(sky(dir)), 1.0);
}
