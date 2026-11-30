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

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let up = clamp(dir.y, -1.0, 1.0);
    let sun_up = frame.sun_dir.y;
    let horizon = mix(vec3<f32>(0.95, 0.62, 0.42), vec3<f32>(0.66, 0.76, 0.90), smoothstep(0.0, 0.35, sun_up));
    let zenith = mix(vec3<f32>(0.16, 0.22, 0.42), vec3<f32>(0.12, 0.30, 0.68), smoothstep(0.0, 0.35, sun_up));
    var c = mix(horizon, zenith, pow(max(up, 0.0), 0.5));
    c = mix(c, horizon * 0.6, smoothstep(0.0, -0.3, up));
    let s = max(dot(normalize(dir), frame.sun_dir.xyz), 0.0);
    c += vec3<f32>(1.0, 0.86, 0.65) * (pow(s, 900.0) * 20.0 + pow(s, 24.0) * 0.25);
    return c;
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    // ACES fit (Narkowicz).
    let a = 2.51; let b = 0.03; let cc = 2.43; let d = 0.59; let e = 0.14;
    return clamp((c * (a * c + b)) / (c * (cc * c + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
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
    let e = exp2(floor(mip));
    let hl = height_at(in.t - vec2<f32>(e, 0.0), mip);
    let hr = height_at(in.t + vec2<f32>(e, 0.0), mip);
    let hd = height_at(in.t - vec2<f32>(0.0, e), mip);
    let hu = height_at(in.t + vec2<f32>(0.0, e), mip);
    let ex = frame.terrain.z;
    let n = normalize(vec3<f32>((hl - hr) * ex, 2.0 * e * frame.terrain.y, (hd - hu) * ex));

    let uv = (in.t + 0.5) / r;
    let h = in.world.y / max(ex, 1e-6);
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

    var sun = max(dot(n, frame.sun_dir.xyz), 0.0);
    if (frame.sun_dir.w > 0.5) {
        sun *= textureSampleLevel(shadow_tex, lin, uv, 0.0).r;
    }
    // Cavity: height against the surroundings (eight times coarser), as a
    // slope. Hollows and the foot of ledges see less sky; ridges and lips
    // catch a little more.
    let around = height_at(in.t, mip + 3.0);
    let here = height_at(in.t, mip);
    let cavity = mix(1.0, clamp(1.0 + 0.8 * (here - around) * ex / (8.0 * e * frame.terrain.y), 0.6, 1.1), frame.material.w);
    // Hemisphere sky light, dimmer in hollows. Bright enough that slopes
    // facing away from the sun read as blue-grey rather than black (sun to
    // sky about 5:1).
    let sky_light = mix(vec3<f32>(0.28, 0.27, 0.24), vec3<f32>(0.40, 0.50, 0.70), n.y * 0.5 + 0.5);
    let sun_color = vec3<f32>(2.9, 2.65, 2.3) * smoothstep(-0.02, 0.15, frame.sun_dir.y);
    var color = albedo * (sun_color * sun * mix(1.0, cavity, 0.3) + sky_light * (0.75 + 0.25 * n.y) * cavity);

    // A mask: its colours are values, so show them as they are with just
    // enough shading to see the landform (no tonemapping or haze).
    if (frame.heights.z > 1.5) {
        let shade = 0.78 + 0.22 * sun + 0.05 * n.y;
        return vec4<f32>(albedo * shade * mix(1.0, cavity, 0.5), 1.0);
    }

    // Water: the heightfield is the water surface here. Shallow water shows
    // the ground through a turquoise tint, deep water is dark blue; the sky
    // reflects at grazing angles and the sun glints.
    let wt = textureSampleLevel(water_tex, lin, uv, 0.0);
    if (wt.b > 0.02) {
        let depth = select(wt.r * 4.0, wt.g * 64.0, wt.r > 0.99);
        let wet = smoothstep(0.02, 0.5, wt.b);
        let to_eye = normalize(frame.cam_pos.xyz - in.world);
        let up = vec3<f32>(0.0, 1.0, 0.0);
        let tint = mix(vec3<f32>(0.07, 0.30, 0.33), vec3<f32>(0.015, 0.07, 0.13), 1.0 - exp(-depth / 10.0));
        let light = sun_color * sun * 0.35 + sky_light * 0.9;
        let body = mix(color, tint * light, 1.0 - exp(-depth / 1.5));
        let fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(to_eye, up), 0.0), 5.0);
        let refl = sky(reflect(-to_eye, up));
        let half_v = normalize(frame.sun_dir.xyz + to_eye);
        let glint = sun_color * pow(max(dot(up, half_v), 0.0), 600.0) * 3.0 * sun;
        let water = mix(body, refl, fresnel * smoothstep(0.0, 0.4, depth)) + glint;
        color = mix(color, water, wet);
    }

    // Aerial perspective: haze towards the sky colour with distance.
    let view = in.world - frame.cam_pos.xyz;
    let dist = length(view) / max(frame.heights.w, 1.0);
    // Thicker low down, thinner higher up.
    let density = 0.14 * exp(-max(in.world.y, 0.0) / max(frame.heights.y * frame.terrain.z, 1.0));
    let haze = 1.0 - exp(-dist * density);
    color = mix(color, sky(normalize(view)) * 0.85, haze);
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
    // Reversed depth: the sky sits at the far plane, depth 0.
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    let far = frame.inv_view_proj * vec4<f32>(in.ndc, 0.0001, 1.0);
    let dir = normalize(far.xyz / far.w - frame.cam_pos.xyz);
    return vec4<f32>(tonemap(sky(dir)), 1.0);
}
