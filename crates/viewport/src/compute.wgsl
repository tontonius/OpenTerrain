// Compute passes: copy heights from a buffer, build the height mipmap, and
// compute the sun shadow map.

struct Dims {
    // Source width/height in texels.
    src: vec2<u32>,
    // Destination width/height in texels.
    dst: vec2<u32>,
};

// ---- buffer → mip 0 ----

@group(0) @binding(0) var<uniform> copy_dims: Dims;
@group(0) @binding(1) var<storage, read> copy_src: array<f32>;
@group(0) @binding(2) var copy_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn copy_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= copy_dims.dst.x || id.y >= copy_dims.dst.y) { return; }
    let v = copy_src[id.y * copy_dims.src.x + id.x];
    textureStore(copy_dst, vec2<i32>(id.xy), vec4<f32>(v, 0.0, 0.0, 1.0));
}

// ---- mip i-1 → mip i (2 × 2 average, edges repeated) ----

@group(0) @binding(0) var<uniform> mip_dims: Dims;
@group(0) @binding(1) var mip_src: texture_2d<f32>;
@group(0) @binding(2) var mip_dst: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn downsample_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= mip_dims.dst.x || id.y >= mip_dims.dst.y) { return; }
    let last = vec2<i32>(mip_dims.src) - 1;
    let p = vec2<i32>(id.xy) * 2;
    let s = textureLoad(mip_src, clamp(p, vec2<i32>(0), last), 0).r
        + textureLoad(mip_src, clamp(p + vec2<i32>(1, 0), vec2<i32>(0), last), 0).r
        + textureLoad(mip_src, clamp(p + vec2<i32>(0, 1), vec2<i32>(0), last), 0).r
        + textureLoad(mip_src, clamp(p + vec2<i32>(1, 1), vec2<i32>(0), last), 0).r;
    textureStore(mip_dst, vec2<i32>(id.xy), vec4<f32>(s * 0.25, 0.0, 0.0, 1.0));
}

// ---- sun shadow map ----

struct ShadowParams {
    // xyz: towards the sun.
    sun_dir: vec4<f32>,
    // x: heightmap resolution, y: texel size in metres, z: vertical
    // exaggeration, w: number of height mips.
    terrain: vec4<f32>,
    // x, y: shadow map size, z: highest possible ground in metres.
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow: ShadowParams;
@group(0) @binding(1) var shadow_heights: texture_2d<f32>;
// r: how lit the ground is, 0..1. g: the height (metres, exaggerated) above
// which the air over this texel sees the sun, for light shafts.
@group(0) @binding(2) var shadow_out: texture_storage_2d<rg32float, write>;
@group(0) @binding(3) var shadow_lin: sampler;

fn shadow_height(t: vec2<f32>, mip: f32) -> f32 {
    return textureSampleLevel(shadow_heights, shadow_lin, (t + 0.5) / shadow.terrain.x, mip).r;
}

// March towards the sun in growing steps, reading coarser mips further away.
// Soft: the closest the ray passes over the ground sets how lit the point is.
@compute @workgroup_size(8, 8)
fn shadow_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(shadow.size.xy);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let res = shadow.terrain.x;
    let t0 = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size) * res - 0.5;
    let ex = shadow.terrain.z;
    let texel_m = shadow.terrain.y;
    let dir_xz = shadow.sun_dir.xz;
    let len_xz = max(length(dir_xz), 1e-5);
    let step_dir = dir_xz / len_xz;
    // Metres risen per texel travelled.
    let rise = shadow.sun_dir.y / len_xz * texel_m;
    let h0 = shadow_height(t0, 0.0) * ex + 0.5;
    var light = 1.0;
    // Lowest height from which a ray towards the sun clears every ridge.
    var lit_above = h0 - 0.5;
    var dist = 1.0;
    let max_mip = shadow.terrain.w - 1.0;
    for (var i = 0; i < 96; i++) {
        let p = t0 + step_dir * dist;
        if (p.x < 0.0 || p.y < 0.0 || p.x > res - 1.0 || p.y > res - 1.0) { break; }
        let mip = clamp(log2(dist) - 3.0, 0.0, max_mip);
        let ground = shadow_height(p, mip) * ex;
        let ray = h0 + rise * dist;
        // Angular clearance, softened for a sun of about 1°.
        light = min(light, clamp((ray - ground) / (dist * texel_m * 0.02) + 0.5, 0.0, 1.0));
        lit_above = max(lit_above, ground - (ray - h0));
        // Nothing further along can stand higher than the highest ground.
        if (shadow.size.z - (ray - h0) < lit_above) { break; }
        dist += max(1.0, dist * 0.06);
    }
    textureStore(shadow_out, vec2<i32>(id.xy), vec4<f32>(light, lit_above, 0.0, 1.0));
}

// ---- sky visibility ----

// How much of the sky each point sees: in each of 16 directions, the
// highest horizon within a few hundred texels; a level surface under a
// horizon at elevation e sees cos²(e) of the cosine-weighted sky. Uses the
// shadow bindings (sun_dir unused).
@group(0) @binding(0) var<uniform> sky_params: ShadowParams;
@group(0) @binding(1) var sky_heights: texture_2d<f32>;
@group(0) @binding(2) var sky_out: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var sky_lin: sampler;

const SKY_DIRS: i32 = 16;

@compute @workgroup_size(8, 8)
fn sky_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<u32>(sky_params.size.xy);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let res = sky_params.terrain.x;
    let texel_m = sky_params.terrain.y;
    let ex = sky_params.terrain.z;
    let max_mip = sky_params.terrain.w - 1.0;
    let t0 = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size) * res - 0.5;
    // One output texel, in heightmap texels: the first step and the mip.
    let cell = res / f32(size.x);
    let h0 = textureSampleLevel(sky_heights, sky_lin, (t0 + 0.5) / res, log2(max(cell, 1.0))).r * ex;
    var vis = 0.0;
    for (var d = 0; d < SKY_DIRS; d++) {
        let a = (f32(d) + 0.5) / f32(SKY_DIRS) * 6.2831853;
        let dir = vec2<f32>(cos(a), sin(a));
        // Highest tangent of elevation seen so far.
        var horizon = 0.0;
        var dist = cell;
        for (var i = 0; i < 32; i++) {
            let p = t0 + dir * dist;
            if (p.x < 0.0 || p.y < 0.0 || p.x > res - 1.0 || p.y > res - 1.0) { break; }
            let mip = clamp(log2(dist * 0.25), 0.0, max_mip);
            let h = textureSampleLevel(sky_heights, sky_lin, (p + 0.5) / res, mip).r * ex;
            horizon = max(horizon, (h - h0) / (dist * texel_m));
            dist += max(cell, dist * 0.15);
        }
        // cos² of the horizon's elevation, from its tangent.
        vis += 1.0 / (1.0 + horizon * horizon);
    }
    textureStore(sky_out, vec2<i32>(id.xy), vec4<f32>(vis / f32(SKY_DIRS), 0.0, 0.0, 1.0));
}

// ---- erosion masks → one RGBA8 texture ----

struct PackParams {
    size: vec2<u32>,
    // Bit i set: channel i has a source buffer.
    present: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> pack: PackParams;
@group(0) @binding(1) var<storage, read> pack_r: array<f32>;
@group(0) @binding(2) var<storage, read> pack_g: array<f32>;
@group(0) @binding(3) var<storage, read> pack_b: array<f32>;
@group(0) @binding(4) var<storage, read> pack_a: array<f32>;
@group(0) @binding(5) var pack_dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn pack_cs(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= pack.size.x || id.y >= pack.size.y) { return; }
    let i = id.y * pack.size.x + id.x;
    var v = vec4<f32>(0.0);
    if ((pack.present & 1u) != 0u) { v.r = pack_r[i]; }
    if ((pack.present & 2u) != 0u) { v.g = pack_g[i]; }
    if ((pack.present & 4u) != 0u) { v.b = pack_b[i]; }
    if ((pack.present & 8u) != 0u) { v.a = pack_a[i]; }
    textureStore(pack_dst, vec2<i32>(id.xy), clamp(v, vec4<f32>(0.0), vec4<f32>(1.0)));
}
