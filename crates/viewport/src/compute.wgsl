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
@group(0) @binding(2) var shadow_out: texture_storage_2d<r32float, write>;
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
        if (light <= 0.0 || ray > shadow.size.z) { break; }
        dist += max(1.0, dist * 0.06);
    }
    textureStore(shadow_out, vec2<i32>(id.xy), vec4<f32>(light, 0.0, 0.0, 1.0));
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
