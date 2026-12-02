// After the terrain and sky are drawn to an HDR target: bloom, then
// tonemapping to the screen.
//
// Bloom (after Jimenez, "Next Generation Post Processing in Call of Duty:
// Advanced Warfare", 2014): the image is halved again and again with a
// 13-tap filter, then each level is blurred up with a tent filter and added
// to the one above. Mixed back in at a few percent, it gives bright light
// the soft glare a camera lens does.

struct Post {
    // xy: one texel of the source, in uv. z: 1 on the first halving (the
    // full image, whose brightest light is capped to keep the glare from
    // flaring). w: the tent filter's radius, in source texels.
    texel: vec4<f32>,
};

struct Composite {
    // x: bloom strength (0 for none), y: tonemapping (0 none, for masks
    // shown flat; 1 AgX; 2 the older ACES fit), z: bloom levels summed.
    settings: vec4<f32>,
};

@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var post_lin: sampler;

@group(0) @binding(5) var<uniform> composite: Composite;
@group(0) @binding(3) var hdr: texture_2d<f32>;
@group(0) @binding(4) var bloom: texture_2d<f32>;

// Light brighter than this (exposed) adds no more glare: the sun's disc is
// thousands of times brighter than the sky and would wash out the frame.
const BLOOM_CAP: f32 = 2000.0;

struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn fullscreen_vs(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var out: Out;
    out.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    return out;
}

fn tap(uv: vec2<f32>, dx: f32, dy: f32) -> vec3<f32> {
    let c = textureSampleLevel(src, post_lin, uv + vec2<f32>(dx, dy) * post.texel.xy, 0.0).rgb;
    if (post.texel.z > 0.5) {
        return min(c, vec3<f32>(BLOOM_CAP));
    }
    return c;
}

@fragment
fn downsample_fs(in: Out) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let a = tap(uv, -2.0, 2.0);
    let b = tap(uv, 0.0, 2.0);
    let c = tap(uv, 2.0, 2.0);
    let d = tap(uv, -2.0, 0.0);
    let e = tap(uv, 0.0, 0.0);
    let f = tap(uv, 2.0, 0.0);
    let g = tap(uv, -2.0, -2.0);
    let h = tap(uv, 0.0, -2.0);
    let i = tap(uv, 2.0, -2.0);
    let j = tap(uv, -1.0, 1.0);
    let k = tap(uv, 1.0, 1.0);
    let l = tap(uv, -1.0, -1.0);
    let m = tap(uv, 1.0, -1.0);
    let sum = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    return vec4<f32>(sum, 1.0);
}

// Added onto the next larger level (the pipeline blends One + One).
@fragment
fn upsample_fs(in: Out) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let r = post.texel.w;
    let sum = tap(uv, 0.0, 0.0) * 4.0
        + (tap(uv, 0.0, r) + tap(uv, -r, 0.0) + tap(uv, r, 0.0) + tap(uv, 0.0, -r)) * 2.0
        + tap(uv, -r, r) + tap(uv, r, r) + tap(uv, -r, -r) + tap(uv, r, -r);
    return vec4<f32>(sum / 16.0, 1.0);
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

fn agx(c: vec3<f32>) -> vec3<f32> {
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

// ACES fit (Narkowicz): punchier, but clips bright light to white.
fn aces(c: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let cc = 2.43; let d = 0.59; let e = 0.14;
    return clamp((c * (a * c + b)) / (c * (cc * c + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn composite_fs(in: Out) -> @location(0) vec4<f32> {
    var c = textureSampleLevel(hdr, post_lin, in.uv, 0.0).rgb;
    let strength = composite.settings.x;
    if (strength > 0.0) {
        let glare = textureSampleLevel(bloom, post_lin, in.uv, 0.0).rgb / max(composite.settings.z, 1.0);
        c = mix(c, glare, strength);
    }
    let mode = composite.settings.y;
    if (mode > 1.5) {
        c = aces(c);
    } else if (mode > 0.5) {
        c = agx(c);
    }
    // Dither below one step of the 8-bit screen, so smooth skies don't band.
    let n = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    let srgb = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)) + (n - 0.5) / 255.0;
    return vec4<f32>(pow(max(srgb, vec3<f32>(0.0)), vec3<f32>(2.2)), 1.0);
}
