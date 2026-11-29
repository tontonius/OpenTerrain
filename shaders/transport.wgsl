// Erosion by stochastic geomorphological transport: the GPU version of
// crates/terrain-sim/src/erosion/transport.rs (the CPU reference; see it for
// the method). One pass per dispatch, chosen by u[4]; 64 invocations per
// group, one per cell (or per particle, or per output sample).
//
// Bindings: 0 state (FIELDS × n floats), 1 particle sums (8 × n atomic i32,
// fixed point), 2 strength, 3 hardness, 4 uplift (optional masks),
// 5 full-resolution terrain and 6 output (output pass only).
//
// u[0], u[1] simulation grid; u[2] particles; u[3] time step; u[4] pass:
//   0 slope, 1 particles, 2 resolve, 3 erode, 4 slump, 5 output,
//   6 debris particles;
// u[5] output kind (0 height, 1 flow, 2 wear, 3 deposition, 4 sediment);
// u[6..8] strength, hardness, uplift connected; u[9] longest walk;
// u[10] seed; u[11], u[12] output grid; u[13] debris viscosity and u[14] one
// over the debris-active seconds per step (f32 bits); u[15] debris on.
// f[0], f[1] cell size; f[2] friction; f[3] evaporation; f[4] deposition;
// f[5] erosion per step per Pa²; f[6] step in seconds; f[7] rain (m/s);
// f[8] filter β; f[9] uplift per step; f[10] tan(repose); f[11] particle area;
// f[12] landslide per step; f[13], f[14] debris erosion and deposition times
// the debris-active seconds; f[15] yield stress over density.

struct Params {
    u: array<u32, 16>,
    f: array<f32, 16>,
};

var<immediate> pc: Params;

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read> strength_mask: array<f32>;
@group(0) @binding(3) var<storage, read> hardness_mask: array<f32>;
@group(0) @binding(4) var<storage, read> uplift_mask: array<f32>;
@group(0) @binding(5) var<storage, read> full_terrain: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

const Z: u32 = 0u;
const Z_TMP: u32 = 1u;
const VX: u32 = 2u;
const VY: u32 = 3u;
const HF: u32 = 4u;
const HS: u32 = 5u;
const E: u32 = 6u;
const GX: u32 = 7u;
const GY: u32 = 8u;
const Z0: u32 = 9u;
const VDX: u32 = 10u;
const VDY: u32 = 11u;
const HD: u32 = 12u;
const ED: u32 = 13u;
const DD: u32 = 14u;

const WATER_SCALE: f32 = 256.0;
const MOMENTUM_SCALE: f32 = 4096.0;
const SEDIMENT_SCALE: f32 = 2097152.0;
const DEBRIS_SCALE: f32 = 2097152.0;
const DEBRIS_MOMENTUM_SCALE: f32 = 65536.0;
const VMIN: f32 = 0.01;
const HMIN: f32 = 1.0e-3;
const EPS: f32 = 1.0e-3;
const MAX_SOURCE_M: f32 = 0.5;
const SLUMP_RATE: f32 = 0.08;
const G: f32 = 9.81;
const RHO_WATER: f32 = 1000.0;
const WEAR_HALF_M: f32 = 30.0;
const DEPOSITION_HALF_M: f32 = 10.0;
const OFFSETS = array<vec2<i32>, 8>(
    vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1),
    vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1), vec2<i32>(1, 1)
);

fn width() -> u32 { return pc.u[0]; }
fn height() -> u32 { return pc.u[1]; }
fn cells() -> u32 { return pc.u[0] * pc.u[1]; }

fn field(f: u32, i: u32) -> f32 {
    return state[f * cells() + i];
}

fn set_field(f: u32, i: u32, v: f32) {
    state[f * cells() + i] = v;
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn unit(v: u32) -> f32 {
    return f32(pcg(v) >> 8u) * (1.0 / 16777216.0);
}

fn sample(f: u32, xy: vec2<f32>) -> f32 {
    let w = width();
    let h = height();
    let p = clamp(xy, vec2<f32>(0.0), vec2<f32>(f32(w - 1u), f32(h - 1u)));
    let x0 = u32(floor(p.x));
    let y0 = u32(floor(p.y));
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let t = p - vec2<f32>(f32(x0), f32(y0));
    let a00 = field(f, y0 * w + x0);
    let a10 = field(f, y0 * w + x1);
    let a01 = field(f, y1 * w + x0);
    let a11 = field(f, y1 * w + x1);
    let a = a00 + (a10 - a00) * t.x;
    let b = a01 + (a11 - a01) * t.x;
    return a + (b - a) * t.y;
}

fn is_edge(i: u32) -> bool {
    let x = i % width();
    let y = i / width();
    return x == 0u || y == 0u || x + 1u == width() || y + 1u == height();
}

// Attenuation averaged over one cell of decay exponent a: (1 − e^−a)/a.
fn cell_average(a: f32) -> f32 {
    if (a < 1.0e-4) {
        return 1.0 - 0.5 * a;
    }
    return (1.0 - exp(-a)) / a;
}

fn quantize(v: f32, scale: f32) -> i32 {
    return i32(round(v * scale));
}

fn slope_pass(i: u32) {
    let w = width();
    let h = height();
    let x = i % w;
    let y = i / w;
    let xl = select(x - 1u, 0u, x == 0u);
    let xr = min(x + 1u, w - 1u);
    let yd = select(y - 1u, 0u, y == 0u);
    let yu = min(y + 1u, h - 1u);
    let gx = (field(Z, y * w + xr) - field(Z, y * w + xl)) / (f32(xr - xl) * pc.f[0]);
    let gy = (field(Z, yu * w + x) - field(Z, yd * w + x)) / (f32(yu - yd) * pc.f[1]);
    set_field(GX, i, gx);
    set_field(GY, i, gy);
}

fn viscosity() -> f32 { return bitcast<f32>(pc.u[13]); }
fn inv_debris_t() -> f32 { return bitcast<f32>(pc.u[14]); }
fn debris_on() -> bool { return pc.u[15] != 0u; }

// Debris shear τ_d (Eq. 8) and excess stress g·h·|∇z| − τ_d, over density.
fn debris_stress(hd: f32, speed: f32, slope: f32) -> vec2<f32> {
    let tau = pc.f[15] + G * hd * pc.f[10] + viscosity() * speed / hd;
    return vec2<f32>(tau, G * hd * slope - tau);
}

// Debris particles: see debris_particles in the CPU reference.
fn debris_particle_pass(p: u32) {
    let n = cells();
    let w = width();
    let key = pc.u[10] ^ pcg((pc.u[3] * 0x9e3779b9u) ^ p) ^ 0xbb67ae85u;
    var pos = vec2<f32>(unit(key) * f32(w - 1u), unit(key ^ 0x6a09e667u) * f32(height() - 1u));
    let sd = min(sample(ED, pos), MAX_SOURCE_M);
    if (sd <= 0.0) {
        return;
    }
    let kdd = pc.f[14] * inv_debris_t();
    var u = vec2<f32>(sample(VDX, pos), sample(VDY, pos));
    var md = 1.0;
    // Cell + 1 of a slab still carrying debris (0: none); see the CPU code.
    var stranded = 0u;
    for (var step = 0u; step < pc.u[9]; step++) {
        let c = floor(pos + 0.5);
        if (c.x < 0.0 || c.y < 0.0 || c.x >= f32(w) || c.y >= f32(height())) {
            stranded = 0u;
            break;
        }
        let k = u32(c.y) * w + u32(c.x);
        stranded = k + 1u;
        let g = vec2<f32>(sample(GX, pos), sample(GY, pos));
        let gl = sqrt(g.x * g.x + g.y * g.y);
        let speed = sqrt(u.x * u.x + u.y * u.y);
        var dir: vec2<f32>;
        if (speed > VMIN) {
            dir = u / speed;
        } else {
            if (gl < 1.0e-6) {
                break;
            }
            dir = -g / gl;
        }
        let h = max(max(sample(HD, pos), sd * md), HMIN);
        let st = debris_stress(h, speed, gl);
        let us = max(speed, VMIN);
        let steep = gl > pc.f[10];
        var ad = 0.0;
        if (!steep) {
            ad = pc.f[0] * kdd * max(-st.y, 0.0) / (h * us * us);
        }
        let m = sd * md;
        atomicAdd(&sums[4u * n + k], quantize(m, DEBRIS_SCALE));
        atomicAdd(&sums[5u * n + k], quantize(m * u.x, DEBRIS_MOMENTUM_SCALE));
        atomicAdd(&sums[6u * n + k], quantize(m * u.y, DEBRIS_MOMENTUM_SCALE));
        var energy = speed * speed + 2.0 * pc.f[0] * (-G * (g.x * dir.x + g.y * dir.y) - st.x / h);
        if (steep) {
            energy = max(energy, 0.0);
        }
        let kept = md * exp(-ad);
        if (kept < EPS || (energy <= 0.0 && !steep)) {
            atomicAdd(&sums[7u * n + k], quantize(m, DEBRIS_SCALE));
            stranded = 0u;
            break;
        }
        atomicAdd(&sums[7u * n + k], quantize(m - sd * kept, DEBRIS_SCALE));
        md = kept;
        let turn = pc.f[0] / max(speed, 1.0);
        let nd = vec2<f32>(dir.x * speed - G * g.x * turn, dir.y * speed - G * g.y * turn);
        let nl = max(sqrt(nd.x * nd.x + nd.y * nd.y), 1.0e-6);
        let ns = sqrt(energy);
        u = vec2<f32>(nd.x / nl * ns, nd.y / nl * ns);
        pos += dir;
    }
    if (stranded > 0u) {
        atomicAdd(&sums[7u * n + stranded - 1u], quantize(sd * md, DEBRIS_SCALE));
    }
}

fn particle_pass(p: u32) {
    let n = cells();
    let w = width();
    let key = pc.u[10] ^ pcg((pc.u[3] * 0x9e3779b9u) ^ p);
    var pos = vec2<f32>(unit(key) * f32(w - 1u), unit(key ^ 0x6a09e667u) * f32(height() - 1u));
    let sx = -G * sample(GX, pos);
    let sy = -G * sample(GY, pos);
    let ss = min(sample(E, pos), MAX_SOURCE_M);
    var mw = 1.0;
    var mv = 1.0;
    var ms = 1.0;
    for (var step = 0u; step < pc.u[9]; step++) {
        let c = floor(pos + 0.5);
        if (c.x < 0.0 || c.y < 0.0 || c.x >= f32(w) || c.y >= f32(height())) {
            break;
        }
        let k = u32(c.y) * w + u32(c.x);
        let v = vec2<f32>(sample(VX, pos), sample(VY, pos));
        var speed = length(v);
        var dir: vec2<f32>;
        if (speed > VMIN) {
            dir = v / speed;
        } else {
            let g = vec2<f32>(sample(GX, pos), sample(GY, pos));
            let gl = length(g);
            if (gl < 1.0e-6) {
                break;
            }
            dir = -g / gl;
        }
        speed = max(speed, VMIN);
        let hf = max(sample(HF, pos), HMIN);
        let aw = pc.f[0] * pc.f[3] / speed;
        let av = pc.f[0] * pc.f[2] / (8.0 * hf);
        let as_ = pc.f[0] * pc.f[4] / (hf * speed);
        let cw = mw * cell_average(aw);
        let cv = mv * cell_average(av);
        let cs = ms * cell_average(as_);
        atomicAdd(&sums[k], quantize(cw, WATER_SCALE));
        atomicAdd(&sums[n + k], quantize(sx * cv, MOMENTUM_SCALE));
        atomicAdd(&sums[2u * n + k], quantize(sy * cv, MOMENTUM_SCALE));
        atomicAdd(&sums[3u * n + k], quantize(ss * cs, SEDIMENT_SCALE));
        mw *= exp(-aw);
        mv *= exp(-av);
        ms *= exp(-as_);
        if (mw < EPS && mv < EPS && ms < EPS) {
            break;
        }
        pos += dir;
    }
}

fn resolve_pass(i: u32) {
    let n = cells();
    let base = pc.f[11] / pc.f[0];
    let p = vec2<f32>(
        f32(atomicExchange(&sums[n + i], 0)) / MOMENTUM_SCALE * base,
        f32(atomicExchange(&sums[2u * n + i], 0)) / MOMENTUM_SCALE * base
    );
    let pl = length(p);
    var nv = vec2<f32>(0.0);
    if (pl > 0.0) {
        let d = p / pl;
        nv = d * sqrt(pl / (abs(d.x) + abs(d.y)));
    }
    let outflow = max(abs(nv.x) + abs(nv.y), VMIN);
    let hf = f32(atomicExchange(&sums[i], 0)) / WATER_SCALE * base / outflow * pc.f[7];
    let hs = f32(atomicExchange(&sums[3u * n + i], 0)) / SEDIMENT_SCALE * base / outflow / pc.f[6];
    let b = pc.f[8];
    set_field(HF, i, field(HF, i) + b * (hf - field(HF, i)));
    set_field(VX, i, field(VX, i) + b * (nv.x - field(VX, i)));
    set_field(VY, i, field(VY, i) + b * (nv.y - field(VY, i)));
    set_field(HS, i, field(HS, i) + b * (hs - field(HS, i)));
    if (debris_on()) {
        let m = f32(atomicExchange(&sums[4u * n + i], 0)) / DEBRIS_SCALE;
        let mx = f32(atomicExchange(&sums[5u * n + i], 0));
        let my = f32(atomicExchange(&sums[6u * n + i], 0));
        var dv = vec2<f32>(0.0);
        if (m > 0.0) {
            dv = vec2<f32>(mx / DEBRIS_MOMENTUM_SCALE / m, my / DEBRIS_MOMENTUM_SCALE / m);
        }
        let dout = max(abs(dv.x) + abs(dv.y), VMIN);
        let hd = m * base / dout * inv_debris_t();
        set_field(VDX, i, field(VDX, i) + b * (dv.x - field(VDX, i)));
        set_field(VDY, i, field(VDY, i) + b * (dv.y - field(VDY, i)));
        set_field(HD, i, field(HD, i) + b * (hd - field(HD, i)));
        let settled = f32(atomicExchange(&sums[7u * n + i], 0)) / DEBRIS_SCALE;
        set_field(DD, i, settled * pc.f[11] / (pc.f[0] * pc.f[1]));
    }
}

fn erode_pass(i: u32) {
    let z = field(Z, i);
    if (is_edge(i)) {
        set_field(Z_TMP, i, z);
        set_field(E, i, 0.0);
        set_field(ED, i, 0.0);
        return;
    }
    let vx = field(VX, i);
    let vy = field(VY, i);
    let tau = pc.f[2] / 8.0 * RHO_WATER * (vx * vx + vy * vy);
    let hard = select(0.0, clamp(hardness_mask[i], 0.0, 1.0), pc.u[7] != 0u);
    let soft = 1.0 - 0.9 * hard;
    let eroded = min(pc.f[5] * tau * tau * soft, MAX_SOURCE_M);
    let hf = max(field(HF, i), HMIN);
    let deposited: f32 = min(pc.f[4] * field(HS, i) / hf * pc.f[6], MAX_SOURCE_M);
    let uplift = pc.f[9] * select(1.0, uplift_mask[i], pc.u[8] != 0u);
    let strength = select(1.0, clamp(strength_mask[i], 0.0, 1.0), pc.u[6] != 0u);
    var debris_out = 0.0;
    var debris_in = 0.0;
    if (debris_on()) {
        let gx = field(GX, i);
        let gy = field(GY, i);
        let slope = sqrt(gx * gx + gy * gy);
        let landslide = pc.f[12] * max(slope - pc.f[10], 0.0) * soft;
        let hd = max(field(HD, i), HMIN);
        let dvx = field(VDX, i);
        let dvy = field(VDY, i);
        let speed = max(sqrt(dvx * dvx + dvy * dvy), VMIN);
        let st = debris_stress(hd, speed, slope);
        let scour = pc.f[13] * max(st.y, 0.0) / speed * soft;
        debris_out = min(landslide + scour, MAX_SOURCE_M);
        debris_in = field(DD, i);
    }
    // No new pits or spikes (see erode in the CPU reference).
    let w = i32(width());
    let x = i32(i) % w;
    let y = i32(i) / w;
    var lo = 3.4028235e38;
    for (var k = 0u; k < 8u; k++) {
        let q = vec2<i32>(x, y) + OFFSETS[k];
        lo = min(lo, field(Z, u32(q.y * w + q.x)));
    }
    let floor_z = min(lo, z);
    var e = eroded;
    let dep = deposited;
    var next = z + strength * (uplift - e + dep - debris_out + debris_in);
    let outs = e + debris_out;
    if (next < floor_z && outs > 0.0 && strength > 0.0) {
        let keep = clamp((outs - (floor_z - next) / strength) / outs, 0.0, 1.0);
        e *= keep;
        debris_out *= keep;
        next = z + strength * (uplift - e + dep - debris_out + debris_in);
    }
    set_field(Z_TMP, i, next);
    set_field(E, i, e * strength);
    set_field(ED, i, debris_out * strength);
}

fn slump_pass(i: u32) {
    let zi = field(Z_TMP, i);
    if (is_edge(i) || debris_on()) {
        set_field(Z, i, zi);
        return;
    }
    let w = i32(width());
    let x = i32(i) % w;
    let y = i32(i) / w;
    let diag = sqrt(pc.f[0] * pc.f[0] + pc.f[1] * pc.f[1]);
    var d = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let q = vec2<i32>(x, y) + OFFSETS[k];
        let zj = field(Z_TMP, u32(q.y * w + q.x));
        var dist = diag;
        if (k < 2u) { dist = pc.f[0]; } else if (k < 4u) { dist = pc.f[1]; }
        let weight = select(1.0 / 3.0, 2.0 / 3.0, k < 4u) * SLUMP_RATE;
        let outflow = max(zi - zj - pc.f[10] * dist, 0.0);
        let inflow = max(zj - zi - pc.f[10] * dist, 0.0);
        d += weight * (inflow - outflow);
    }
    set_field(Z, i, zi + d);
}

fn log_mm_to_m(v: f32) -> f32 {
    return clamp(log(max(v, 1.0e-3) / 1.0e-3) / log(10.0) / 3.0, 0.0, 1.0);
}

// Output sample i of the output grid (u[11] × u[12]), from the simulation
// grid by bilinear sampling (the same grid when they match).
fn output_pass(i: u32) {
    let ow = pc.u[11];
    let oh = pc.u[12];
    let ox = i % ow;
    let oy = i / ow;
    let pos = vec2<f32>(
        select(0.0, f32(ox) * f32(width() - 1u) / f32(ow - 1u), ow > 1u),
        select(0.0, f32(oy) * f32(height() - 1u) / f32(oh - 1u), oh > 1u)
    );
    let change = sample(Z, pos) - sample(Z0, pos);
    let kind = pc.u[5];
    var v = 0.0;
    if (kind == 0u) {
        v = full_terrain[i] + change;
    } else if (kind == 1u) {
        v = log_mm_to_m(sample(HF, pos));
    } else if (kind == 2u) {
        let wear = max(-change, 0.0);
        v = wear / (WEAR_HALF_M + wear);
    } else if (kind == 3u) {
        let dep = max(change, 0.0);
        v = dep / (DEPOSITION_HALF_M + dep);
    } else {
        v = log_mm_to_m(sample(HS, pos) * 1.0e3);
    }
    out[i] = v;
}

@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    // Long 1-D dispatches wrap onto y (see Gpu::dispatch_lines).
    let i = id.x + id.y * groups.x * 64u;
    let pass_id = pc.u[4];
    if (pass_id == 1u) {
        if (i < pc.u[2]) { particle_pass(i); }
        return;
    }
    if (pass_id == 6u) {
        if (i < pc.u[2]) { debris_particle_pass(i); }
        return;
    }
    if (pass_id == 5u) {
        if (i < pc.u[11] * pc.u[12]) { output_pass(i); }
        return;
    }
    if (i >= cells()) {
        return;
    }
    if (pass_id == 0u) {
        slope_pass(i);
    } else if (pass_id == 2u) {
        resolve_pass(i);
    } else if (pass_id == 3u) {
        erode_pass(i);
    } else {
        slump_pass(i);
    }
}
