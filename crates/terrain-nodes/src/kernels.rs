//! GLSL compute kernels of the node library (sources in `shaders/`), one per
//! node family. See `shaders/README.md` for the conventions.

use terrain_core::gpu::{self, COMMON_GLSL, Kernel};

const HASH_GLSL: &str = include_str!("../../../shaders/common/hash.glsl");
const NOISE_GLSL: &str = include_str!("../../../shaders/common/noise.glsl");

/// Every noise node.
pub const NOISE: Kernel = Kernel {
    name: "noise",
    parts: &[
        COMMON_GLSL,
        HASH_GLSL,
        NOISE_GLSL,
        include_str!("../../../shaders/noise.comp"),
    ],
};

/// Blur/Sharpen blending, Transform and Warp.
pub const ADJUST: Kernel = Kernel {
    name: "adjust",
    parts: &[
        COMMON_GLSL,
        HASH_GLSL,
        NOISE_GLSL,
        include_str!("../../../shaders/adjust.comp"),
    ],
};

/// Slope, Aspect and Curvature masks.
pub const DATA: Kernel = Kernel {
    name: "data",
    parts: &[COMMON_GLSL, include_str!("../../../shaders/data.comp")],
};

/// Thermal erosion.
pub const THERMAL: Kernel = Kernel {
    name: "thermal",
    parts: &[COMMON_GLSL, include_str!("../../../shaders/thermal.comp")],
};

/// Sediments: pour and settle loose material (OpenTerrain).
pub const SEDIMENTS: Kernel = Kernel {
    name: "sediments",
    parts: &[COMMON_GLSL, include_str!("../../../shaders/sediments.comp")],
};

/// Fluvial erosion over rock strata (OpenTerrain).
pub const FLUVIAL: Kernel = Kernel {
    name: "fluvial",
    parts: &[COMMON_GLSL, include_str!("../../../shaders/fluvial.comp")],
};

/// Multi-scale erosion (OpenTerrain, after Schott et al. 2024).
pub const MULTISCALE: Kernel = Kernel {
    name: "multiscale",
    parts: &[COMMON_GLSL, include_str!("../../../shaders/multiscale.comp")],
};

/// Stochastic transport erosion (OpenTerrain). WGSL, for its atomics; only
/// GPU devices that take WGSL kernels (`terrain-wgpu`) can run it.
pub const TRANSPORT: Kernel = Kernel {
    name: "wgsl.transport",
    parts: &[include_str!("../../../shaders/transport.wgsl")],
};

/// Every kernel the app uses, core ones included (to compile them all at
/// start-up and in self-tests).
pub fn all() -> Vec<Kernel> {
    let mut all = gpu::KERNELS.to_vec();
    all.extend([NOISE, ADJUST, DATA, THERMAL, SEDIMENTS, FLUVIAL, MULTISCALE, TRANSPORT]);
    all
}
