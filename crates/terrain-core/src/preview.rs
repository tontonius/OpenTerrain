//! A small picture of the terrain, saved with the project.
//!
//! The one piece of computed data a project file holds: the heightfield the
//! editor showed when the project was saved, shrunk to [`PREVIEW_RES`] and
//! stored as a 16-bit greyscale PNG (base64 in the file). It lets an editor
//! show the terrain the moment a project opens, while the real result is
//! read from the cache or computed, and gives project lists a thumbnail. It
//! may be out of date (another tool may have edited the graph since), so it
//! is only ever a placeholder.

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::grid::Grid;

/// Samples per side of a saved preview (at most).
pub const PREVIEW_RES: u32 = 128;

/// A small heightfield saved with the project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectPreview {
    /// The node whose heightfield this is.
    pub node: String,
    /// Samples per side (the preview is square).
    pub res: u32,
    /// Lowest and highest height in metres: PNG values 0 and 65535.
    pub range_m: [f32; 2],
    /// The heights, a 16-bit greyscale PNG, base64.
    pub png: String,
}

impl ProjectPreview {
    /// A preview of `grid` (a square heightfield in metres) shown for `node`,
    /// resampled to at most [`PREVIEW_RES`] per side.
    pub fn new(node: &str, grid: &Grid) -> Result<Self> {
        Self::from_heights(node, &grid.data, grid.spec.width, grid.spec.height)
    }

    /// [`new`](Self::new) from row-major heights.
    pub fn from_heights(node: &str, heights: &[f32], width: u32, height: u32) -> Result<Self> {
        if width == 0 || width != height || heights.len() != (width * height) as usize {
            return Err(CoreError::Project("a preview needs a square heightfield".into()));
        }
        let res = width.min(PREVIEW_RES);
        let small = resample(heights, width, res);
        let (lo, hi) = small
            .iter()
            .filter(|v| v.is_finite())
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (0.0, 0.0) };
        let span = (hi - lo).max(f32::MIN_POSITIVE);
        let mut bytes = Vec::with_capacity(small.len() * 2);
        for v in &small {
            let v = if v.is_finite() { (v - lo) / span } else { 0.0 };
            let q = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            bytes.extend_from_slice(&q.to_be_bytes());
        }
        let png_err = |e: png::EncodingError| CoreError::Image(e.to_string());
        let mut out = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut out, res, res);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Sixteen);
            encoder.set_compression(png::Compression::High);
            encoder.set_filter(png::Filter::Adaptive);
            let mut writer = encoder.write_header().map_err(png_err)?;
            writer.write_image_data(&bytes).map_err(png_err)?;
        }
        Ok(Self {
            node: node.into(),
            res,
            range_m: [lo, hi],
            png: base64_encode(&out),
        })
    }

    /// The heights in metres, `res` × `res`, row-major.
    pub fn heights(&self) -> Result<Vec<f32>> {
        let bad = |why: &str| CoreError::Project(format!("project preview is damaged: {why}"));
        let bytes = base64_decode(&self.png).ok_or_else(|| bad("not base64"))?;
        let decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        let mut reader = decoder.read_info().map_err(|e| bad(&e.to_string()))?;
        let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| bad("too large"))?];
        let info = reader.next_frame(&mut buf).map_err(|e| bad(&e.to_string()))?;
        if info.width != self.res
            || info.height != self.res
            || info.color_type != png::ColorType::Grayscale
            || info.bit_depth != png::BitDepth::Sixteen
        {
            return Err(bad("unexpected image"));
        }
        let [lo, hi] = self.range_m;
        Ok(buf[..info.buffer_size()]
            .chunks_exact(2)
            .map(|b| lo + (hi - lo) * u16::from_be_bytes([b[0], b[1]]) as f32 / 65535.0)
            .collect())
    }
}

/// Bilinear resample of a square `n` × `n` grid to `m` × `m`, corners to
/// corners. Averages over the source cells each target sample covers
/// first when shrinking a lot, so fine detail doesn't alias.
fn resample(src: &[f32], n: u32, m: u32) -> Vec<f32> {
    if n == m {
        return src.to_vec();
    }
    let (n, m) = (n as usize, m as usize);
    // Box-filter down by a whole factor first.
    let factor = ((n - 1) / (m - 1).max(1)).max(1);
    let (src, n) = if factor > 1 {
        let k = n / factor;
        let mut out = vec![0.0; k * k];
        for y in 0..k {
            for x in 0..k {
                let mut sum = 0.0;
                for dy in 0..factor {
                    let row = (y * factor + dy) * n;
                    for dx in 0..factor {
                        sum += src[row + x * factor + dx];
                    }
                }
                out[y * k + x] = sum / (factor * factor) as f32;
            }
        }
        (std::borrow::Cow::Owned(out), k)
    } else {
        (std::borrow::Cow::Borrowed(src), n)
    };
    let scale = (n - 1) as f32 / (m - 1).max(1) as f32;
    let at = |x: usize, y: usize| src[y.min(n - 1) * n + x.min(n - 1)];
    let mut out = Vec::with_capacity(m * m);
    for y in 0..m {
        let fy = y as f32 * scale;
        let (y0, ty) = (fy as usize, fy.fract());
        for x in 0..m {
            let fx = x as f32 * scale;
            let (x0, tx) = (fx as usize, fx.fract());
            let top = at(x0, y0) * (1.0 - tx) + at(x0 + 1, y0) * tx;
            let bottom = at(x0, y0 + 1) * (1.0 - tx) + at(x0 + 1, y0 + 1) * tx;
            out.push(top * (1.0 - ty) + bottom * ty);
        }
    }
    out
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(BASE64[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.bytes().filter(|c| !c.is_ascii_whitespace()) {
        if c == b'=' {
            break;
        }
        let v = BASE64.iter().position(|&b| b == c)? as u32;
        acc = acc << 6 | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::GridSpec;

    #[test]
    fn a_preview_is_saved_with_the_project() {
        let reg = crate::node::NodeRegistry::new();
        let grid = Grid::from_fn(GridSpec::new(32, 32, [0.0, 0.0], [1.0, 1.0]), |x, y| (x * 100.0 + y) as f32);
        let mut project = crate::Project::default();
        // Without one, nothing is written.
        assert!(!project.to_json().unwrap().contains("preview"));
        project.preview = Some(ProjectPreview::new("n_0001", &grid).unwrap());
        let (json, _) = crate::Project::from_json(&project.to_json().unwrap(), &reg).unwrap();
        let (binary, _) = crate::Project::from_binary(&project.to_binary().unwrap(), &reg).unwrap();
        assert_eq!(json.preview, project.preview);
        assert_eq!(binary.preview, project.preview);
    }

    #[test]
    fn base64_round_trips() {
        for len in 0..10 {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 200) as u8).collect();
            assert_eq!(base64_decode(&base64_encode(&bytes)).unwrap(), bytes);
        }
        assert_eq!(base64_encode(b"Man"), "TWFu");
        assert_eq!(base64_encode(b"Ma"), "TWE=");
    }

    #[test]
    fn a_preview_keeps_the_shape_of_the_terrain() {
        let n = 1025;
        let spec = GridSpec::new(n, n, [0.0, 0.0], [1000.0, 1000.0]);
        let grid = Grid::from_fn(spec, |x, y| 200.0 + (800.0 * (x / 1000.0) * (y / 1000.0)) as f32);
        let p = ProjectPreview::new("n_0001", &grid).unwrap();
        assert_eq!(p.res, PREVIEW_RES);
        let h = p.heights().unwrap();
        assert_eq!(h.len(), (PREVIEW_RES * PREVIEW_RES) as usize);
        let last = h.len() - 1;
        assert!((h[0] - 200.0).abs() < 2.0, "{}", h[0]);
        assert!((h[last] - 1000.0).abs() < 8.0, "{}", h[last]);
        // Small grids are kept as they are.
        let small = Grid::filled(GridSpec::new(64, 64, [0.0, 0.0], [1.0, 1.0]), 5.0);
        let p = ProjectPreview::new("n", &small).unwrap();
        assert_eq!(p.res, 64);
        assert!(p.heights().unwrap().iter().all(|&v| v == 5.0));
        // Not square: refused.
        let wide = Grid::filled(GridSpec::new(8, 4, [0.0, 0.0], [1.0, 1.0]), 0.0);
        assert!(ProjectPreview::new("n", &wide).is_err());
    }
}
