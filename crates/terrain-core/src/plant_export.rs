//! Versioned attributed output; legacy point serializers are untouched.
use crate::error::Result;
use crate::export::ExportFormat;
use crate::points::PointSet;
use crate::{CoreError, EvalOptions};
use serde::{Deserialize, Serialize};
use std::io::{BufWriter, Write};
use std::path::Path;

pub const ENCODING: &str = "LibreTerrain attributed plants v2; world metres; hex u64 identity; physical size overrides uniform scale";
pub const COLUMNS: [&str; 13] = [
    "x",
    "y",
    "z",
    "rotation_deg",
    "scale",
    "species",
    "id",
    "age_yr",
    "height_m",
    "canopy_radius_m",
    "health",
    "wind_stiffness",
    "size_factor",
];
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PointSchema {
    pub instance_layout: crate::instances::InstanceSettings,
    pub version: u32,
    pub columns: Vec<String>,
    pub id_encoding: String,
    pub nominal_asset: NominalAsset,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NominalAsset {
    pub height_m: f32,
    pub canopy_radius_m: f32,
    pub pivot: String,
}
impl Default for PointSchema {
    fn default() -> Self {
        Self {
            instance_layout: Default::default(),
            version: 2,
            columns: COLUMNS.iter().map(|s| s.to_string()).collect(),
            id_encoding: "hex_u64".into(),
            nominal_asset: NominalAsset {
                height_m: 1.,
                canopy_radius_m: 0.3,
                pivot: "base".into(),
            },
        }
    }
}
fn error(s: &str) -> CoreError {
    CoreError::Project(s.into())
}
fn cancelled(opts: &EvalOptions) -> Result<()> {
    if opts
        .cancel
        .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
    {
        Err(CoreError::Cancelled)
    } else {
        Ok(())
    }
}
pub fn write(points: &PointSet, format: ExportFormat, path: &Path, opts: &EvalOptions) -> Result<()> {
    points.validate()?;
    if points.iter().any(|p| p.scale <= 0.) {
        return Err(error("attributed point scale must be positive"));
    }
    if points.len() > 2_000_000 {
        return Err(error("attributed export exceeds two million records"));
    }
    if points
        .species
        .iter()
        .any(|s| s.is_empty() || s.contains([',', '\n', '\r', '"']))
    {
        return Err(error(
            "attributed species IDs must be nonempty and contain no CSV separators",
        ));
    }
    let mut order: Vec<_> = (0..points.len()).collect();
    order.sort_unstable_by_key(|&i| points.stable_id_at(i));
    if order
        .windows(2)
        .any(|w| points.stable_id_at(w[0]) == points.stable_id_at(w[1]))
    {
        return Err(error("duplicate attributed point identity"));
    }
    cancelled(opts)?;
    let result = (|| {
        let mut file = BufWriter::new(std::fs::File::create(path)?);
        if format == ExportFormat::ExrPoints {
            write_exr(points, &order, &mut file, opts)?;
        } else {
            if format == ExportFormat::CsvAttributed {
                writeln!(file, "{}", COLUMNS.join(","))?;
            } else {
                write!(
                    file,
                    "{{\"generator\":\"LibreTerrain\",\"version\":2,\"columns\":{},\"species\":{},\"count\":{},\"points\":[",
                    serde_json::to_string(&COLUMNS)?,
                    serde_json::to_string(&points.species)?,
                    points.len()
                )?;
            }
            for (n, &i) in order.iter().enumerate() {
                if n.is_multiple_of(256) {
                    cancelled(opts)?;
                    if let Some(report) = opts.progress {
                        report(n as f32 / points.len().max(1) as f32);
                    }
                }
                let p = points.get(i);
                let a = points.attributes_at(i);
                let values = [
                    a.and_then(|a| a.age_yr),
                    a.and_then(|a| a.height_m),
                    a.and_then(|a| a.canopy_radius_m),
                    a.and_then(|a| a.health),
                    a.and_then(|a| a.wind_stiffness),
                    a.and_then(|a| a.size_factor),
                ];
                if format == ExportFormat::CsvAttributed {
                    write!(
                        file,
                        "{},{},{},{},{},{},{:016x}",
                        p.x_m,
                        p.y_m,
                        p.z_m,
                        p.rotation_deg,
                        p.scale,
                        points.species_of(i),
                        points.stable_id_at(i)
                    )?;
                    for value in values {
                        write!(file, ",{}", value.map_or_else(String::new, |v| v.to_string()))?;
                    }
                    writeln!(file)?;
                } else {
                    if n > 0 {
                        write!(file, ",")?;
                    }
                    let row = serde_json::json!([
                        p.x_m,
                        p.y_m,
                        p.z_m,
                        p.rotation_deg,
                        p.scale,
                        points.species_of(i),
                        format!("{:016x}", points.stable_id_at(i)),
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                        values[4],
                        values[5]
                    ]);
                    serde_json::to_writer(&mut file, &row)?;
                }
            }
            if format == ExportFormat::JsonAttributed {
                writeln!(file, "]}}")?;
            }
        }
        cancelled(opts)?;
        file.flush()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    result
}

const CHANNELS: [(&str, bool); 16] = [
    ("Age", false),
    ("Health", false),
    ("Height", false),
    ("IdHi", true),
    ("IdLo", true),
    ("Known", true),
    ("Radius", false),
    ("Scale", false),
    ("Size", false),
    ("Species", true),
    ("Valid", true),
    ("Wind", false),
    ("X", false),
    ("Y", false),
    ("Yaw", false),
    ("Z", false),
];
fn attr(header: &mut Vec<u8>, name: &str, kind: &str, data: &[u8]) {
    header.extend_from_slice(name.as_bytes());
    header.push(0);
    header.extend_from_slice(kind.as_bytes());
    header.push(0);
    header.extend_from_slice(&(data.len() as u32).to_le_bytes());
    header.extend_from_slice(data);
}
fn write_exr(points: &PointSet, order: &[usize], file: &mut impl Write, opts: &EvalOptions) -> Result<()> {
    let width = points.len().clamp(1, 4096);
    let height = points.len().max(1).div_ceil(width);
    let mut header = Vec::new();
    header.extend_from_slice(&20000630u32.to_le_bytes());
    header.extend_from_slice(&2u32.to_le_bytes());
    let mut channels = Vec::new();
    for (name, uint) in CHANNELS {
        channels.extend_from_slice(name.as_bytes());
        channels.push(0);
        channels.extend_from_slice(&(if uint { 0i32 } else { 2i32 }).to_le_bytes());
        channels.extend_from_slice(&[0, 0, 0, 0]);
        channels.extend_from_slice(&1i32.to_le_bytes());
        channels.extend_from_slice(&1i32.to_le_bytes());
    }
    channels.push(0);
    attr(&mut header, "channels", "chlist", &channels);
    attr(&mut header, "compression", "compression", &[0]);
    let mut box2 = Vec::new();
    for v in [0, 0, width as i32 - 1, height as i32 - 1] {
        box2.extend_from_slice(&v.to_le_bytes());
    }
    attr(&mut header, "dataWindow", "box2i", &box2);
    attr(&mut header, "displayWindow", "box2i", &box2);
    attr(&mut header, "lineOrder", "lineOrder", &[0]);
    attr(&mut header, "pixelAspectRatio", "float", &1f32.to_le_bytes());
    attr(&mut header, "screenWindowCenter", "v2f", &[0; 8]);
    attr(&mut header, "screenWindowWidth", "float", &1f32.to_le_bytes());
    attr(&mut header, "lt_version", "int", &2i32.to_le_bytes());
    attr(
        &mut header,
        "lt_count",
        "string",
        points.len().to_string().as_bytes(),
    );
    attr(
        &mut header,
        "lt_species",
        "string",
        serde_json::to_string(&points.species)?.as_bytes(),
    );
    header.push(0);
    let row_bytes = width * CHANNELS.len() * 4;
    let start = header.len() + 8 * height;
    file.write_all(&header)?;
    for row in 0..height {
        file.write_all(&((start + row * (8 + row_bytes)) as u64).to_le_bytes())?;
    }
    for row in 0..height {
        cancelled(opts)?;
        if let Some(report) = opts.progress {
            report(row as f32 / height as f32);
        }
        file.write_all(&(row as i32).to_le_bytes())?;
        file.write_all(&(row_bytes as u32).to_le_bytes())?;
        for (channel, _) in CHANNELS {
            for col in 0..width {
                let index = row * width + col;
                let bits = if index >= order.len() {
                    0
                } else {
                    let i = order[index];
                    let p = points.get(i);
                    let a = points.attributes_at(i);
                    let id = points.stable_id_at(i);
                    match channel {
                        "IdHi" => (id >> 32) as u32,
                        "IdLo" => id as u32,
                        "Species" => u32::from(p.species),
                        "Valid" => 1,
                        "Known" => {
                            let values = [
                                a.and_then(|v| v.age_yr),
                                a.and_then(|v| v.height_m),
                                a.and_then(|v| v.canopy_radius_m),
                                a.and_then(|v| v.health),
                                a.and_then(|v| v.wind_stiffness),
                                a.and_then(|v| v.size_factor),
                            ];
                            values
                                .iter()
                                .enumerate()
                                .fold(0, |mask, (bit, v)| mask | (u32::from(v.is_some()) << bit))
                        }
                        _ => match channel {
                            "X" => p.x_m,
                            "Y" => p.y_m,
                            "Z" => p.z_m,
                            "Yaw" => p.rotation_deg,
                            "Scale" => p.scale,
                            "Age" => a.and_then(|v| v.age_yr).unwrap_or(0.),
                            "Height" => a.and_then(|v| v.height_m).unwrap_or(0.),
                            "Radius" => a.and_then(|v| v.canopy_radius_m).unwrap_or(0.),
                            "Health" => a.and_then(|v| v.health).unwrap_or(0.),
                            "Wind" => a.and_then(|v| v.wind_stiffness).unwrap_or(0.),
                            _ => a.and_then(|v| v.size_factor).unwrap_or(0.),
                        }
                        .to_bits(),
                    }
                };
                file.write_all(&bits.to_le_bytes())?;
            }
        }
    }
    Ok(())
}
