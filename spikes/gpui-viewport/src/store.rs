//! The result store: node results kept on disk between sessions, so opening
//! a project again finds what was already computed instead of recomputing
//! it (see [`terrain_core::EvalCache::open_store`]).
//!
//! It lives in `~/Library/Caches/OpenTerrain/results/<build>/`, one folder
//! per build of the editor. Cache keys don't change when node code does, so
//! a new build starts an empty folder and the older ones are deleted.

use std::path::{Path, PathBuf};
use std::time::Duration;

use terrain_core::EvalCache;
use crate::preferences::CachePreferences;

/// Results that took at least this long to compute are written right away;
/// quicker ones only when pushed out of memory (they recompute about as fast
/// as they load).
const KEEP_AFTER: Duration = Duration::from_millis(250);

/// Open the store for `cache`. `OT_NO_STORE` turns it off (benchmarks, cold
/// timings). Problems are reported, never fatal: without a store the editor
/// just recomputes.
pub fn configure(cache: &EvalCache, settings: CachePreferences) -> anyhow::Result<()> {
    cache.set_budget((settings.memory_gb as usize).saturating_mul(1 << 30));
    if !settings.disk_enabled {
        cache.set_spill(None, 0)?;
        return Ok(());
    }
    if std::env::var_os("OT_NO_STORE").is_some() {
        anyhow::bail!("Disk cache is disabled by OT_NO_STORE.");
    }
    let root = root().ok_or_else(|| anyhow::anyhow!("Your home folder is unavailable."))?;
    let build = build_id().ok_or_else(|| anyhow::anyhow!("Cannot identify this build."))?;
    remove_other_builds(&root, &build);
    cache.open_store(root.join(&build), u64::from(settings.disk_gb) << 30, KEEP_AFTER)?;
    Ok(())
}

fn root() -> Option<PathBuf> {
    std::env::home_dir().map(|home| home.join("Library/Caches/OpenTerrain/results"))
}

pub fn location() -> Option<PathBuf> { Some(root()?.join(build_id()?)) }

pub fn retained_bytes() -> u64 {
    location().and_then(|path| std::fs::read_dir(path).ok()).into_iter().flatten().flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "otc"))
        .filter_map(|entry| entry.metadata().ok()).map(|metadata| metadata.len()).sum()
}

/// Also remove retained files when the disk cache is currently switched off.
pub fn clear(cache: &EvalCache, disk_enabled: bool) -> anyhow::Result<()> {
    cache.clear();
    if !disk_enabled && let Some(dir) = location() && dir.exists() {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "otc") {
                match std::fs::remove_file(path) {
                    Ok(()) => {},
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
                    Err(e) => return Err(e.into()),
                }
            }
        }
    }
    Ok(())
}

/// Identifies this build of the editor: the executable's size and time.
fn build_id() -> Option<String> {
    let meta = std::env::current_exe().and_then(std::fs::metadata).ok()?;
    let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    let key = terrain_core::cache::key_of(&format!("{}|{}", meta.len(), modified.as_nanos()));
    Some(format!("{:016x}", key as u64))
}

/// Delete the folders of other builds (their results may be out of date).
fn remove_other_builds(root: &Path, build: &str) {
    let Ok(entries) = std::fs::read_dir(root) else { return };
    let stale: Vec<PathBuf> = entries
        .flatten()
        .filter(|e| e.file_name() != build && e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .collect();
    for dir in stale {
        let _ = std::fs::remove_dir_all(dir);
    }
}
