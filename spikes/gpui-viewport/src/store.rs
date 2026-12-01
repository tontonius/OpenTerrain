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

/// Disk space the store may use; the least recently used results go first.
const BUDGET_BYTES: u64 = 20 << 30;
/// Results that took at least this long to compute are written right away;
/// quicker ones only when pushed out of memory (they recompute about as fast
/// as they load).
const KEEP_AFTER: Duration = Duration::from_millis(250);

/// Open the store for `cache`. `OT_NO_STORE` turns it off (benchmarks, cold
/// timings). Problems are reported, never fatal: without a store the editor
/// just recomputes.
pub fn open(cache: &EvalCache) {
    if std::env::var_os("OT_NO_STORE").is_some() {
        return;
    }
    let Some(root) = std::env::home_dir().map(|home| home.join("Library/Caches/OpenTerrain/results")) else {
        return;
    };
    let Some(build) = build_id() else {
        eprintln!("result store off: can't identify this build");
        return;
    };
    remove_other_builds(&root, &build);
    if let Err(e) = cache.open_store(root.join(&build), BUDGET_BYTES, KEEP_AFTER) {
        eprintln!("result store off: {e}");
    }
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
