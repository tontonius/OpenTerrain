//! Recently opened projects, newest first, kept in
//! `~/Library/Application Support/OpenTerrain/recent.json`.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// How many projects the list remembers.
const LIMIT: usize = 12;

/// A project and when it was last opened or saved.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecentProject {
    pub path: PathBuf,
    /// Seconds since the Unix epoch.
    pub used: u64,
}

impl RecentProject {
    pub fn used(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(self.used)
    }
}

pub struct Recent {
    file: Option<PathBuf>,
    pub projects: Vec<RecentProject>,
}

impl Recent {
    pub fn load() -> Self {
        let file = std::env::home_dir().map(|home| home.join("Library/Application Support/OpenTerrain/recent.json"));
        Self::load_from(file)
    }

    fn load_from(file: Option<PathBuf>) -> Self {
        let projects = file
            .as_deref()
            .and_then(|f| std::fs::read(f).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        Self { file, projects }
    }

    /// Put `path` first, used now. Problems saving the list are reported,
    /// never fatal.
    pub fn add(&mut self, path: &Path) {
        let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let used = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.projects.retain(|p| p.path != path);
        self.projects.insert(0, RecentProject { path, used });
        self.projects.truncate(LIMIT);
        self.save();
    }

    /// Forget `path` (it was moved or deleted).
    pub fn remove(&mut self, path: &Path) {
        let before = self.projects.len();
        self.projects.retain(|p| p.path != path);
        if self.projects.len() != before {
            self.save();
        }
    }

    fn save(&self) {
        let Some(file) = &self.file else { return };
        let written = file
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(file, serde_json::to_vec_pretty(&self.projects).unwrap_or_default()));
        if let Err(e) = written {
            eprintln!("could not save the recent projects list: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Recent;

    #[test]
    fn newest_first_without_duplicates_and_kept() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("OpenTerrain/recent.json");
        let a = folder.path().join("a.jlterrain");
        let b = folder.path().join("b.jlterrain");
        std::fs::write(&a, "").unwrap();
        std::fs::write(&b, "").unwrap();
        let mut recent = Recent::load_from(Some(file.clone()));
        recent.add(&a);
        recent.add(&b);
        recent.add(&a);
        let a = std::fs::canonicalize(&a).unwrap();
        let b = std::fs::canonicalize(&b).unwrap();
        let paths = |r: &Recent| r.projects.iter().map(|p| p.path.clone()).collect::<Vec<_>>();
        assert_eq!(paths(&recent), [a.clone(), b.clone()]);
        assert!(recent.projects[0].used > 0);
        assert_eq!(paths(&Recent::load_from(Some(file.clone()))), [a.clone(), b.clone()]);
        recent.remove(&b);
        assert_eq!(paths(&Recent::load_from(Some(file))), [a]);
    }
}
