//! File settings (a File node's heightmap, an Image node's picture): how a
//! chosen file is stored and how a stored path is shown.
//!
//! Paths are stored relative to the project file's folder when the file is
//! inside it, so a project folder can be moved or shared with its images.
//! Anything else, or any file in an unsaved project, is stored absolute.

use std::path::{Path, PathBuf};

/// The value to store for `chosen` in a project saved at `project`.
pub fn stored(chosen: &Path, project: Option<&Path>) -> String {
    let relative = project
        .and_then(Path::parent)
        .and_then(|folder| chosen.strip_prefix(folder).ok())
        .filter(|rest| !rest.as_os_str().is_empty());
    match relative {
        Some(rest) => rest.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"),
        None => chosen.to_string_lossy().into_owned(),
    }
}

/// Where `stored` points, the way nodes resolve it. `None` when empty.
pub fn resolve(stored: &str, project: Option<&Path>) -> Option<PathBuf> {
    terrain_core::node::resolve_path(stored, project.and_then(Path::parent))
}

/// The file's name, for the inspector (the full path goes in a tooltip).
pub fn name(stored: &str) -> String {
    Path::new(stored).file_name().map_or_else(|| stored.to_string(), |n| n.to_string_lossy().into_owned())
}

/// Does the chosen file match one of the setting's dialog filters
/// (`"*.png ; PNG image"`)? No filters accept anything.
pub fn accepts(filters: &[String], path: &Path) -> bool {
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    filters.is_empty()
        || filters.iter().any(|filter| {
            let pattern = filter.split(';').next().unwrap_or("").trim();
            match pattern.strip_prefix("*.") {
                Some(ext) => extension.as_deref() == Some(&ext.to_lowercase()),
                None => pattern == "*",
            }
        })
}

/// The extensions a setting takes, for a message: "EXR or PNG".
pub fn extensions(filters: &[String]) -> String {
    let exts: Vec<String> = filters
        .iter()
        .filter_map(|f| f.split(';').next()?.trim().strip_prefix("*.").map(str::to_uppercase))
        .collect();
    match exts.as_slice() {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_files_beside_the_project_relative() {
        let project = Path::new("/work/alps/alps.jlterrain");
        assert_eq!(stored(Path::new("/work/alps/dem.png"), Some(project)), "dem.png");
        assert_eq!(stored(Path::new("/work/alps/maps/dem.exr"), Some(project)), "maps/dem.exr");
        assert_eq!(resolve("maps/dem.exr", Some(project)), Some(PathBuf::from("/work/alps/maps/dem.exr")));
    }

    #[test]
    fn stores_other_files_absolute() {
        let project = Path::new("/work/alps/alps.jlterrain");
        assert_eq!(stored(Path::new("/data/dem.png"), Some(project)), "/data/dem.png");
        assert_eq!(stored(Path::new("/work/alps-old/dem.png"), Some(project)), "/work/alps-old/dem.png");
        assert_eq!(stored(Path::new("/work/alps/dem.png"), None), "/work/alps/dem.png");
        assert_eq!(resolve("/data/dem.png", Some(project)), Some(PathBuf::from("/data/dem.png")));
        assert_eq!(resolve("", Some(project)), None);
    }

    #[test]
    fn matches_dialog_filters() {
        let filters = vec!["*.exr ; OpenEXR heightmap".to_string(), "*.png ; PNG heightmap".to_string()];
        assert!(accepts(&filters, Path::new("/a/dem.PNG")));
        assert!(accepts(&filters, Path::new("dem.exr")));
        assert!(!accepts(&filters, Path::new("dem.tif")));
        assert!(!accepts(&filters, Path::new("dem")));
        assert!(accepts(&[], Path::new("dem.tif")));
        assert_eq!(extensions(&filters), "EXR or PNG");
    }

    #[test]
    fn names_the_file() {
        assert_eq!(name("dem.png"), "dem.png");
        assert_eq!(name("maps/dem.png"), "dem.png");
        assert_eq!(name("/data/dem.png"), "dem.png");
    }
}
