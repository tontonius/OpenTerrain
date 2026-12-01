//! File-backed terrain work shared by headless clients and future command-line tools.

use std::path::{Path, PathBuf};

use crate::error::{CoreError, Result};
use crate::eval::EvalOptions;
use crate::export::build_marked;
use crate::{NodeRegistry, Project};

/// An open project and its on-disk location. Graph edits stay in memory until
/// `save` is called; building never saves the project implicitly.
#[derive(Clone)]
pub struct ProjectSession {
    pub project: Project,
    pub path: Option<PathBuf>,
    pub warnings: Vec<String>,
    pub modified: bool,
}

impl ProjectSession {
    pub fn open(path: &Path, registry: &NodeRegistry) -> Result<Self> {
        let path = std::fs::canonicalize(path)?;
        let (project, warnings) = Project::load(&path, registry)?;
        Ok(Self {
            project,
            path: Some(path),
            warnings,
            modified: false,
        })
    }

    pub fn new(project: Project) -> Self {
        Self {
            project,
            path: None,
            warnings: Vec::new(),
            modified: false,
        }
    }

    pub fn base_dir(&self) -> Option<&Path> {
        self.path.as_deref().and_then(Path::parent)
    }

    /// Save to the current file, or an explicitly named new file. Saving to
    /// another existing file is refused because a headless client cannot ask
    /// the user to approve replacing it.
    pub fn save(&mut self, destination: Option<&Path>) -> Result<PathBuf> {
        let path = destination.or(self.path.as_deref()).ok_or_else(|| {
            CoreError::Project("This project has never been saved: give an absolute `path`.".into())
        })?;
        if !path.is_absolute() || path.extension().is_none_or(|e| e != "lterrain") {
            return Err(CoreError::Project(
                "`path` must be absolute and end in .lterrain.".into(),
            ));
        }
        if path.exists() && self.path.as_deref() != Some(path) {
            return Err(CoreError::Project(format!(
                "Refusing to replace the existing file '{}'; choose a new path or save the open project.",
                path.display()
            )));
        }
        self.project.save(path)?;
        self.path = Some(std::fs::canonicalize(path)?);
        self.modified = false;
        Ok(self.path.clone().expect("path just set"))
    }

    /// Build exports marked in the project, using the core evaluator and
    /// writers. `opts` carries progress, cancellation, cache and GPU choice.
    pub fn build(
        &self,
        registry: &NodeRegistry,
        resolution: u32,
        folder: &Path,
        opts: &EvalOptions,
    ) -> Result<Vec<PathBuf>> {
        let merged = EvalOptions {
            cancel: opts.cancel,
            progress: opts.progress,
            on_node: opts.on_node,
            cache: opts.cache,
            base_dir: opts.base_dir.or_else(|| self.base_dir()),
            gpu: opts.gpu,
        };
        build_marked(
            &self.project,
            &self.project.registry(registry),
            resolution,
            folder,
            &merged,
        )
    }
}
