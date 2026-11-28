/// Errors from building grids.
#[derive(Debug, thiserror::Error)]
pub enum FieldError {
    #[error("invalid resolution {0} (must be between 2 and 16384)")]
    InvalidResolution(u32),
    #[error("invalid physical analysis spacing or world extent")]
    InvalidAnalysisSpacing,
    #[error("invalid point set: {0}")]
    InvalidPointSet(String),
}

pub type Result<T> = std::result::Result<T, FieldError>;
