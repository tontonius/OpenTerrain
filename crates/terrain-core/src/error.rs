use thiserror::Error;

/// Every error the terrain engine can report.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("unknown node type '{0}'")]
    UnknownNodeType(String),
    #[error("node '{0}' not found")]
    NodeNotFound(String),
    #[error("node '{node}' has no port '{port}'")]
    PortNotFound { node: String, port: String },
    #[error("cannot connect {from} to {to}: {reason}")]
    InvalidLink {
        from: String,
        to: String,
        reason: String,
    },
    #[error("connecting these nodes would create a cycle")]
    Cycle,
    #[error("node '{node}' needs an input on '{port}'")]
    MissingInput { node: String, port: String },
    #[error("invalid value for parameter '{param}': {reason}")]
    InvalidParam { param: String, reason: String },
    #[error("node '{node}' failed: {message}")]
    NodeFailed { node: String, message: String },
    #[error("invalid resolution {0} (must be between 2 and 16384)")]
    InvalidResolution(u32),
    #[error("evaluation cancelled")]
    Cancelled,
    #[error("project file error: {0}")]
    Project(String),
    #[error("species preset: {0}")]
    Preset(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("image error: {0}")]
    Image(String),
    #[error("GPU error: {0}")]
    Gpu(String),
    /// The node has no GPU kernel for these settings; the evaluator uses the CPU.
    #[error("no GPU kernel for this node")]
    GpuUnsupported,
}

pub type Result<T> = std::result::Result<T, CoreError>;

impl From<terrain_field::FieldError> for CoreError {
    fn from(e: terrain_field::FieldError) -> Self {
        match e {
            terrain_field::FieldError::InvalidResolution(r) => CoreError::InvalidResolution(r),
            terrain_field::FieldError::InvalidAnalysisSpacing => {
                CoreError::Project("invalid physical analysis spacing or world extent".into())
            }
            terrain_field::FieldError::InvalidPointSet(message) => CoreError::Project(message),
        }
    }
}
