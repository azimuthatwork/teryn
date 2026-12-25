//! Component B - HTTP server (llama.cpp-style + OpenAI-compatible + OpenAPI).
//! Phase 3 adds the HTTP server with endpoints (tasks 3.1-3.3).
//!
//! This crate provides a `serve()` entry point the CLI (task 4.1) can invoke.
//! Until Phase 3, it returns a clear error message.

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("the HTTP server is not implemented yet; planned for Phase 3 / Milestone M3")]
    NotImplemented,
}

/// Phase 3 stub: start the HTTP server with llama.cpp-style and OpenAI-compatible
/// endpoints plus OpenAPI.  Until then, returns `NotImplemented`.
pub fn serve(_model_path: &str, _port: u16) -> Result<(), ServeError> {
    Err(ServeError::NotImplemented)
}
