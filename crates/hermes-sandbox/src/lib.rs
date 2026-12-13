//! `hermes-sandbox`: bounded code-execution kernel and cloud sandbox backends.
//!
//! The crate provides two complementary execution surfaces:
//!
//! - [`kernel::CodeExecutionKernel`] runs untrusted snippets written in
//!   [`kernel::CodeLanguage`] inside ephemeral, workspace-confined session
//!   directories, with a rebuilt child environment (loader and injection
//!   variables such as `LD_PRELOAD`, `PYTHONPATH`, `NODE_OPTIONS`,
//!   `BASH_ENV`, and `PATH` overrides are always stripped), argv-only
//!   interpreter invocation, hard deadlines with kill-on-expiry, bounded
//!   head-and-tail output capture, and secret redaction;
//! - [`cloud`] implements SSRF-guarded cloud sandbox terminal backends
//!   ([`cloud::ModalTerminal`], [`cloud::DaytonaTerminal`], and
//!   [`cloud::VercelSandboxTerminal`]) that refuse redirects, pin resolved
//!   addresses, redact every credential from `Debug`, and bound response
//!   bodies.
//!
//! [`tools::CodeExecutionTool`] exposes the kernel to models as the
//! `code_execution` tool with structured JSON metadata.

#![forbid(unsafe_code)]
// `Tool::{name, description, toolset}` and `CloudSandboxBackend::name` return
// `&str` so dynamic adapters can borrow owned strings while static built-ins
// return literals.
#![allow(clippy::unnecessary_literal_bound)]

pub mod cloud;
pub mod kernel;
pub mod tools;

pub use cloud::{
    CloudSandboxBackend, DEFAULT_CLOUD_OUTPUT_BYTES, DEFAULT_CLOUD_TIMEOUT_SECS, DaytonaConfig,
    DaytonaTerminal, MAX_CLOUD_BODY_BYTES, ModalConfig, ModalTerminal, VercelSandboxConfig,
    VercelSandboxTerminal,
};
pub use kernel::{
    CodeExecutionKernel, CodeExecutionOutput, CodeExecutionRequest, CodeLanguage,
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, KernelLimits, MAX_CODE_BYTES,
};
pub use tools::CodeExecutionTool;

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use hermes_tools::Tool as _;
    use tempfile::tempdir;

    #[test]
    fn crate_version_is_not_empty() {
        assert_ne!(CRATE_VERSION, "");
    }

    #[test]
    fn re_exports_are_usable_and_limits_are_hardened() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(directory.path(), KernelLimits::default()).unwrap();
        assert_eq!(kernel.limits().max_code_bytes, MAX_CODE_BYTES);
        assert_eq!(MAX_CODE_BYTES, 256 * 1024);
        assert!(!kernel.limits().allow_network);

        let tool = CodeExecutionTool::new(kernel);
        assert_eq!(tool.name(), "code_execution");
        assert_eq!(tool.toolset(), "code_execution");

        let config = ModalConfig::new("https://api.modal.com", "ws", "app");
        assert_eq!(config.timeout_secs, DEFAULT_CLOUD_TIMEOUT_SECS);
        assert_eq!(DEFAULT_CLOUD_OUTPUT_BYTES, DEFAULT_MAX_OUTPUT_BYTES);
        assert!(ModalTerminal::new(config).is_ok());
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "sbx")).is_ok()
        );
        assert!(
            VercelSandboxTerminal::new(VercelSandboxConfig::new(
                "https://api.vercel.example",
                "proj",
                "team"
            ))
            .is_ok()
        );
    }
}
