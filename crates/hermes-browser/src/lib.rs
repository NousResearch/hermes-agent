//! `hermes-browser`: SSRF-guarded CDP browser automation and computer-use tools.
//!
//! The crate combines a real asynchronous Chrome DevTools Protocol client,
//! deterministic transport injection, session-scoped tab management, strict
//! navigation policy, secret-safe previews, and Hermes tool adapters.

#![forbid(unsafe_code)]

pub mod cdp;
pub mod exec_harness;
pub mod session;
pub mod tools;
pub mod url_policy;

pub use cdp::{
    BrowserBinary, CdpClient, CdpConfig, CdpTarget, CdpTransport, CdpVersion, DEFAULT_CDP_TIMEOUT,
    DEFAULT_MAX_PAYLOAD_BYTES, MAX_DOM_SNAPSHOT_CHARS, discover_version, list_targets,
    shared_transport,
};
pub use session::{
    BrowserSessionInfo, BrowserSessionManager, DialogState, SessionConfig, Viewport,
};
pub use tools::{BrowserDesktopBackend, BrowserTool, ComputerUseTool, DesktopBackend, MouseButton};
pub use url_policy::{BrowserUrlPolicy, ValidatedBrowserUrl, VaultPreviewRedactor};

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
