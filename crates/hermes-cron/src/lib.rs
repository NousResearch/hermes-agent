//! Zero-external-cron-dependency schedule parsing and persistent job execution
//! for the Hermes Agent Rust workspace.

#![forbid(unsafe_code)]

pub mod expr;
pub mod natural;
pub mod scheduler;

pub use expr::CronExpr;
pub use natural::parse_schedule_input;
pub use scheduler::{CronScheduler, JobDispatchResult, JobExecutor, JobFuture, MissedRunPolicy};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");
