//! Panic-isolated, exactly-once observation of the agent turn boundary.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use hermes_core::SessionId;
use hermes_providers::diagnostics::{ProviderFailureVerdict, TurnFailureFields};
use serde::Serialize;

/// Identity of one observed agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TurnStartInfo {
    /// Session executing the turn.
    pub session_id: SessionId,
    /// One-based user-turn number within the session transcript.
    pub turn_number: usize,
}

/// Terminal state of one observed agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TurnEndInfo {
    /// Session that executed the turn.
    pub session_id: SessionId,
    /// One-based user-turn number within the session transcript.
    pub turn_number: usize,
    /// Provider failure class when applicable, otherwise the generic exit reason.
    pub exit_reason: String,
    /// Whether the turn produced its normal [`crate::TurnOutcome`].
    pub completed: bool,
    /// Closed provider failure class, or `None` for every non-provider exit.
    pub failure_class: Option<hermes_providers::diagnostics::ProviderFailureClass>,
    /// Provider classifier retry verdict, or `None` for every non-provider exit.
    pub failure_retryable: Option<bool>,
    /// Advertised provider reset epoch in Unix seconds.
    pub failure_resets_at: Option<u64>,
    /// Failed logical requests on the terminal route visit in this turn.
    pub failure_attempts: Option<u32>,
}

impl TurnEndInfo {
    /// Return the four privacy-safe failure fields as their own typed payload.
    #[must_use]
    pub fn failure_fields(&self) -> TurnFailureFields {
        TurnFailureFields {
            failure_class: self.failure_class,
            failure_retryable: self.failure_retryable,
            failure_resets_at: self.failure_resets_at,
            failure_attempts: self.failure_attempts,
        }
    }
}

/// Observational callbacks around one complete agent turn.
///
/// Methods are synchronous so an RAII guard can balance a turn even when its
/// future is dropped. Each callback is isolated with [`catch_unwind`]; a panic
/// is logged and cannot replace the turn's result or prevent other observers.
pub trait TurnObserver: Send + Sync {
    /// Called once when execution enters a turn boundary.
    fn on_turn_start(&self, _info: &TurnStartInfo) {}

    /// Called exactly once after a corresponding [`TurnObserver::on_turn_start`].
    fn on_turn_end(&self, _info: &TurnEndInfo) {}
}

/// Observer with no behavior, useful as a default.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopTurnObserver;

impl TurnObserver for NoopTurnObserver {}

pub(crate) enum TurnExit {
    Completed,
    Interrupted,
    Failed(Option<ProviderFailureVerdict>),
    Dropped,
}

pub(crate) struct ActiveTurnObservation {
    pending: Option<(TurnStartInfo, Vec<Arc<dyn TurnObserver>>)>,
}

impl ActiveTurnObservation {
    pub(crate) fn start(
        session_id: SessionId,
        turn_number: usize,
        observers: Vec<Arc<dyn TurnObserver>>,
    ) -> Self {
        let info = TurnStartInfo {
            session_id,
            turn_number,
        };
        for observer in &observers {
            notify_start(observer.as_ref(), &info);
        }
        Self {
            pending: Some((info, observers)),
        }
    }

    pub(crate) fn finish(&mut self, exit: TurnExit) {
        let Some((start, observers)) = self.pending.take() else {
            return;
        };
        let (completed, exit_reason, failure) = match exit {
            TurnExit::Completed => (true, "completed".to_owned(), None),
            TurnExit::Interrupted => (false, "interrupted".to_owned(), None),
            TurnExit::Dropped => (false, "future_dropped".to_owned(), None),
            TurnExit::Failed(failure) => {
                let reason = failure.as_ref().map_or_else(
                    || "exception".to_owned(),
                    |verdict| verdict.failure_class.as_str().to_owned(),
                );
                (false, reason, failure)
            }
        };
        let failure = if completed || exit_reason == "interrupted" {
            TurnFailureFields::none()
        } else {
            failure
                .as_ref()
                .map_or_else(TurnFailureFields::none, TurnFailureFields::from_verdict)
        };
        let info = TurnEndInfo {
            session_id: start.session_id,
            turn_number: start.turn_number,
            exit_reason,
            completed,
            failure_class: failure.failure_class,
            failure_retryable: failure.failure_retryable,
            failure_resets_at: failure.failure_resets_at,
            failure_attempts: failure.failure_attempts,
        };
        for observer in &observers {
            notify_end(observer.as_ref(), &info);
        }
    }
}

impl Drop for ActiveTurnObservation {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.finish(TurnExit::Failed(None));
        } else {
            self.finish(TurnExit::Dropped);
        }
    }
}

fn notify_start(observer: &dyn TurnObserver, info: &TurnStartInfo) {
    if catch_unwind(AssertUnwindSafe(|| observer.on_turn_start(info))).is_err() {
        log_observer_panic("start");
    }
}

fn notify_end(observer: &dyn TurnObserver, info: &TurnEndInfo) {
    if catch_unwind(AssertUnwindSafe(|| observer.on_turn_end(info))).is_err() {
        log_observer_panic("end");
    }
}

fn log_observer_panic(phase: &str) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        tracing::warn!(phase, "turn observer panicked; preserving the turn outcome");
    }));
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::significant_drop_tightening
)]
mod tests;
