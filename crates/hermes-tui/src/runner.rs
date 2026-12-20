//! Terminal lifecycle and the transport boundary between the TUI and the agent.
//!
//! The UI never depends on `AIAgent` internals.  It talks to any implementation
//! of [`TuiDriver`], which can be backed by the in-process agent, a gateway, a
//! test double, or a remote session manager.  [`TerminalGuard`] owns raw-mode
//! and alternate-screen restoration, including unwinding after a panic.

use std::future::Future;
use std::io;
use std::io::Write;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{self, Event, KeyEventKind};
use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hermes_core::{AgentEvent, ApprovalChoice, HermesError, HermesResult};
use hermes_security::Redactor;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::state::{AppState, ApprovalsCommand, UiAction, sanitize_terminal_inline};

/// Boxed, object-safe future returned by [`TuiDriver`] methods.
pub type DriverFuture<'a, T> = Pin<Box<dyn Future<Output = HermesResult<T>> + Send + 'a>>;

/// Receiver for live [`AgentEvent`] updates.
pub type TuiEventReceiver = mpsc::Receiver<AgentEvent>;

/// Terminal input poll interval, which doubles as the redraw cadence.
const INPUT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Bounded capacity of the terminal input channel.
const INPUT_CHANNEL_CAPACITY: usize = 16;

/// Maximum number of queued agent events drained before drawing and reading input.
pub(crate) const MAX_EVENTS_PER_FRAME: usize = 128;

/// Transport boundary between the terminal UI and an agent implementation.
///
/// Implementations should validate and queue work quickly.  All methods are
/// object-safe and use boxed futures so this crate needs neither `async-trait`
/// nor any knowledge of the concrete agent type.
pub trait TuiDriver: Send + Sync {
    /// Submit a new user prompt and begin a turn.
    fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()>;

    /// Redirect the currently running turn without starting a new session.
    fn steer(&self, prompt: String) -> DriverFuture<'_, ()>;

    /// Cancel the currently running turn, if any.
    fn cancel(&self) -> DriverFuture<'_, ()>;

    /// Start a fresh session and make it active.
    fn new_session(&self) -> DriverFuture<'_, ()>;

    /// Switch to a previously persisted session.
    fn switch_session(&self, session_id: String) -> DriverFuture<'_, ()>;

    /// Answer an outstanding human-in-the-loop approval request.
    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()>;

    /// Answer a specific outstanding approval request identified by `call_id`.
    ///
    /// Defaults to forwarding to [`Self::respond_approval`] so existing drivers
    /// tracking a single pending prompt remain source-compatible.
    fn respond_approval_for_call(
        &self,
        _call_id: &str,
        choice: ApprovalChoice,
    ) -> DriverFuture<'_, ()> {
        self.respond_approval(choice)
    }

    /// Subscribe to live turn, tool, reasoning, and subagent events.
    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver>;

    /// Update the active model identifier.
    ///
    /// The default accepts the request silently for drivers that cannot
    /// change models at runtime.
    fn set_model(&self, _model: String) -> DriverFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }

    /// Compact the active session's conversation context.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn compact(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Context compaction is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Roll back the workspace to the most recent checkpoint.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn undo(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Checkpoint rollback is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Fork the active session into a new branch, optionally titled `label`.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn fork_session(&self, _label: Option<String>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Session forking is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Enable or disable read-only plan mode.
    ///
    /// Defaults to failing closed with [`HermesError::Validation`] so the UI
    /// never presents an unenforced plan-mode indicator.
    fn set_plan_mode(&self, _enabled: bool) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Err(HermesError::Validation(
                "Plan mode is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Apply one `/approvals` subcommand to the active session's
    /// preapproved-only approval behavior.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn approvals(&self, _command: ApprovalsCommand) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Approval commands are not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Return a redacted status summary for the active session, or `None` to
    /// fall back to [`AppState::status_summary`].
    fn status_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async { Ok(None) })
    }

    /// Return a summary of scheduled cron jobs.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn cron_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Cron job summary is not available from the active driver.".to_owned(),
            ))
        })
    }

    /// Return a summary of configured tool hooks.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn hooks_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Tool hook status is not available from the active driver.".to_owned(),
            ))
        })
    }
}

/// Restores raw mode and the alternate screen on every exit path.
///
/// `TerminalGuard` is idempotent: dropping it after an explicit
/// [`TerminalGuard::restore`] is a no-op.  Dropping during panic unwinding still
/// restores the user's terminal before the process terminates.
#[must_use = "the terminal guard must live for the duration of the interactive loop"]
pub struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    /// Enter raw mode, the alternate screen, and mouse capture.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the terminal cannot be placed into raw mode or
    /// the alternate screen cannot be entered.  Raw mode is rolled back when
    /// entering the alternate screen fails.
    pub fn new() -> HermesResult<Self> {
        enable_raw_mode()?;
        if let Err(error) = execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture) {
            let _ = disable_raw_mode();
            return Err(error.into());
        }
        Ok(Self { active: true })
    }

    /// Restore the terminal immediately and mark the guard inactive.
    ///
    /// # Errors
    ///
    /// Returns the first I/O error encountered while leaving the alternate
    /// screen, disabling mouse capture, or disabling raw mode.  All restoration
    /// steps are attempted even when an earlier step fails.
    pub fn restore(&mut self) -> HermesResult<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let mut stdout = io::stdout();
        let screen = execute!(stdout, LeaveAlternateScreen, DisableMouseCapture);
        let raw = disable_raw_mode();
        let flushed = stdout.flush();
        screen?;
        raw?;
        flushed?;
        Ok(())
    }

    /// Whether the guard still owns the alternate screen and raw mode.
    pub fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// Run the interactive terminal loop until the user asks to quit.
///
/// The loop renders at a steady cadence, forwards keyboard intents through
/// [`TuiDriver`], and drains live event updates.  Terminal input is read on
/// the blocking pool so incoming [`AgentEvent`]s render immediately without
/// parking a Tokio worker thread, and recoverable driver errors are displayed
/// as status banners instead of exiting the interface.  Terminal state is
/// always restored, including on early return or unwind.
///
/// # Errors
///
/// Returns I/O errors from terminal setup, drawing, input reading, or terminal
/// restoration.  Driver errors produced while forwarding an action are
/// reported in-application and never abort the loop.
pub async fn run_interactive_tui(
    mut state: AppState,
    driver: Arc<dyn TuiDriver>,
) -> HermesResult<()> {
    let mut guard = TerminalGuard::new()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    let mut events = driver.subscribe_events().await?;
    let mut input = spawn_input_reader();
    let mut events_closed = false;

    loop {
        let _ = drain_events_bounded(&mut state, &mut events, MAX_EVENTS_PER_FRAME);
        flush_pending_denials(&mut state, &driver).await;
        state.tick_spinner();
        terminal.draw(|frame| crate::render::render(frame, &state))?;

        if state.should_quit {
            break;
        }

        tokio::select! {
            biased;
            maybe_input = input.recv() => match maybe_input {
                Some(Ok(pressed)) => {
                    if handle_input(&mut state, &driver, pressed).await {
                        break;
                    }
                }
                Some(Err(error)) => return Err(HermesError::Io(error)),
                None => {
                    return Err(HermesError::Protocol(
                        "the terminal input reader exited unexpectedly".to_owned(),
                    ));
                }
            },
            maybe_event = events.recv(), if !events_closed => match maybe_event {
                Some(event) => {
                    state.apply_agent_event(event);
                    flush_pending_denials(&mut state, &driver).await;
                }
                None => events_closed = true,
            },
            () = tokio::time::sleep(INPUT_POLL_INTERVAL) => {}
        }
    }

    terminal.show_cursor()?;
    guard.restore()?;
    Ok(())
}

/// Apply one terminal key press, returning `true` when the user asked to quit.
async fn handle_input(state: &mut AppState, driver: &Arc<dyn TuiDriver>, pressed: Event) -> bool {
    let Event::Key(key) = pressed else {
        return false;
    };
    if key.kind != KeyEventKind::Press {
        return false;
    }
    let Some(action) = state.handle_key(key) else {
        return false;
    };
    dispatch_action(state, driver, action).await
}

/// Forward one UI action to its driver, reporting failures in-application.
///
/// Driver errors never exit the interface: they are surfaced as an error
/// status banner, and submit/cancel failures additionally clear the busy
/// flag so a rejected turn cannot wedge the composer.
pub(crate) async fn dispatch_action(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
    action: UiAction,
) -> bool {
    match action {
        UiAction::SubmitPrompt(prompt) => {
            if let Err(error) = driver.submit_prompt(prompt).await {
                report_driver_error(state, &error);
                state.is_busy = false;
            }
        }
        UiAction::Steer(prompt) => {
            if let Err(error) = driver.steer(prompt).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::CancelTurn => {
            if let Err(error) = driver.cancel().await {
                report_driver_error(state, &error);
                state.is_busy = false;
            }
        }
        UiAction::NewSession => {
            if let Err(error) = driver.new_session().await {
                report_driver_error(state, &error);
            }
        }
        UiAction::SwitchSession(session_id) => {
            if let Err(error) = driver.switch_session(session_id.0).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ApprovalDecision { call_id, choice } => {
            if let Err(error) = driver.respond_approval_for_call(&call_id, choice).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ChangeModel(model) => {
            if let Err(error) = driver.set_model(model).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::Compact => apply_optional_notice(state, driver.compact().await),
        UiAction::Undo => apply_optional_notice(state, driver.undo().await),
        UiAction::ForkSession(label) => {
            apply_optional_notice(state, driver.fork_session(label).await);
        }
        UiAction::SetPlanMode(enabled) => match driver.set_plan_mode(enabled).await {
            Ok(notice) => {
                state.plan_mode = enabled;
                let message = notice.unwrap_or_else(|| {
                    if enabled {
                        "Plan mode is ON (read-only).".to_owned()
                    } else {
                        "Plan mode is OFF.".to_owned()
                    }
                });
                report_driver_notice(state, "info", &message);
            }
            Err(error) => report_driver_notice(state, "warn", &error.to_string()),
        },
        UiAction::Approvals(command) => {
            apply_optional_notice(state, driver.approvals(command).await);
        }
        UiAction::ShowStatus => match driver.status_summary().await {
            Ok(Some(summary)) => report_driver_notice(state, "info", &summary),
            Ok(None) => {
                let summary = state.status_summary();
                report_driver_notice(state, "info", &summary);
            }
            Err(error) => report_driver_error(state, &error),
        },
        UiAction::ShowCron => apply_optional_notice(state, driver.cron_summary().await),
        UiAction::ShowHooks => apply_optional_notice(state, driver.hooks_summary().await),
        UiAction::ChangeTheme(_) => {
            // Theme mutation is already reflected in `state.theme` / `state.palette`.
        }
        UiAction::Quit => {
            flush_pending_denials(state, driver).await;
            let _ = driver.cancel().await;
            return true;
        }
    }
    false
}

/// Drain at most `max_events` already-queued agent events into `state`.
pub(crate) fn drain_events_bounded(
    state: &mut AppState,
    events: &mut TuiEventReceiver,
    max_events: usize,
) -> usize {
    let mut drained = 0;
    while drained < max_events {
        let Ok(event) = events.try_recv() else {
            break;
        };
        state.apply_agent_event(event);
        drained += 1;
    }
    drained
}

/// Explicitly deny any approval prompts superseded by newer events.
pub(crate) async fn flush_pending_denials(state: &mut AppState, driver: &Arc<dyn TuiDriver>) {
    for call_id in state.take_pending_denials() {
        if let Err(error) = driver
            .respond_approval_for_call(&call_id, ApprovalChoice::Deny)
            .await
        {
            report_driver_error(state, &error);
        }
    }
}

fn apply_optional_notice(state: &mut AppState, result: HermesResult<Option<String>>) {
    match result {
        Ok(Some(message)) => report_driver_notice(state, "info", &message),
        Ok(None) => {}
        Err(error) => report_driver_error(state, &error),
    }
}

/// Display a driver notice after redacting secrets and stripping C0/C1 control
/// and Unicode bidirectional formatting characters.
///
/// Redaction runs on both sides of the strip: a control or bidirectional mark
/// can split a credential-shaped value so the first pass misses it, and
/// stripping the mark then reassembles the live credential.  The second pass
/// catches every secret shape that only exists after normalization.
pub(crate) fn report_driver_notice(state: &mut AppState, level: &str, message: &str) {
    let redacted = Redactor::redact_text(message, None);
    let stripped = sanitize_terminal_inline(&redacted);
    let clean = Redactor::redact_text(&stripped, None);
    state.apply_agent_event(AgentEvent::Status {
        level: level.to_owned(),
        message: clean,
    });
}

/// Display a recoverable driver failure as an in-application error banner.
pub(crate) fn report_driver_error(state: &mut AppState, error: &HermesError) {
    report_driver_notice(state, "error", &error.to_string());
}

/// Spawn the blocking-pool terminal reader and return its event channel.
///
/// Crossterm's global event source is owned exclusively by this one task, so
/// polls never overlap and Tokio worker threads stay free for event streaming
/// and rendering.  The reader exits once the channel closes or input fails.
fn spawn_input_reader() -> mpsc::Receiver<io::Result<Event>> {
    let (input_tx, input_rx) = mpsc::channel(INPUT_CHANNEL_CAPACITY);
    tokio::task::spawn_blocking(move || {
        loop {
            if input_tx.is_closed() {
                break;
            }
            match event::poll(INPUT_POLL_INTERVAL) {
                Ok(true) => match event::read() {
                    Ok(pressed) => {
                        if input_tx.blocking_send(Ok(pressed)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = input_tx.blocking_send(Err(error));
                        break;
                    }
                },
                Ok(false) => {}
                Err(error) => {
                    let _ = input_tx.blocking_send(Err(error));
                    break;
                }
            }
        }
    });
    input_rx
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{SessionId, ThemeName};

    use super::*;

    fn notice_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "gpt-5",
            ThemeName::Dark,
            false,
            SessionId("sess-1".to_owned()),
        )
    }

    /// Assemble a credential-shaped value at runtime so the source tree never
    /// carries a literal token.
    fn split_credential() -> (String, String) {
        (
            ["s", "k-", "abcdefghij"].concat(),
            ["1234567890", "XYZ"].concat(),
        )
    }

    #[test]
    fn report_driver_notice_redacts_credentials_reassembled_by_stripping() {
        let mut state = notice_state();
        let (head, tail) = split_credential();
        let message = format!("token {head}\u{202E}{tail} leaked");
        report_driver_notice(&mut state, "info", &message);
        let (_, notice) = state.status_banner.clone().unwrap();
        assert!(notice.contains("[REDACTED]"), "{notice}");
        assert!(!notice.contains(&format!("{head}{tail}")), "{notice}");
        assert!(!notice.contains(&head), "{notice}");
        assert!(!notice.contains(&tail), "{notice}");
        assert!(!notice.contains('\u{202E}'), "{notice}");
    }

    #[test]
    fn report_driver_error_inherits_the_post_strip_redaction() {
        let mut state = notice_state();
        let (head, tail) = split_credential();
        let error = HermesError::Validation(format!("bad {head}\u{200F}{tail} value"));
        report_driver_error(&mut state, &error);
        let (level, notice) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert!(notice.contains("[REDACTED]"), "{notice}");
        assert!(!notice.contains(&format!("{head}{tail}")), "{notice}");
        assert!(!notice.contains('\u{200F}'), "{notice}");
    }
}
