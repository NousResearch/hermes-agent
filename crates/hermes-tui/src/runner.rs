//! Terminal lifecycle and the transport boundary between the TUI and the agent.
//!
//! The UI never depends on `AIAgent` internals.  It talks to any implementation
//! of [`TuiDriver`], which can be backed by the in-process agent, a gateway, a
//! test double, or a remote session manager.  [`TerminalGuard`] owns raw-mode
//! and alternate-screen restoration, including unwinding after a panic.

use std::future::Future;
use std::io::{self, Write};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::event::{DisableMouseCapture, EnableMouseCapture};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hermes_core::{AgentEvent, ApprovalChoice, HermesResult};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::state::AppState;
use crate::widgets::{ModalView, UiView};

/// Boxed, object-safe future returned by [`TuiDriver`] methods.
pub type DriverFuture<'a, T> = Pin<Box<dyn Future<Output = HermesResult<T>> + Send + 'a>>;

/// Receiver for live [`AgentEvent`] updates.
pub type TuiEventReceiver = mpsc::Receiver<AgentEvent>;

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

    /// Subscribe to live turn, tool, reasoning, and subagent events.
    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver>;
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
/// The loop renders the state returned by the driver projection at a steady
/// cadence, forwards keyboard intents through [`TuiDriver`], and drains live
/// event updates.  Terminal state is always restored, including on early
/// return or unwind.
///
/// # Errors
///
/// Returns I/O errors from terminal setup, drawing, input polling, or terminal
/// restoration, as well as driver errors produced while forwarding an action.
pub async fn run_interactive_tui(state: AppState, driver: Arc<dyn TuiDriver>) -> HermesResult<()> {
    let mut guard = TerminalGuard::new()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    let mut events = driver.subscribe_events().await?;

    loop {
        terminal.draw(|frame| crate::render::render(frame, &state))?;

        while let Ok(event) = events.try_recv() {
            tracing::debug!(?event, "hermes-tui driver event");
        }

        if !event::poll(Duration::from_millis(50))? {
            continue;
        }
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind != KeyEventKind::Press {
            continue;
        }

        let view = UiView::from_state(&state);
        let control = key.modifiers.contains(KeyModifiers::CONTROL);

        if control && matches!(key.code, KeyCode::Char('c')) {
            let _ = driver.cancel().await;
            break;
        }
        if control && matches!(key.code, KeyCode::Char('d')) {
            break;
        }

        match key.code {
            KeyCode::Esc => {
                driver.cancel().await?;
            }
            KeyCode::Char('1') | KeyCode::Enter if view.modal == Some(ModalView::Approval) => {
                driver.respond_approval(ApprovalChoice::ApproveOnce).await?;
            }
            KeyCode::Char('2') if view.modal == Some(ModalView::Approval) => {
                driver
                    .respond_approval(ApprovalChoice::ApproveSession)
                    .await?;
            }
            KeyCode::Char('3') if view.modal == Some(ModalView::Approval) => {
                driver.respond_approval(ApprovalChoice::Deny).await?;
            }
            KeyCode::Enter => {
                let prompt = view.input.trim().to_owned();
                if !prompt.is_empty() {
                    driver.submit_prompt(prompt).await?;
                }
            }
            KeyCode::Char('n') if control => {
                driver.new_session().await?;
            }
            KeyCode::Char('s') if control => {
                if !view.sessions.is_empty() {
                    let index = view.session_selected.min(view.sessions.len() - 1);
                    if let Some(session) = view.sessions.get(index) {
                        driver.switch_session(session.id.clone()).await?;
                    }
                }
            }
            // Ctrl+K/T/B are handled by the state controller; swallow here.
            KeyCode::Char('k' | 't' | 'b') if control => {}
            _ => {}
        }
    }

    terminal.show_cursor()?;
    guard.restore()?;
    Ok(())
}
