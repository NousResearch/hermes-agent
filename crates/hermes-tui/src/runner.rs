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
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::state::{AppState, UiAction};

/// Boxed, object-safe future returned by [`TuiDriver`] methods.
pub type DriverFuture<'a, T> = Pin<Box<dyn Future<Output = HermesResult<T>> + Send + 'a>>;

/// Receiver for live [`AgentEvent`] updates.
pub type TuiEventReceiver = mpsc::Receiver<AgentEvent>;

/// Terminal input poll interval, which doubles as the redraw cadence.
const INPUT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Bounded capacity of the terminal input channel.
const INPUT_CHANNEL_CAPACITY: usize = 16;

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

    /// Update the active model identifier.
    ///
    /// The default accepts the request silently for drivers that cannot
    /// change models at runtime.
    fn set_model(&self, _model: String) -> DriverFuture<'_, ()> {
        Box::pin(async { Ok(()) })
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
        while let Ok(event) = events.try_recv() {
            state.apply_agent_event(event);
        }
        state.tick_spinner();
        terminal.draw(|frame| crate::render::render(frame, &state))?;

        if state.should_quit {
            break;
        }

        tokio::select! {
            maybe_event = events.recv(), if !events_closed => match maybe_event {
                Some(event) => state.apply_agent_event(event),
                None => events_closed = true,
            },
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
async fn dispatch_action(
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
        UiAction::ApprovalDecision { choice, .. } => {
            if let Err(error) = driver.respond_approval(choice).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ChangeModel(model) => {
            if let Err(error) = driver.set_model(model).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ChangeTheme(_) => {
            // Theme mutation is already reflected in `state.theme` / `state.palette`.
        }
        UiAction::Quit => {
            let _ = driver.cancel().await;
            return true;
        }
    }
    false
}

/// Display a recoverable driver failure as an in-application error banner.
fn report_driver_error(state: &mut AppState, error: &HermesError) {
    state.apply_agent_event(AgentEvent::Status {
        level: "error".to_owned(),
        message: error.to_string(),
    });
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
