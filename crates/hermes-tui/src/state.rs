//! Application state, commands, events, and keyboard actions for the TUI.

#![forbid(unsafe_code)]

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_core::{
    AgentEvent, ApprovalChoice, HermesError, SessionId, SessionMetadata, ThemeName, TokenUsage,
};
use hermes_security::approval::RiskLevel;
use time::OffsetDateTime;

use crate::theme::Palette;

/// Default selection in [`ModalKind::Approval`]: index `2` (`Deny`, fail closed).
pub const DEFAULT_APPROVAL_SELECTION: usize = 2;

/// Maximum committed entries retained in [`AppState::transcript`].
pub const MAX_TRANSCRIPT_ENTRIES: usize = 2_000;

/// Maximum UTF-8 byte length retained in each streaming buffer (`1 MiB`).
pub const MAX_STREAMING_BYTES: usize = 1024 * 1024;

/// Maximum prompts retained in [`AppState::input_history`].
pub const MAX_INPUT_HISTORY: usize = 500;

/// Maximum child-agent rows retained in [`AppState::subagents`].
pub const MAX_SUBAGENTS: usize = 128;

/// Maximum superseded approval `call_id`s queued for explicit denial.
const MAX_PENDING_DENIALS: usize = 256;

/// Usage line shown when `/approvals` receives no or an unknown subcommand,
/// matching the shared control-command contract.
const APPROVALS_USAGE: &str =
    "Usage: /approvals preapproved | off | disable | ask | safe | smart | yolo";

/// Maximum Unicode scalar values accepted for a `/fork <label>` argument.
pub const MAX_FORK_LABEL_CHARS: usize = 120;

/// Errors produced by terminal setup, rendering, and interactive state.
#[derive(Debug, thiserror::Error)]
pub enum TuiError {
    /// Terminal or operating-system I/O failure.
    #[error("terminal I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Terminal capability or rendering failure.
    #[error("terminal error: {0}")]
    Terminal(String),
    /// Session loading or persistence failure.
    #[error("session error: {0}")]
    Session(String),
    /// Invalid interactive input or state transition.
    #[error("invalid TUI input: {0}")]
    InvalidInput(String),
}

impl From<TuiError> for HermesError {
    fn from(value: TuiError) -> Self {
        match value {
            TuiError::Io(error) => Self::Io(error),
            TuiError::Terminal(message) => Self::Protocol(message),
            TuiError::Session(message) => Self::Storage(message),
            TuiError::InvalidInput(message) => Self::Validation(message),
        }
    }
}

/// Static help text for one interactive slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    /// Command name including its leading slash.
    pub name: &'static str,
    /// Short description displayed in completion and palette views.
    pub description: &'static str,
}

/// Slash commands offered by completion and the command palette.
pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/help",
        description: "Show keyboard shortcuts and command help",
    },
    SlashCommandSpec {
        name: "/new",
        description: "Start a new conversation",
    },
    SlashCommandSpec {
        name: "/sessions",
        description: "Browse and switch sessions",
    },
    SlashCommandSpec {
        name: "/theme",
        description: "Cycle themes or select a theme by name",
    },
    SlashCommandSpec {
        name: "/model",
        description: "Show or change the active model",
    },
    SlashCommandSpec {
        name: "/skills",
        description: "Show information about available skills",
    },
    SlashCommandSpec {
        name: "/memory",
        description: "Show information about persistent memory",
    },
    SlashCommandSpec {
        name: "/clear",
        description: "Clear the visible transcript",
    },
    SlashCommandSpec {
        name: "/compact",
        description: "Compact conversation context now",
    },
    SlashCommandSpec {
        name: "/undo",
        description: "Roll back workspace to the last checkpoint",
    },
    SlashCommandSpec {
        name: "/fork",
        description: "Fork the active session into a new branch",
    },
    SlashCommandSpec {
        name: "/plan",
        description: "Toggle read-only plan mode",
    },
    SlashCommandSpec {
        name: "/approvals",
        description: "Toggle preapproved-only approval behavior",
    },
    SlashCommandSpec {
        name: "/status",
        description: "Show active session, model, and mode status",
    },
    SlashCommandSpec {
        name: "/cron",
        description: "Show scheduled cron jobs summary",
    },
    SlashCommandSpec {
        name: "/hooks",
        description: "Show configured tool hook status",
    },
    SlashCommandSpec {
        name: "/steer",
        description: "Redirect the active agent turn",
    },
    SlashCommandSpec {
        name: "/stop",
        description: "Cancel the active agent turn",
    },
    SlashCommandSpec {
        name: "/quit",
        description: "Exit the terminal interface",
    },
];

/// The active modal overlay, if any.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ModalKind {
    /// No modal is displayed; keys go to the composer.
    #[default]
    None,
    /// A security approval awaiting an explicit human decision.
    Approval {
        /// Tool call to which the decision applies.
        call_id: String,
        /// Name of the tool requesting approval.
        tool: String,
        /// Redacted short preview of the gated invocation.
        command: String,
        /// Assessed security risk.
        risk: RiskLevel,
        /// Human-readable policy reason.
        reason: String,
        /// Selected choice: once, session, or deny (zero through two; defaults to deny).
        selected: usize,
    },
    /// Searchable slash-command picker.
    CommandPalette {
        /// Current case-insensitive command filter.
        query: String,
        /// Index in the filtered command list.
        selected: usize,
    },
    /// Searchable session picker.
    SessionPicker {
        /// Current case-insensitive title or ID filter.
        query: String,
        /// Index in the filtered session list.
        selected: usize,
    },
    /// Keyboard and slash-command help overlay.
    Help,
}

/// Display state for a single tool invocation in the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCard {
    /// Provider-assigned call identifier.
    pub call_id: String,
    /// Registered tool name.
    pub name: String,
    /// Redacted short argument summary.
    pub summary: String,
    /// Whether the invocation is still executing.
    pub running: bool,
    /// Success or failure, absent while no result is available.
    pub ok: Option<bool>,
    /// Wall-clock execution time in milliseconds.
    pub duration_ms: Option<u64>,
    /// Short tool-result preview.
    pub preview: String,
    /// Whether detailed output is collapsed.
    pub collapsed: bool,
}

/// One subagent row in the sidebar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentItem {
    /// Child session identifier.
    pub child_id: SessionId,
    /// Role or task label.
    pub label: String,
    /// Current lifecycle state.
    pub state: String,
}

/// A timestamped entry in the visible conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptEntry {
    /// A user-authored prompt or steering message.
    User {
        /// Message body.
        content: String,
        /// Creation time in UTC.
        timestamp: OffsetDateTime,
    },
    /// An assistant response with optional reasoning.
    Assistant {
        /// Final or incrementally committed response text.
        content: String,
        /// Optional reasoning trace.
        reasoning: Option<String>,
        /// Whether this entry's reasoning is expanded.
        show_reasoning: bool,
        /// Creation time in UTC.
        timestamp: OffsetDateTime,
    },
    /// A tool invocation card.
    Tool(ToolCard),
    /// A local informational, warning, or error notice.
    SystemNotice {
        /// Severity label such as `info`, `warn`, or `error`.
        level: String,
        /// Notice body.
        message: String,
    },
}

/// One `/approvals` subcommand, matching the shared control-command contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalsCommand {
    /// Enable preapproved-only behavior for the active session (`preapproved`).
    Preapproved,
    /// Disable preapproved-only behavior (`off`, `disable`).
    Off,
    /// Disable preapproved-only behavior and report that the requested profile
    /// approval mode was not applied (`ask`, `safe`, `smart`, `yolo`).
    ProfileMode,
}

/// An action delegated by the UI to its agent or application controller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiAction {
    /// Submit an ordinary user prompt.
    SubmitPrompt(String),
    /// Redirect an active turn with additional instructions.
    Steer(String),
    /// Switch to an existing session.
    SwitchSession(SessionId),
    /// Create and activate a new session.
    NewSession,
    /// Persist and apply a theme selection.
    ChangeTheme(ThemeName),
    /// Switch the active model and forward it to the driver.
    ChangeModel(String),
    /// Compact the active session's conversation context.
    Compact,
    /// Roll back the workspace to the most recent checkpoint.
    Undo,
    /// Fork the active session into a new branch with an optional label.
    ForkSession(Option<String>),
    /// Enable or disable read-only plan mode.
    SetPlanMode(bool),
    /// Change the session-scoped preapproved-only approval behavior.
    Approvals(ApprovalsCommand),
    /// Display active session, model, and mode status.
    ShowStatus,
    /// Display a summary of scheduled cron jobs.
    ShowCron,
    /// Display the configured tool-hook status.
    ShowHooks,
    /// Request cancellation of the active turn.
    CancelTurn,
    /// Return an approval decision for a gated invocation.
    ApprovalDecision {
        /// Tool call to which the decision applies.
        call_id: String,
        /// Human approval choice.
        choice: ApprovalChoice,
    },
    /// Exit the application.
    Quit,
}

/// Complete mutable state required by the terminal renderer and event loop.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct AppState {
    /// Active Hermes profile name.
    pub profile: String,
    /// Active provider identifier.
    pub provider: String,
    /// Active model identifier.
    pub model: String,
    /// Selected visual theme.
    pub theme: ThemeName,
    /// Whether terminal colors are disabled.
    pub no_color: bool,
    /// Resolved semantic palette.
    pub palette: Palette,
    /// Optional translation catalog; `None` renders all labels verbatim.
    pub i18n: Option<hermes_core::I18nCatalog>,
    /// Active session identifier.
    pub session_id: SessionId,
    /// Human-readable active session title.
    pub session_title: String,
    /// Cumulative session token usage.
    pub usage: TokenUsage,
    /// Committed transcript entries.
    pub transcript: Vec<TranscriptEntry>,
    /// Assistant text accumulated for the current stream.
    pub streaming_text: String,
    /// Reasoning accumulated for the current stream.
    pub streaming_reasoning: String,
    /// Transcript scroll offset in rendered lines.
    pub scroll_offset: usize,
    /// Whether rendering should keep following new output.
    pub auto_follow: bool,
    /// Current composer text.
    pub composer: String,
    /// Submitted prompts and commands, oldest first.
    pub input_history: Vec<String>,
    /// Current history index, or `None` when not navigating history.
    pub history_index: Option<usize>,
    /// Slash commands matching the current composer prefix.
    pub slash_suggestions: Vec<SlashCommandSpec>,
    /// Selected slash-completion index.
    pub slash_selected: usize,
    /// Whether the session/subagent sidebar is visible.
    pub show_sidebar: bool,
    /// Whether reasoning should be shown for newly committed entries.
    pub show_thinking: bool,
    /// Known child-agent lifecycle rows.
    pub subagents: Vec<SubagentItem>,
    /// Session metadata used by the picker and sidebar.
    pub sessions: Vec<SessionMetadata>,
    /// Active modal overlay.
    pub modal: ModalKind,
    /// Monotonically advancing spinner frame counter.
    pub spinner_tick: usize,
    /// Whether an agent turn is currently active.
    pub is_busy: bool,
    /// Whether read-only plan mode is currently enabled.
    pub plan_mode: bool,
    /// Optional `(level, message)` status banner.
    pub status_banner: Option<(String, String)>,
    /// Whether the application should terminate.
    pub should_quit: bool,
    /// Superseded approval call identifiers awaiting an explicit deny reply.
    pending_denials: Vec<String>,
}

/// Convenience alias for [`AppState`] for callers referring to `TuiState`.
pub type TuiState = AppState;

impl AppState {
    /// Creates an empty application state for an existing `session_id`.
    pub fn new(
        profile: impl Into<String>,
        provider: impl Into<String>,
        model: impl Into<String>,
        theme: ThemeName,
        no_color: bool,
        session_id: SessionId,
    ) -> Self {
        Self {
            profile: profile.into(),
            provider: provider.into(),
            model: model.into(),
            theme,
            no_color,
            palette: Palette::for_theme(theme, no_color),
            i18n: None,
            session_id,
            session_title: "New session".to_owned(),
            usage: TokenUsage::default(),
            transcript: Vec::new(),
            streaming_text: String::new(),
            streaming_reasoning: String::new(),
            scroll_offset: 0,
            auto_follow: true,
            composer: String::new(),
            input_history: Vec::new(),
            history_index: None,
            slash_suggestions: Vec::new(),
            slash_selected: 0,
            show_sidebar: true,
            show_thinking: false,
            subagents: Vec::new(),
            sessions: Vec::new(),
            modal: ModalKind::None,
            spinner_tick: 0,
            is_busy: false,
            plan_mode: false,
            status_banner: None,
            should_quit: false,
            pending_denials: Vec::new(),
        }
    }

    /// Attaches a loaded translation catalog to this state.
    pub fn with_i18n_catalog(mut self, catalog: hermes_core::I18nCatalog) -> Self {
        self.i18n = Some(catalog);
        self
    }

    /// Replaces or clears the translation catalog attached to this state.
    pub fn set_i18n_catalog(&mut self, catalog: Option<hermes_core::I18nCatalog>) {
        self.i18n = catalog;
    }

    /// Translates `key` with the attached catalog, returning `fallback` verbatim
    /// when no catalog is attached or `key` is absent.
    pub fn translate<'a>(&'a self, key: &'a str, fallback: &'a str) -> &'a str {
        let Some(catalog) = self.i18n.as_ref() else {
            return fallback;
        };
        catalog.get(key).unwrap_or(fallback)
    }

    /// Drains approval call identifiers superseded by a newer prompt or session switch.
    pub fn take_pending_denials(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_denials)
    }

    /// Applies one structured agent event to the visible state.
    #[allow(clippy::too_many_lines)]
    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        match event {
            AgentEvent::TurnStarted { session_id, .. } => {
                if session_id != self.session_id {
                    return;
                }
                self.is_busy = true;
                self.streaming_text.clear();
                self.streaming_reasoning.clear();
                self.status_banner = None;
            }
            AgentEvent::TextDelta { delta } => {
                append_bounded_str(&mut self.streaming_text, &delta, MAX_STREAMING_BYTES);
            }
            AgentEvent::ReasoningDelta { delta } => {
                append_bounded_str(&mut self.streaming_reasoning, &delta, MAX_STREAMING_BYTES);
            }
            AgentEvent::ToolStarted {
                call_id,
                name,
                summary,
            } => {
                self.commit_streaming(None);
                if let Some(card) = self.find_tool_card_mut(&call_id) {
                    card.name = name;
                    card.summary = summary;
                    card.running = true;
                    card.ok = None;
                } else {
                    self.push_transcript(TranscriptEntry::Tool(ToolCard {
                        call_id,
                        name,
                        summary,
                        running: true,
                        ok: None,
                        duration_ms: None,
                        preview: String::new(),
                        collapsed: false,
                    }));
                }
            }
            AgentEvent::ToolCompleted {
                call_id,
                name,
                ok,
                duration_ms,
                preview,
            } => {
                if let Some(card) = self.find_tool_card_mut(&call_id) {
                    card.name = name;
                    card.running = false;
                    card.ok = Some(ok);
                    card.duration_ms = Some(duration_ms);
                    card.preview = preview;
                } else {
                    self.push_transcript(TranscriptEntry::Tool(ToolCard {
                        call_id,
                        name,
                        summary: String::new(),
                        running: false,
                        ok: Some(ok),
                        duration_ms: Some(duration_ms),
                        preview,
                        collapsed: false,
                    }));
                }
            }
            AgentEvent::ContextCompressed {
                before_messages,
                after_messages,
            } => {
                self.push_transcript(TranscriptEntry::SystemNotice {
                    level: "info".to_owned(),
                    message: format!(
                        "Context compressed from {before_messages} to {after_messages} messages."
                    ),
                });
            }
            AgentEvent::SubagentUpdated {
                child_id,
                label,
                state,
            } => {
                if let Some(item) = self
                    .subagents
                    .iter_mut()
                    .find(|item| item.child_id == child_id)
                {
                    item.label = label;
                    item.state = state;
                } else {
                    push_bounded(
                        &mut self.subagents,
                        SubagentItem {
                            child_id,
                            label,
                            state,
                        },
                        MAX_SUBAGENTS,
                    );
                }
            }
            AgentEvent::TurnCompleted {
                session_id,
                final_response,
                usage,
            } => {
                if session_id != self.session_id {
                    return;
                }
                self.commit_streaming(Some(final_response));
                self.usage.add_assign(usage);
                self.is_busy = false;
                self.auto_follow = true;
            }
            AgentEvent::Status { level, message } => {
                self.status_banner = Some((level, message));
            }
            AgentEvent::ApprovalRequested {
                call_id,
                tool,
                command_preview,
                risk,
                reason,
            } => {
                if let ModalKind::Approval {
                    call_id: previous, ..
                } = &self.modal
                    && *previous != call_id
                {
                    let previous = previous.clone();
                    self.queue_approval_denial(previous);
                }
                self.modal = ModalKind::Approval {
                    call_id,
                    tool,
                    command: command_preview,
                    reason,
                    risk: parse_risk_level(&risk),
                    selected: DEFAULT_APPROVAL_SELECTION,
                };
            }
            AgentEvent::SessionSwitched {
                session_id,
                title,
                usage,
            } => {
                if matches!(self.modal, ModalKind::Approval { .. })
                    && let ModalKind::Approval { call_id, .. } = std::mem::take(&mut self.modal)
                {
                    self.queue_approval_denial(call_id);
                }
                self.session_id = session_id;
                self.session_title = title;
                self.usage = usage;
                self.transcript.clear();
                self.streaming_text.clear();
                self.streaming_reasoning.clear();
                self.is_busy = false;
                self.scroll_offset = 0;
                self.auto_follow = true;
            }
            AgentEvent::ReplySegmentSealed { .. } => {}
            AgentEvent::TurnFailed { session_id, error } => {
                if session_id != self.session_id {
                    return;
                }
                self.is_busy = false;
                self.streaming_text.clear();
                self.streaming_reasoning.clear();
                self.set_status("error", error.clone());
                self.push_transcript(TranscriptEntry::SystemNotice {
                    level: "error".to_owned(),
                    message: error,
                });
            }
        }
    }

    /// Handles one terminal key and returns an action for the application
    /// controller when the key requests work outside the UI.
    #[allow(clippy::too_many_lines)]
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<UiAction> {
        if key.kind == KeyEventKind::Release {
            return None;
        }

        let approval_active = matches!(self.modal, ModalKind::Approval { .. });
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('q' | 'c') => return Some(self.quit()),
                KeyCode::Char('k') => {
                    if !approval_active {
                        self.modal = ModalKind::CommandPalette {
                            query: String::new(),
                            selected: 0,
                        };
                    }
                    return None;
                }
                _ => {}
            }
        }
        if key.code == KeyCode::F(1) {
            if !approval_active {
                self.modal = ModalKind::Help;
            }
            return None;
        }
        if !matches!(self.modal, ModalKind::None) {
            return self.handle_modal_key(key);
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('b') => {
                    self.show_sidebar = !self.show_sidebar;
                    return None;
                }
                KeyCode::Char('t') => {
                    self.show_thinking = !self.show_thinking;
                    return None;
                }
                KeyCode::Char('n') => return Some(UiAction::NewSession),
                KeyCode::Char('s') => {
                    self.modal = ModalKind::SessionPicker {
                        query: String::new(),
                        selected: 0,
                    };
                    return None;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::F(2) => {
                self.show_sidebar = !self.show_sidebar;
                None
            }
            KeyCode::F(3) => {
                self.show_thinking = !self.show_thinking;
                None
            }
            KeyCode::F(4) => {
                self.cycle_theme();
                None
            }
            KeyCode::Esc => {
                if self.is_busy {
                    Some(self.cancel_turn())
                } else {
                    self.composer.clear();
                    self.history_index = None;
                    self.refresh_slash_suggestions();
                    None
                }
            }
            KeyCode::Enter => {
                if key.modifiers.contains(KeyModifiers::SHIFT) {
                    self.composer.push('\n');
                    self.refresh_slash_suggestions();
                    None
                } else {
                    self.submit_composer()
                }
            }
            KeyCode::Tab => {
                self.accept_slash_suggestion(false);
                None
            }
            KeyCode::BackTab => {
                if !self.slash_suggestions.is_empty() {
                    self.slash_selected =
                        previous_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::Backspace => {
                let _ = self.composer.pop();
                self.history_index = None;
                self.refresh_slash_suggestions();
                None
            }
            KeyCode::Up => {
                if self.slash_suggestions.is_empty() {
                    self.history_previous();
                } else {
                    self.slash_selected =
                        previous_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::Down => {
                if self.slash_suggestions.is_empty() {
                    self.history_next();
                } else {
                    self.slash_selected =
                        next_selection(self.slash_selected, self.slash_suggestions.len());
                }
                None
            }
            KeyCode::PageUp => {
                self.scroll_offset = self.scroll_offset.saturating_add(10);
                self.auto_follow = false;
                None
            }
            KeyCode::PageDown => {
                self.scroll_offset = self.scroll_offset.saturating_sub(10);
                if self.scroll_offset == 0 {
                    self.auto_follow = true;
                }
                None
            }
            KeyCode::Home => {
                self.scroll_offset = self.scroll_offset.saturating_add(1);
                self.auto_follow = false;
                None
            }
            KeyCode::End => {
                self.scroll_offset = 0;
                self.auto_follow = true;
                None
            }
            KeyCode::Char(ch)
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.composer.push(ch);
                self.history_index = None;
                self.refresh_slash_suggestions();
                None
            }
            _ => None,
        }
    }

    /// Advances to the next theme and rebuilds the palette with the current
    /// `NO_COLOR` setting.
    pub fn cycle_theme(&mut self) {
        self.theme = self.theme.next();
        self.palette = Palette::for_theme(self.theme, self.no_color);
    }

    /// Returns commands whose names begin with `query`, ignoring case and an
    /// optional leading slash. An empty query returns every command.
    #[must_use]
    pub fn filtered_commands(query: &str) -> Vec<SlashCommandSpec> {
        let query = query.trim().trim_start_matches('/').to_ascii_lowercase();
        SLASH_COMMANDS
            .iter()
            .copied()
            .filter(|command| {
                command
                    .name
                    .trim_start_matches('/')
                    .to_ascii_lowercase()
                    .starts_with(&query)
            })
            .collect()
    }

    /// Advances the spinner by one frame, wrapping at `usize::MAX`.
    pub fn tick_spinner(&mut self) {
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
    }

    /// Formats a compact one-line summary of the active session, model, and mode.
    #[must_use]
    pub fn status_summary(&self) -> String {
        let mode = if self.plan_mode {
            "plan (read-only)"
        } else {
            "standard"
        };
        let activity = if self.is_busy { "busy" } else { "idle" };
        let session_id = sanitize_terminal_inline(self.session_id.as_str());
        let provider = sanitize_terminal_inline(&self.provider);
        let model = sanitize_terminal_inline(&self.model);
        format!("Session {session_id} · {provider}/{model} · mode: {mode} · {activity}")
    }

    fn find_tool_card_mut(&mut self, call_id: &str) -> Option<&mut ToolCard> {
        self.transcript
            .iter_mut()
            .rev()
            .find_map(|entry| match entry {
                TranscriptEntry::Tool(card) if card.call_id == call_id => Some(card),
                _ => None,
            })
    }

    fn commit_streaming(&mut self, final_response: Option<String>) {
        let streamed = std::mem::take(&mut self.streaming_text);
        let mut content = match final_response {
            Some(response) if !response.is_empty() => response,
            _ => streamed,
        };
        truncate_to_bytes(&mut content, MAX_STREAMING_BYTES);
        let reasoning = std::mem::take(&mut self.streaming_reasoning);
        let reasoning = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        if content.is_empty() && reasoning.is_none() {
            return;
        }
        self.push_transcript(TranscriptEntry::Assistant {
            content,
            reasoning,
            show_reasoning: self.show_thinking,
            timestamp: OffsetDateTime::now_utc(),
        });
    }

    fn push_transcript(&mut self, entry: TranscriptEntry) {
        push_bounded(&mut self.transcript, entry, MAX_TRANSCRIPT_ENTRIES);
    }

    fn queue_approval_denial(&mut self, call_id: String) {
        push_bounded(&mut self.pending_denials, call_id, MAX_PENDING_DENIALS);
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> Option<UiAction> {
        match self.modal.clone() {
            ModalKind::None => None,
            ModalKind::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q')) {
                    self.modal = ModalKind::None;
                }
                None
            }
            ModalKind::Approval {
                call_id, selected, ..
            } => match key.code {
                KeyCode::Left | KeyCode::Up => {
                    self.set_approval_selection(previous_selection(selected, 3));
                    None
                }
                KeyCode::Right | KeyCode::Down | KeyCode::Tab => {
                    self.set_approval_selection(next_selection(selected, 3));
                    None
                }
                KeyCode::Enter => {
                    let choice = match selected {
                        0 => ApprovalChoice::ApproveOnce,
                        1 => ApprovalChoice::ApproveSession,
                        _ => ApprovalChoice::Deny,
                    };
                    self.modal = ModalKind::None;
                    Some(UiAction::ApprovalDecision { call_id, choice })
                }
                KeyCode::Char('1') => {
                    Some(self.decide_approval(call_id, ApprovalChoice::ApproveOnce))
                }
                KeyCode::Char('2') => {
                    Some(self.decide_approval(call_id, ApprovalChoice::ApproveSession))
                }
                KeyCode::Esc | KeyCode::Char('3') => {
                    Some(self.decide_approval(call_id, ApprovalChoice::Deny))
                }
                _ => None,
            },
            ModalKind::CommandPalette { query, selected } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalKind::None;
                    None
                }
                KeyCode::Up | KeyCode::BackTab => {
                    let length = Self::filtered_commands(&query).len();
                    self.set_palette_selection(previous_selection(selected, length));
                    None
                }
                KeyCode::Down | KeyCode::Tab => {
                    let length = Self::filtered_commands(&query).len();
                    self.set_palette_selection(next_selection(selected, length));
                    None
                }
                KeyCode::Backspace => {
                    self.edit_palette_query(query, PaletteQueryEdit::Backspace);
                    None
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.edit_palette_query(query, PaletteQueryEdit::Clear);
                    None
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    self.edit_palette_query(query, PaletteQueryEdit::Push(ch));
                    None
                }
                KeyCode::Enter => {
                    let commands = Self::filtered_commands(&query);
                    let command = commands.get(selected).copied();
                    self.modal = ModalKind::None;
                    if let Some(command) = command {
                        self.execute_slash_command(command.name)
                    } else {
                        None
                    }
                }
                _ => None,
            },
            ModalKind::SessionPicker { query, selected } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalKind::None;
                    None
                }
                KeyCode::Up | KeyCode::BackTab => {
                    let length = self.filtered_sessions(&query).len();
                    self.set_session_selection(previous_selection(selected, length));
                    None
                }
                KeyCode::Down | KeyCode::Tab => {
                    let length = self.filtered_sessions(&query).len();
                    self.set_session_selection(next_selection(selected, length));
                    None
                }
                KeyCode::Backspace => {
                    self.edit_session_query(query, PaletteQueryEdit::Backspace);
                    None
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.edit_session_query(query, PaletteQueryEdit::Clear);
                    None
                }
                KeyCode::Char(ch)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                {
                    self.edit_session_query(query, PaletteQueryEdit::Push(ch));
                    None
                }
                KeyCode::Enter => {
                    let session_id = self
                        .filtered_sessions(&query)
                        .get(selected)
                        .map(|session| session.id.clone());
                    self.modal = ModalKind::None;
                    session_id.map(UiAction::SwitchSession)
                }
                _ => None,
            },
        }
    }

    fn set_approval_selection(&mut self, selection: usize) {
        if let ModalKind::Approval { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn decide_approval(&mut self, call_id: String, choice: ApprovalChoice) -> UiAction {
        self.modal = ModalKind::None;
        UiAction::ApprovalDecision { call_id, choice }
    }

    fn set_palette_selection(&mut self, selection: usize) {
        if let ModalKind::CommandPalette { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn set_session_selection(&mut self, selection: usize) {
        if let ModalKind::SessionPicker { selected, .. } = &mut self.modal {
            *selected = selection;
        }
    }

    fn edit_palette_query(&mut self, mut updated: String, edit: PaletteQueryEdit) {
        edit.apply(&mut updated);
        if let ModalKind::CommandPalette { query, selected } = &mut self.modal {
            *query = updated;
            *selected = 0;
        }
    }

    fn edit_session_query(&mut self, mut updated: String, edit: PaletteQueryEdit) {
        edit.apply(&mut updated);
        if let ModalKind::SessionPicker { query, selected } = &mut self.modal {
            *query = updated;
            *selected = 0;
        }
    }

    fn filtered_sessions(&self, query: &str) -> Vec<&SessionMetadata> {
        let query = query.trim().to_lowercase();
        self.sessions
            .iter()
            .filter(|session| {
                query.is_empty()
                    || session.title.to_lowercase().contains(&query)
                    || session.id.as_str().to_lowercase().contains(&query)
            })
            .collect()
    }

    fn refresh_slash_suggestions(&mut self) {
        let eligible =
            self.composer.starts_with('/') && !self.composer.chars().any(char::is_whitespace);
        if eligible {
            self.slash_suggestions = Self::filtered_commands(&self.composer);
            if self.slash_selected >= self.slash_suggestions.len() {
                self.slash_selected = 0;
            }
        } else {
            self.slash_suggestions.clear();
            self.slash_selected = 0;
        }
    }

    fn accept_slash_suggestion(&mut self, keep_argument_space: bool) {
        let Some(command) = self.slash_suggestions.get(self.slash_selected).copied() else {
            return;
        };
        self.composer.clear();
        self.composer.push_str(command.name);
        if keep_argument_space
            && matches!(
                command.name,
                "/theme" | "/model" | "/steer" | "/fork" | "/plan" | "/approvals"
            )
        {
            self.composer.push(' ');
        }
        self.refresh_slash_suggestions();
    }

    fn history_previous(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let index = self.history_index.map_or_else(
            || self.input_history.len().saturating_sub(1),
            |index| index.saturating_sub(1),
        );
        if let Some(value) = self.input_history.get(index) {
            self.composer = value.clone();
            self.history_index = Some(index);
            self.refresh_slash_suggestions();
        }
    }

    fn history_next(&mut self) {
        let Some(index) = self.history_index else {
            return;
        };
        let next = index.saturating_add(1);
        if let Some(value) = self.input_history.get(next) {
            self.composer = value.clone();
            self.history_index = Some(next);
        } else {
            self.composer.clear();
            self.history_index = None;
        }
        self.refresh_slash_suggestions();
    }

    fn submit_composer(&mut self) -> Option<UiAction> {
        if self.composer.starts_with('/')
            && !self.composer.chars().any(char::is_whitespace)
            && !self.slash_suggestions.is_empty()
        {
            self.accept_slash_suggestion(false);
        }
        let input = self.composer.trim().to_owned();
        self.composer.clear();
        self.history_index = None;
        self.refresh_slash_suggestions();
        if input.is_empty() {
            return None;
        }
        let differs_from_last = self
            .input_history
            .last()
            .is_none_or(|previous| previous != &input);
        if differs_from_last {
            push_bounded(&mut self.input_history, input.clone(), MAX_INPUT_HISTORY);
        }
        if input.starts_with('/') {
            self.execute_slash_command(&input)
        } else {
            self.push_transcript(TranscriptEntry::User {
                content: input.clone(),
                timestamp: OffsetDateTime::now_utc(),
            });
            self.streaming_text.clear();
            self.streaming_reasoning.clear();
            self.is_busy = true;
            self.auto_follow = true;
            Some(UiAction::SubmitPrompt(input))
        }
    }

    fn execute_slash_command(&mut self, input: &str) -> Option<UiAction> {
        let mut parts = input.trim().splitn(2, char::is_whitespace);
        let command = parts.next().unwrap_or("").to_ascii_lowercase();
        let arguments = parts.next().map_or("", str::trim);
        match command.as_str() {
            "/help" => {
                self.modal = ModalKind::Help;
                None
            }
            "/new" => Some(UiAction::NewSession),
            "/sessions" => {
                self.modal = ModalKind::SessionPicker {
                    query: String::new(),
                    selected: 0,
                };
                None
            }
            "/theme" => {
                if arguments.is_empty() {
                    self.cycle_theme();
                    return Some(UiAction::ChangeTheme(self.theme));
                }
                if let Some(theme) = ThemeName::parse(arguments) {
                    self.theme = theme;
                    self.palette = Palette::for_theme(theme, self.no_color);
                    Some(UiAction::ChangeTheme(theme))
                } else {
                    self.set_status(
                        "warn",
                        format!(
                            "Unknown theme '{arguments}'. Use dark, light, hc-dark, or hc-light."
                        ),
                    );
                    None
                }
            }
            "/model" => {
                if arguments.is_empty() {
                    let message = format!("Active model: {}", self.model);
                    self.set_status("info", message);
                    None
                } else {
                    self.model.clear();
                    self.model.push_str(arguments);
                    let message = format!("Active model set to {arguments}.");
                    self.set_status("info", message);
                    Some(UiAction::ChangeModel(arguments.to_owned()))
                }
            }
            "/skills" => {
                self.set_status("info", "Skills are provided by the active agent runtime.");
                None
            }
            "/memory" => {
                self.set_status(
                    "info",
                    "Persistent memory is managed by the active profile.",
                );
                None
            }
            "/clear" => {
                self.transcript.clear();
                self.streaming_text.clear();
                self.streaming_reasoning.clear();
                self.scroll_offset = 0;
                self.auto_follow = true;
                self.status_banner = None;
                None
            }
            "/compact" => self.no_arg_action(arguments, "/compact", UiAction::Compact),
            "/undo" => self.no_arg_action(arguments, "/undo", UiAction::Undo),
            "/fork" => self.handle_fork_command(arguments),
            "/plan" => self.handle_plan_command(arguments),
            "/approvals" => self.handle_approvals_command(arguments),
            "/status" => self.no_arg_action(arguments, "/status", UiAction::ShowStatus),
            "/cron" => self.no_arg_action(arguments, "/cron", UiAction::ShowCron),
            "/hooks" => self.no_arg_action(arguments, "/hooks", UiAction::ShowHooks),
            "/steer" => {
                if arguments.is_empty() {
                    self.set_status("warn", "Usage: /steer <instructions>");
                    None
                } else {
                    self.push_transcript(TranscriptEntry::User {
                        content: arguments.to_owned(),
                        timestamp: OffsetDateTime::now_utc(),
                    });
                    self.auto_follow = true;
                    Some(UiAction::Steer(arguments.to_owned()))
                }
            }
            "/stop" => Some(self.cancel_turn()),
            "/quit" => Some(self.quit()),
            _ => {
                self.set_status("warn", format!("Unknown command '{command}'."));
                None
            }
        }
    }

    fn no_arg_action(
        &mut self,
        arguments: &str,
        command: &str,
        action: UiAction,
    ) -> Option<UiAction> {
        if arguments.is_empty() {
            Some(action)
        } else {
            self.set_status("warn", format!("Usage: {command}"));
            None
        }
    }

    fn handle_fork_command(&mut self, arguments: &str) -> Option<UiAction> {
        if arguments.is_empty() {
            return Some(UiAction::ForkSession(None));
        }
        if arguments
            .chars()
            .any(|ch| ch.is_control() || is_bidi_char(ch))
        {
            self.set_status(
                "warn",
                "Fork label must not contain control or bidi characters.",
            );
            return None;
        }
        if arguments.chars().count() > MAX_FORK_LABEL_CHARS {
            self.set_status(
                "warn",
                format!("Fork label must be at most {MAX_FORK_LABEL_CHARS} characters."),
            );
            return None;
        }
        Some(UiAction::ForkSession(Some(arguments.to_owned())))
    }

    fn handle_plan_command(&mut self, arguments: &str) -> Option<UiAction> {
        match arguments.to_ascii_lowercase().as_str() {
            "" => Some(UiAction::SetPlanMode(!self.plan_mode)),
            "on" => Some(UiAction::SetPlanMode(true)),
            "off" => Some(UiAction::SetPlanMode(false)),
            "status" => {
                self.announce_plan_mode();
                None
            }
            _ => {
                self.set_status("warn", "Usage: /plan [on|off|status]");
                None
            }
        }
    }

    fn handle_approvals_command(&mut self, arguments: &str) -> Option<UiAction> {
        match arguments.trim().to_ascii_lowercase().as_str() {
            "preapproved" => Some(UiAction::Approvals(ApprovalsCommand::Preapproved)),
            "off" | "disable" => Some(UiAction::Approvals(ApprovalsCommand::Off)),
            "ask" | "safe" | "smart" | "yolo" => {
                Some(UiAction::Approvals(ApprovalsCommand::ProfileMode))
            }
            _ => {
                self.set_status("warn", APPROVALS_USAGE);
                None
            }
        }
    }

    fn announce_plan_mode(&mut self) {
        let message = if self.plan_mode {
            "Plan mode is ON (read-only)."
        } else {
            "Plan mode is OFF."
        };
        self.set_status("info", message);
    }

    fn set_status(&mut self, level: impl Into<String>, message: impl Into<String>) {
        self.status_banner = Some((level.into(), message.into()));
    }

    fn cancel_turn(&mut self) -> UiAction {
        self.is_busy = false;
        UiAction::CancelTurn
    }

    fn quit(&mut self) -> UiAction {
        if matches!(self.modal, ModalKind::Approval { .. })
            && let ModalKind::Approval { call_id, .. } = std::mem::take(&mut self.modal)
        {
            self.queue_approval_denial(call_id);
        }
        self.should_quit = true;
        UiAction::Quit
    }
}

#[derive(Debug, Clone, Copy)]
enum PaletteQueryEdit {
    Push(char),
    Backspace,
    Clear,
}

impl PaletteQueryEdit {
    fn apply(self, query: &mut String) {
        match self {
            Self::Push(ch) => query.push(ch),
            Self::Backspace => {
                let _ = query.pop();
            }
            Self::Clear => query.clear(),
        }
    }
}

fn previous_selection(selected: usize, length: usize) -> usize {
    if length == 0 {
        0
    } else if selected == 0 || selected >= length {
        length - 1
    } else {
        selected - 1
    }
}

/// Parse a wire risk label into a [`RiskLevel`].
///
/// Unrecognized tiers fail closed to [`RiskLevel::Medium`] so an unknown
/// label still gates the invocation behind approval.
fn parse_risk_level(raw: &str) -> RiskLevel {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => RiskLevel::Low,
        "high" => RiskLevel::High,
        "critical" => RiskLevel::Critical,
        _ => RiskLevel::Medium,
    }
}

fn next_selection(selected: usize, length: usize) -> usize {
    if length == 0 || selected.saturating_add(1) >= length {
        0
    } else {
        selected + 1
    }
}

fn push_bounded<T>(items: &mut Vec<T>, item: T, max: usize) {
    if max == 0 {
        return;
    }
    if items.len() >= max {
        let excess = items.len() - max + 1;
        items.drain(..excess);
    }
    items.push(item);
}

fn append_bounded_str(buffer: &mut String, delta: &str, max_bytes: usize) {
    let remaining = max_bytes.saturating_sub(buffer.len());
    if remaining == 0 {
        return;
    }
    if delta.len() <= remaining {
        buffer.push_str(delta);
    } else {
        let mut end = remaining;
        while end > 0 && !delta.is_char_boundary(end) {
            end -= 1;
        }
        buffer.push_str(&delta[..end]);
    }
}

/// Returns whether `ch` is a Unicode bidirectional formatting character.
pub(crate) const fn is_bidi_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// Strips Unicode C0/C1 control characters (including ESC, CSI, OSC) and
/// bidirectional formatting marks from single-line terminal text.
pub(crate) fn sanitize_terminal_inline(text: &str) -> String {
    if !text.chars().any(|ch| ch.is_control() || is_bidi_char(ch)) {
        return text.to_owned();
    }
    text.chars()
        .filter(|ch| !ch.is_control() && !is_bidi_char(*ch))
        .collect()
}

fn truncate_to_bytes(buffer: &mut String, max_bytes: usize) {
    if buffer.len() <= max_bytes {
        return;
    }
    let mut end = max_bytes;
    while end > 0 && !buffer.is_char_boundary(end) {
        end -= 1;
    }
    buffer.truncate(end);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn test_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "gpt-5",
            ThemeName::Dark,
            false,
            SessionId("sess-1".to_owned()),
        )
    }

    #[test]
    fn slash_commands_dispatch_new_actions_and_validate_arguments() {
        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/compact"),
            Some(UiAction::Compact)
        );
        assert_eq!(state.execute_slash_command("/compact extra"), None);
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );

        assert_eq!(state.execute_slash_command("/undo"), Some(UiAction::Undo));
        assert_eq!(state.execute_slash_command("/undo 1"), None);

        assert_eq!(
            state.execute_slash_command("/fork"),
            Some(UiAction::ForkSession(None))
        );
        assert_eq!(
            state.execute_slash_command("/fork my branch"),
            Some(UiAction::ForkSession(Some("my branch".to_owned())))
        );
        let exact = "é".repeat(MAX_FORK_LABEL_CHARS);
        assert_eq!(
            state.execute_slash_command(&format!("/fork {exact}")),
            Some(UiAction::ForkSession(Some(exact)))
        );
        let too_long = "é".repeat(MAX_FORK_LABEL_CHARS + 1);
        assert_eq!(
            state.execute_slash_command(&format!("/fork {too_long}")),
            None
        );
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );
        assert_eq!(state.execute_slash_command("/fork bad\x1b[31mlabel"), None);
        assert_eq!(state.execute_slash_command("/fork bad\nlabel"), None);
        assert_eq!(state.execute_slash_command("/fork bad\u{202E}label"), None);

        // `/plan` requests a driver change without optimistically flipping `plan_mode`.
        state.status_banner = None;
        assert!(!state.plan_mode);
        assert_eq!(
            state.execute_slash_command("/plan"),
            Some(UiAction::SetPlanMode(true))
        );
        assert!(!state.plan_mode);
        assert_eq!(state.status_banner, None);
        assert_eq!(
            state.execute_slash_command("/plan On"),
            Some(UiAction::SetPlanMode(true))
        );
        assert!(!state.plan_mode);
        assert_eq!(
            state.execute_slash_command("/plan OFF"),
            Some(UiAction::SetPlanMode(false))
        );
        assert!(!state.plan_mode);
        assert_eq!(state.execute_slash_command("/plan status"), None);
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(l, m)| (l.as_str(), m.contains("OFF"))),
            Some(("info", true))
        );

        state.plan_mode = true;
        assert_eq!(
            state.execute_slash_command("/plan"),
            Some(UiAction::SetPlanMode(false))
        );
        assert!(state.plan_mode);
        assert_eq!(state.execute_slash_command("/plan status"), None);
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(l, m)| (l.as_str(), m.contains("ON"))),
            Some(("info", true))
        );
        assert_eq!(state.execute_slash_command("/plan bogus"), None);
        assert_eq!(
            state.status_banner.as_ref().map(|(l, _)| l.as_str()),
            Some("warn")
        );
        assert!(state.plan_mode);

        assert_eq!(
            state.execute_slash_command("/status"),
            Some(UiAction::ShowStatus)
        );
        assert_eq!(
            state.execute_slash_command("/cron"),
            Some(UiAction::ShowCron)
        );
        assert_eq!(
            state.execute_slash_command("/hooks"),
            Some(UiAction::ShowHooks)
        );
    }

    #[test]
    fn every_slash_command_dispatches_without_unknown_command_warning() {
        for spec in SLASH_COMMANDS {
            let mut state = test_state();
            let _ = state.execute_slash_command(spec.name);
            let banner = state
                .status_banner
                .as_ref()
                .map_or("", |(_, message)| message.as_str());
            assert!(
                !banner.starts_with("Unknown command"),
                "{} reported unknown command: {banner}",
                spec.name
            );
        }

        // `/fork` and `/plan` preserve a trailing space when argument space is requested.
        for prefix in ["/fork", "/plan"] {
            let mut state = test_state();
            state.composer = prefix.to_owned();
            state.refresh_slash_suggestions();
            assert_ne!(state.slash_suggestions.len(), 0);
            state.accept_slash_suggestion(true);
            assert_eq!(state.composer, format!("{prefix} "));
        }
    }

    #[test]
    fn approvals_slash_command_lists_autocompletes_and_parses_subcommands() {
        // Catalog listing and composer autocomplete expose the command.
        assert!(SLASH_COMMANDS.iter().any(|spec| spec.name == "/approvals"));
        let filtered = AppState::filtered_commands("/approvals");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].name, "/approvals");

        let mut state = test_state();
        assert_eq!(
            state.execute_slash_command("/approvals preapproved"),
            Some(UiAction::Approvals(ApprovalsCommand::Preapproved))
        );
        for input in ["/approvals off", "/approvals disable", "/approvals OFF"] {
            assert_eq!(
                state.execute_slash_command(input),
                Some(UiAction::Approvals(ApprovalsCommand::Off)),
                "{input}"
            );
        }
        for input in [
            "/approvals ask",
            "/approvals safe",
            "/approvals smart",
            "/approvals YOLO",
        ] {
            assert_eq!(
                state.execute_slash_command(input),
                Some(UiAction::Approvals(ApprovalsCommand::ProfileMode)),
                "{input}"
            );
        }
        // Valid subcommands dispatch without raising a banner.
        assert_eq!(state.status_banner, None);

        // Completion keeps a trailing space for the subcommand argument.
        state.composer = "/approvals".to_owned();
        state.refresh_slash_suggestions();
        assert_eq!(state.slash_suggestions.len(), 1);
        state.accept_slash_suggestion(true);
        assert_eq!(state.composer, "/approvals ");
    }

    #[test]
    fn approvals_slash_command_rejects_unknown_subcommands_without_action() {
        let mut state = test_state();
        for input in [
            "/approvals",
            "/approvals status",
            "/approvals on",
            "/approvals preapproved extra",
            "/approvals off now",
            "/approvals bogus",
        ] {
            assert_eq!(state.execute_slash_command(input), None, "{input}");
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(level, _)| level.as_str()),
                Some("warn"),
                "{input}"
            );
            assert_eq!(
                state
                    .status_banner
                    .as_ref()
                    .map(|(_, message)| message.as_str()),
                Some(APPROVALS_USAGE),
                "{input}"
            );
            state.status_banner = None;
        }
    }

    fn load_test_catalog() -> hermes_core::I18nCatalog {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            home.locales_dir().join("fr.yaml"),
            "tui:\n  status:\n    ready: \"Prêt\"\n",
        )
        .unwrap();
        hermes_core::I18nCatalog::load(&home, None, "fr").unwrap()
    }

    #[test]
    fn default_state_translate_returns_exact_fallback_bytes() {
        let state = test_state();
        assert!(state.i18n.is_none());
        let fallback = " Context ";
        let translated = state.translate("tui.panel.context", fallback);
        assert_eq!(translated, fallback);
        assert_eq!(translated.as_bytes(), fallback.as_bytes());
        assert_eq!(
            state.translate("tui.missing.key", "Fallback é"),
            "Fallback é"
        );
    }

    #[test]
    fn i18n_catalog_overrides_known_key_and_falls_back_for_missing_keys() {
        let state = test_state().with_i18n_catalog(load_test_catalog());
        assert!(state.i18n.is_some());
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Prêt");
        assert_eq!(
            state.translate("tui.missing.label", "Exact fallback"),
            "Exact fallback"
        );

        let mut state = test_state();
        state.set_i18n_catalog(Some(load_test_catalog()));
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Prêt");
        state.set_i18n_catalog(None);
        assert!(state.i18n.is_none());
        assert_eq!(state.translate("tui.status.ready", "Ready"), "Ready");
    }

    #[test]
    fn explicit_translation_equal_to_key_beats_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            home.locales_dir().join("fr.yaml"),
            "tui:\n  status:\n    same: \"tui.status.same\"\n",
        )
        .unwrap();
        let catalog = hermes_core::I18nCatalog::load(&home, None, "fr").unwrap();
        let state = test_state().with_i18n_catalog(catalog);
        let key = "tui.status.same";
        let fallback = "Fallback";
        let translated = state.translate(key, fallback);
        assert_eq!(translated, key);
        assert_ne!(translated, fallback);
    }
}
