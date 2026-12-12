//! Application state, commands, events, and keyboard actions for the TUI.

#![forbid(unsafe_code)]

use chrono::{DateTime, Utc};
use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_core::{
    AgentEvent, ApprovalChoice, HermesError, SessionId, SessionMetadata, ThemeName, TokenUsage,
};
use hermes_security::approval::RiskLevel;

use crate::theme::Palette;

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
        /// Selected choice: once, session, or deny (zero through two).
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
        timestamp: DateTime<Utc>,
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
        timestamp: DateTime<Utc>,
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
    /// Optional `(level, message)` status banner.
    pub status_banner: Option<(String, String)>,
    /// Whether the application should terminate.
    pub should_quit: bool,
}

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
            status_banner: None,
            should_quit: false,
        }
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
                self.streaming_text.push_str(&delta);
            }
            AgentEvent::ReasoningDelta { delta } => {
                self.streaming_reasoning.push_str(&delta);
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
                    self.transcript.push(TranscriptEntry::Tool(ToolCard {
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
                    self.transcript.push(TranscriptEntry::Tool(ToolCard {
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
                self.transcript.push(TranscriptEntry::SystemNotice {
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
                    self.subagents.push(SubagentItem {
                        child_id,
                        label,
                        state,
                    });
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
                self.modal = ModalKind::Approval {
                    call_id,
                    tool,
                    command: command_preview,
                    reason,
                    risk: parse_risk_level(&risk),
                    selected: 0,
                };
            }
            AgentEvent::SessionSwitched {
                session_id,
                title,
                usage,
            } => {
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
            AgentEvent::TurnFailed { session_id, error } => {
                if session_id != self.session_id {
                    return;
                }
                self.is_busy = false;
                self.streaming_text.clear();
                self.streaming_reasoning.clear();
                self.set_status("error", error.clone());
                self.transcript.push(TranscriptEntry::SystemNotice {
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

        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('q' | 'c') => return Some(self.quit()),
                KeyCode::Char('k') => {
                    self.modal = ModalKind::CommandPalette {
                        query: String::new(),
                        selected: 0,
                    };
                    return None;
                }
                _ => {}
            }
        }
        if key.code == KeyCode::F(1) {
            self.modal = ModalKind::Help;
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
        let content = match final_response {
            Some(response) if !response.is_empty() => response,
            _ => streamed,
        };
        let reasoning = std::mem::take(&mut self.streaming_reasoning);
        let reasoning = if reasoning.is_empty() {
            None
        } else {
            Some(reasoning)
        };
        if content.is_empty() && reasoning.is_none() {
            return;
        }
        self.transcript.push(TranscriptEntry::Assistant {
            content,
            reasoning,
            show_reasoning: self.show_thinking,
            timestamp: Utc::now(),
        });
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
                KeyCode::Esc => {
                    self.modal = ModalKind::None;
                    None
                }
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
                KeyCode::Char('3') => Some(self.decide_approval(call_id, ApprovalChoice::Deny)),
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
        if keep_argument_space && matches!(command.name, "/theme" | "/model" | "/steer") {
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
            self.input_history.push(input.clone());
        }
        if input.starts_with('/') {
            self.execute_slash_command(&input)
        } else {
            self.transcript.push(TranscriptEntry::User {
                content: input.clone(),
                timestamp: Utc::now(),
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
            "/steer" => {
                if arguments.is_empty() {
                    self.set_status("warn", "Usage: /steer <instructions>");
                    None
                } else {
                    self.transcript.push(TranscriptEntry::User {
                        content: arguments.to_owned(),
                        timestamp: Utc::now(),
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

    fn set_status(&mut self, level: impl Into<String>, message: impl Into<String>) {
        self.status_banner = Some((level.into(), message.into()));
    }

    fn cancel_turn(&mut self) -> UiAction {
        self.is_busy = false;
        UiAction::CancelTurn
    }

    fn quit(&mut self) -> UiAction {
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
