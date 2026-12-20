//! Presentation projection and reusable line builders for the Hermes TUI.
//!
//! The sibling-owned [`crate::state`] module is the source of truth for the
//! application model.  This module deliberately consumes a narrow, structural
//! projection of that model so the renderer stays resilient while the state
//! event surface evolves independently.  All visual decisions live here: the
//! renderer only allocates rectangles and paints the lines produced below.

use std::env;

use hermes_core::ThemeName;
use hermes_security::RiskLevel;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthChar;

#[cfg(test)]
use self::debug::DebugParser;
use crate::markdown::render_markdown;
use crate::state::{
    AppState, DEFAULT_APPROVAL_SELECTION, ModalKind, SLASH_COMMANDS, TranscriptEntry, is_bidi_char,
    sanitize_terminal_inline,
};
use crate::theme::Palette;

/// Width at which the optional context sidebar is allowed to appear.
pub const SIDEBAR_MIN_WIDTH: u16 = 100;

/// Width of the right-hand context sidebar.
pub const SIDEBAR_WIDTH: u16 = 32;

/// Maximum number of slash suggestions shown by the autocomplete popover.
pub const MAX_SLASH_SUGGESTIONS: usize = 6;

/// Maximum number of palette rows shown at once.
pub const MAX_PALETTE_ROWS: usize = 10;

/// Maximum number of session rows shown at once.
pub const MAX_SESSION_ROWS: usize = 8;

/// Maximum reasoning lines rendered from one collapsed block when expanded.
const MAX_REASONING_LINES: usize = 12;

/// Localized replacement labels for translated panel and modal chrome.
///
/// The frame compositor builds one set per rendered frame whenever the
/// application state carries an attached [`hermes_core::I18nCatalog`]; every
/// value is sanitized before it reaches this struct, and `None` renders every
/// label with its default English text.
#[derive(Debug, Clone, Default)]
pub(crate) struct TuiLabels {
    /// `tui.hint.keybindings` — persistent keybinding hint bar.
    pub(crate) hint: String,
    /// `hubs.agentControls.transcriptTitle` — transcript panel title.
    pub(crate) transcript_title: String,
    /// `tui.panel.context` — context sidebar title.
    pub(crate) context_title: String,
    /// `tui.panel.compose` — composer panel title.
    pub(crate) compose_title: String,
    /// `tui.panel.commands` — slash popup title.
    pub(crate) commands_title: String,
    /// `prompt.approval.title` — approval modal title.
    pub(crate) approval_title: String,
    /// `tui.modal.commandPalette` — command palette title.
    pub(crate) palette_title: String,
    /// `pickers.session.title` — session picker title.
    pub(crate) session_picker_title: String,
    /// `help.quickHelp` — help modal title.
    pub(crate) help_title: String,
    /// `prompt.approval.once` — approval choice label.
    pub(crate) approval_once: String,
    /// `prompt.approval.session` — approval choice label.
    pub(crate) approval_session: String,
    /// `prompt.approval.always` — approval choice label.
    pub(crate) approval_always: String,
    /// `prompt.approval.deny` — approval choice label.
    pub(crate) approval_deny: String,
    /// `help.hotkeys` — help modal keyboard shortcut heading.
    pub(crate) help_hotkeys: String,
    /// `help.commonCommands` — help modal slash command heading.
    pub(crate) help_common_commands: String,
}

impl TuiLabels {
    /// Approval choice labels in `once`, `session`, `always`, `deny` order.
    ///
    /// The approval modal offers three of the four translated choices, keeping
    /// its `[1]` / `[2]` / `[3]` keyboard mapping identical in every language.
    pub(crate) fn approval_choices(&self) -> [&str; 4] {
        [
            self.approval_once.as_str(),
            self.approval_session.as_str(),
            self.approval_always.as_str(),
            self.approval_deny.as_str(),
        ]
    }
}

/// A compact, renderer-owned view of the application state.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct UiView {
    pub(crate) theme: ThemeName,
    pub(crate) no_color: bool,
    pub(crate) plan_mode: bool,
    pub(crate) profile: String,
    pub(crate) provider: String,
    pub(crate) model: String,
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
    pub(crate) cache_read_tokens: u64,
    pub(crate) cache_write_tokens: u64,
    pub(crate) transcript: Vec<TranscriptView>,
    pub(crate) streaming_text: String,
    pub(crate) reasoning_text: String,
    pub(crate) is_streaming: bool,
    pub(crate) input: String,
    pub(crate) cursor: usize,
    pub(crate) show_sidebar: bool,
    pub(crate) slash_suggestions: Vec<SlashSuggestion>,
    pub(crate) slash_selected: usize,
    pub(crate) modal: Option<ModalView>,
    pub(crate) command_query: String,
    pub(crate) command_selected: usize,
    pub(crate) sessions: Vec<SessionView>,
    pub(crate) session_query: String,
    pub(crate) session_selected: usize,
    pub(crate) subagents: Vec<SubagentView>,
    pub(crate) approval_tool: String,
    pub(crate) approval_action: String,
    pub(crate) approval_risk: Option<RiskLevel>,
    pub(crate) approval_reason: String,
    pub(crate) approval_selected: usize,
    pub(crate) status: Option<String>,
}

/// One transcript row after projection.
#[derive(Debug, Clone)]
pub(crate) enum TranscriptView {
    /// Human-authored prompt.
    User(String),
    /// Assistant response, optionally still streaming.
    Assistant { text: String, streaming: bool },
    /// Collapsible model reasoning.
    Reasoning {
        text: String,
        collapsed: bool,
        streaming: bool,
    },
    /// Tool execution card.
    Tool(ToolView),
    /// Informational system message.
    System(String),
    /// Error or refusal.
    Error(String),
}

/// Projected tool execution card.
#[derive(Debug, Clone)]
pub(crate) struct ToolView {
    pub(crate) name: String,
    pub(crate) state: ToolState,
    pub(crate) duration_ms: Option<u64>,
    pub(crate) preview: String,
    pub(crate) collapsed: bool,
}

/// Visual lifecycle state for a tool card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolState {
    /// Tool is executing.
    Running,
    /// Tool completed successfully.
    Ok,
    /// Tool failed or was denied.
    Failed,
    /// State was not reported.
    Unknown,
}

/// A slash command row.
#[derive(Debug, Clone, Default)]
pub(crate) struct SlashSuggestion {
    pub(crate) name: String,
    pub(crate) description: String,
}

/// A saved session row for the picker.
#[derive(Debug, Clone, Default)]
pub(crate) struct SessionView {
    pub(crate) id: String,
    pub(crate) title: String,
    pub(crate) detail: String,
}

/// A delegated subagent row for the sidebar.
#[derive(Debug, Clone, Default)]
pub(crate) struct SubagentView {
    pub(crate) label: String,
    pub(crate) status: String,
    pub(crate) running: bool,
}

/// Modal variants supported by the shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModalView {
    /// Human approval for a sensitive action.
    Approval,
    /// Fuzzy command search.
    CommandPalette,
    /// Saved session selection.
    SessionPicker,
    /// Keyboard and workflow help.
    Help,
}

const DEFAULT_APPROVAL_ACTION: &str = "A sensitive tool call is waiting for your decision.";
const DEFAULT_APPROVAL_REASON: &str = "Review the action before allowing it to continue.";

impl UiView {
    /// Project the live application state directly into renderer-owned values.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn from_state(state: &AppState) -> Self {
        let mut transcript = Vec::new();
        for entry in &state.transcript {
            match entry {
                TranscriptEntry::User { content, .. } => {
                    let clean = strip_bidi(content);
                    if !clean.is_empty() {
                        transcript.push(TranscriptView::User(clean));
                    }
                }
                TranscriptEntry::Assistant {
                    content,
                    reasoning,
                    show_reasoning,
                    ..
                } => {
                    let clean = strip_bidi(content);
                    if !clean.trim().is_empty() {
                        transcript.push(TranscriptView::Assistant {
                            text: clean,
                            streaming: false,
                        });
                    }
                    if let Some(reasoning) = reasoning {
                        let clean_reasoning = strip_bidi(reasoning);
                        if !clean_reasoning.trim().is_empty() {
                            transcript.push(TranscriptView::Reasoning {
                                text: clean_reasoning,
                                collapsed: !*show_reasoning,
                                streaming: false,
                            });
                        }
                    }
                }
                TranscriptEntry::Tool(card) => {
                    let name = strip_bidi(&card.name);
                    if !name.trim().is_empty() {
                        let tool_state = if card.running {
                            ToolState::Running
                        } else {
                            match card.ok {
                                Some(true) => ToolState::Ok,
                                Some(false) => ToolState::Failed,
                                None => ToolState::Unknown,
                            }
                        };
                        let raw_preview = if card.preview.is_empty() {
                            &card.summary
                        } else {
                            &card.preview
                        };
                        transcript.push(TranscriptView::Tool(ToolView {
                            name,
                            state: tool_state,
                            duration_ms: card.duration_ms,
                            preview: truncate_chars(&strip_bidi(raw_preview), 240),
                            collapsed: card.collapsed,
                        }));
                    }
                }
                TranscriptEntry::SystemNotice { level, message } => {
                    let clean = strip_bidi(message);
                    if !clean.is_empty() {
                        let lower = level.to_ascii_lowercase();
                        if lower.contains("error") || lower.contains("fail") {
                            transcript.push(TranscriptView::Error(clean));
                        } else {
                            transcript.push(TranscriptView::System(clean));
                        }
                    }
                }
            }
        }

        let streaming_text = strip_bidi(&state.streaming_text);
        let reasoning_text = strip_bidi(&state.streaming_reasoning);
        if !reasoning_text.trim().is_empty() {
            transcript.push(TranscriptView::Reasoning {
                text: reasoning_text.clone(),
                collapsed: false,
                streaming: true,
            });
        }
        if !streaming_text.trim().is_empty() {
            transcript.push(TranscriptView::Assistant {
                text: streaming_text.clone(),
                streaming: true,
            });
        }

        let mut modal = None;
        let mut command_query = String::new();
        let mut command_selected = 0;
        let mut session_query = String::new();
        let mut session_selected = 0;
        let mut approval_tool = String::new();
        let mut approval_action = DEFAULT_APPROVAL_ACTION.to_owned();
        let mut approval_risk = None;
        let mut approval_reason = DEFAULT_APPROVAL_REASON.to_owned();
        let mut approval_selected = DEFAULT_APPROVAL_SELECTION;

        match &state.modal {
            ModalKind::None => {}
            ModalKind::Approval {
                tool,
                command,
                risk,
                reason,
                selected,
                ..
            } => {
                modal = Some(ModalView::Approval);
                approval_tool = strip_bidi(tool);
                let clean_command = strip_bidi(command);
                if !clean_command.is_empty() {
                    approval_action = clean_command;
                }
                approval_risk = Some(*risk);
                let clean_reason = strip_bidi(reason);
                if !clean_reason.is_empty() {
                    approval_reason = clean_reason;
                }
                approval_selected = (*selected).min(DEFAULT_APPROVAL_SELECTION);
            }
            ModalKind::CommandPalette { query, selected } => {
                modal = Some(ModalView::CommandPalette);
                command_query = strip_bidi(query);
                command_selected = *selected;
            }
            ModalKind::SessionPicker { query, selected } => {
                modal = Some(ModalView::SessionPicker);
                session_query = strip_bidi(query);
                session_selected = *selected;
            }
            ModalKind::Help => {
                modal = Some(ModalView::Help);
            }
        }

        let input = strip_bidi(&state.composer);
        let cursor = input.chars().count();
        let no_color =
            state.no_color || env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty());

        Self {
            theme: state.theme,
            no_color,
            plan_mode: state.plan_mode,
            profile: sanitize_terminal_inline(&state.profile),
            provider: sanitize_terminal_inline(&state.provider),
            model: sanitize_terminal_inline(&state.model),
            input_tokens: state.usage.input_tokens,
            output_tokens: state.usage.output_tokens,
            cache_read_tokens: state.usage.cache_read_tokens,
            cache_write_tokens: state.usage.cache_write_tokens,
            transcript,
            streaming_text,
            reasoning_text,
            is_streaming: state.is_busy,
            input,
            cursor,
            show_sidebar: state.show_sidebar,
            slash_suggestions: state
                .slash_suggestions
                .iter()
                .take(MAX_SLASH_SUGGESTIONS)
                .map(|suggestion| SlashSuggestion {
                    name: strip_bidi(suggestion.name),
                    description: strip_bidi(suggestion.description),
                })
                .collect(),
            slash_selected: state.slash_selected,
            modal,
            command_query,
            command_selected,
            sessions: state
                .sessions
                .iter()
                .map(|session| {
                    let session_provider = strip_bidi(&session.provider);
                    let session_model = strip_bidi(&session.model);
                    let detail = match (session_provider.is_empty(), session_model.is_empty()) {
                        (false, false) => format!("{session_provider} / {session_model}"),
                        (false, true) => session_provider,
                        (true, false) => session_model,
                        (true, true) => String::new(),
                    };
                    SessionView {
                        id: strip_bidi(session.id.as_str()),
                        title: strip_bidi(&session.title),
                        detail,
                    }
                })
                .collect(),
            session_query,
            session_selected,
            subagents: state
                .subagents
                .iter()
                .map(|agent| {
                    let status = strip_bidi(&agent.state);
                    let running = subagent_is_running(&status);
                    SubagentView {
                        label: strip_bidi(&agent.label),
                        status,
                        running,
                    }
                })
                .collect(),
            approval_tool,
            approval_action,
            approval_risk,
            approval_reason,
            approval_selected,
            status: state
                .status_banner
                .as_ref()
                .map(|(_, message)| sanitize_terminal_inline(message))
                .filter(|message| !message.is_empty()),
        }
    }

    /// Project a pretty-Debug state representation for snapshot tests.
    #[cfg(test)]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn from_debug(raw: &str) -> Self {
        let root = DebugParser::new(raw).parse();
        let mut transcript = Vec::new();
        if let Some(items) =
            field(&root, &["transcript", "entries", "messages"]).and_then(list_items)
        {
            for entry in items {
                transcript.extend(project_entry(entry));
            }
        }

        let streaming_text = field_string(
            &root,
            &[
                "streaming_text",
                "live_text",
                "partial_response",
                "assistant_delta",
                "assistant_buffer",
                "response_text",
                "stream_buffer",
            ],
        )
        .unwrap_or_default();
        let reasoning_text = field_string(
            &root,
            &[
                "streaming_reasoning",
                "reasoning_text",
                "live_reasoning",
                "current_reasoning",
                "thinking",
                "reasoning_buffer",
            ],
        )
        .unwrap_or_default();
        let is_streaming = field_bool(
            &root,
            &[
                "is_streaming",
                "is_busy",
                "streaming",
                "generating",
                "turn_active",
            ],
        )
        .unwrap_or(false);

        if !reasoning_text.trim().is_empty() {
            transcript.push(TranscriptView::Reasoning {
                text: reasoning_text.clone(),
                collapsed: false,
                streaming: true,
            });
        }
        if !streaming_text.trim().is_empty() {
            transcript.push(TranscriptView::Assistant {
                text: streaming_text.clone(),
                streaming: true,
            });
        }

        let slash_suggestions = field(&root, &["slash_suggestions", "suggestions"])
            .and_then(list_items)
            .map_or_default(|items| {
                items
                    .iter()
                    .filter_map(project_slash)
                    .filter(|item| !item.name.is_empty())
                    .take(MAX_SLASH_SUGGESTIONS)
                    .collect()
            });

        let sessions = field(&root, &["sessions", "session_list", "saved_sessions"])
            .and_then(list_items)
            .map_or_default(|items| items.iter().map(project_session).collect());

        let subagents = field(&root, &["subagents", "active_subagents", "delegations"])
            .and_then(list_items)
            .map_or_default(|items| items.iter().map(project_subagent).collect());

        let theme = parse_theme(
            &field(&root, &["theme", "theme_name", "active_theme"])
                .map_or_else(|| "dark".to_owned(), debug::variant),
        );

        let no_color = field_bool(&root, &["no_color", "monochrome"]).unwrap_or(false);

        let usage = field(&root, &["usage", "token_usage", "tokens"]);
        let modal = project_modal(&root);
        let modal_value = field(&root, &["modal", "active_modal", "modal_kind"]);
        let approval = field(&root, &["approval", "pending_approval", "approval_request"])
            .or_else(|| modal_value.filter(|_| modal == Some(ModalView::Approval)));
        let palette_modal = modal_value.filter(|_| modal == Some(ModalView::CommandPalette));
        let session_modal = modal_value.filter(|_| modal == Some(ModalView::SessionPicker));

        let input = field_string(&root, &["input", "composer", "prompt", "input_buffer"])
            .unwrap_or_default();
        let cursor = field_number(&root, &["cursor", "cursor_pos", "cursor_index"])
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or_else(|| input.chars().count());
        let status = field_string(&root, &["status", "toast", "banner"]).or_else(|| {
            field(&root, &["status_banner"]).and_then(|value| match debug::unwrap_some(value) {
                debug::DebugValue::Tuple { items, .. } if items.len() == 2 => {
                    debug::as_text(&items[1])
                }
                other => debug::as_text(other),
            })
        });

        let mut view = Self {
            theme,
            no_color,
            profile: field_string(&root, &["profile", "profile_name", "profile_id"])
                .unwrap_or_else(|| "default".to_owned()),
            provider: field_string(&root, &["provider", "provider_name"])
                .unwrap_or_else(|| "auto".to_owned()),
            model: field_string(&root, &["model", "model_name"])
                .unwrap_or_else(|| "auto".to_owned()),
            input_tokens: usage
                .and_then(|value| number_field(value, &["input_tokens", "input", "prompt_tokens"]))
                .unwrap_or(0),
            output_tokens: usage
                .and_then(|value| {
                    number_field(value, &["output_tokens", "output", "completion_tokens"])
                })
                .unwrap_or(0),
            cache_read_tokens: usage
                .and_then(|value| {
                    number_field(value, &["cache_read_tokens", "cache_read", "cached_tokens"])
                })
                .unwrap_or(0),
            cache_write_tokens: usage
                .and_then(|value| {
                    number_field(
                        value,
                        &["cache_write_tokens", "cache_write", "cache_creation_tokens"],
                    )
                })
                .unwrap_or(0),
            transcript,
            streaming_text,
            reasoning_text,
            is_streaming,
            input,
            cursor,
            show_sidebar: field_bool(&root, &["show_sidebar", "sidebar_visible"]).unwrap_or(false),
            plan_mode: field_bool(&root, &["plan_mode"]).unwrap_or(false),
            slash_suggestions,
            slash_selected: field_number(
                &root,
                &[
                    "slash_selected",
                    "slash_index",
                    "suggestion_selected",
                    "suggestion_index",
                ],
            )
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0),
            modal,
            command_query: field_string(
                &root,
                &[
                    "command_query",
                    "palette_query",
                    "command_palette_query",
                    "filter",
                ],
            )
            .or_else(|| palette_modal.and_then(|value| field_string(value, &["query"])))
            .unwrap_or_default(),
            command_selected: field_number(
                &root,
                &[
                    "command_selected",
                    "palette_selected",
                    "command_palette_selected",
                    "command_index",
                ],
            )
            .or_else(|| palette_modal.and_then(|value| field_number(value, &["selected"])))
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0),
            sessions,
            session_query: field_string(&root, &["session_query"])
                .or_else(|| session_modal.and_then(|value| field_string(value, &["query"])))
                .unwrap_or_default(),
            session_selected: field_number(
                &root,
                &["session_selected", "session_index", "selected_session"],
            )
            .or_else(|| session_modal.and_then(|value| field_number(value, &["selected"])))
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(0),
            subagents,
            approval_tool: approval
                .and_then(|value| field_string(value, &["tool", "tool_name"]))
                .unwrap_or_default(),
            approval_action: approval
                .and_then(|value| {
                    field_string(
                        value,
                        &[
                            "action", "command", "label", "summary", "prompt", "request", "tool",
                            "name",
                        ],
                    )
                })
                .or_else(|| {
                    field_string(
                        &root,
                        &["approval_action", "approval_label", "pending_action"],
                    )
                })
                .unwrap_or_else(|| DEFAULT_APPROVAL_ACTION.to_owned()),
            approval_risk: approval
                .and_then(|value| field_string(value, &["risk", "risk_level"]))
                .or_else(|| field_string(&root, &["approval_risk", "risk"]))
                .map(|raw_risk| parse_debug_risk(&raw_risk)),
            approval_reason: approval
                .and_then(|value| field_string(value, &["reason", "description", "detail"]))
                .or_else(|| field_string(&root, &["approval_reason"]))
                .unwrap_or_else(|| DEFAULT_APPROVAL_REASON.to_owned()),
            approval_selected: approval
                .and_then(|value| field_number(value, &["selected"]))
                .and_then(|value| usize::try_from(value).ok())
                .map_or(DEFAULT_APPROVAL_SELECTION, |value| {
                    value.min(DEFAULT_APPROVAL_SELECTION)
                }),
            status,
        };
        view.strip_bidi_all();
        view.cursor = view.cursor.min(view.input.chars().count());
        view
    }

    #[cfg(test)]
    fn strip_bidi_all(&mut self) {
        self.profile = sanitize_terminal_inline(&self.profile);
        self.provider = sanitize_terminal_inline(&self.provider);
        self.model = sanitize_terminal_inline(&self.model);
        strip_bidi_in_place(&mut self.streaming_text);
        strip_bidi_in_place(&mut self.reasoning_text);
        strip_bidi_in_place(&mut self.input);
        strip_bidi_in_place(&mut self.command_query);
        strip_bidi_in_place(&mut self.session_query);
        strip_bidi_in_place(&mut self.approval_tool);
        strip_bidi_in_place(&mut self.approval_action);
        strip_bidi_in_place(&mut self.approval_reason);
        if let Some(status) = &mut self.status {
            *status = sanitize_terminal_inline(status);
        }
        for entry in &mut self.transcript {
            match entry {
                TranscriptView::User(text)
                | TranscriptView::System(text)
                | TranscriptView::Error(text)
                | TranscriptView::Assistant { text, .. }
                | TranscriptView::Reasoning { text, .. } => strip_bidi_in_place(text),
                TranscriptView::Tool(tool) => {
                    strip_bidi_in_place(&mut tool.name);
                    strip_bidi_in_place(&mut tool.preview);
                }
            }
        }
        for suggestion in &mut self.slash_suggestions {
            strip_bidi_in_place(&mut suggestion.name);
            strip_bidi_in_place(&mut suggestion.description);
        }
        for session in &mut self.sessions {
            strip_bidi_in_place(&mut session.id);
            strip_bidi_in_place(&mut session.title);
            strip_bidi_in_place(&mut session.detail);
        }
        for agent in &mut self.subagents {
            strip_bidi_in_place(&mut agent.label);
            strip_bidi_in_place(&mut agent.status);
        }
    }

    /// Whether the transcript has any meaningful content.
    pub(crate) fn is_empty(&self) -> bool {
        self.transcript.is_empty()
            && self.streaming_text.trim().is_empty()
            && self.reasoning_text.trim().is_empty()
            && !self.is_streaming
    }

    /// Cache hit percentage used by the header and sidebar.
    pub(crate) fn cache_percent(&self) -> u64 {
        let cached = self
            .cache_read_tokens
            .saturating_add(self.cache_write_tokens);
        let denominator = self.input_tokens.saturating_add(cached);
        cached
            .saturating_mul(100)
            .checked_div(denominator)
            .unwrap_or(0)
    }
}

/// Build a palette using the active theme and `NO_COLOR` flag.
pub(crate) fn palette_for(view: &UiView) -> Palette {
    Palette::for_theme(view.theme, view.no_color)
}

/// Human-readable theme label.
pub(crate) fn theme_label(theme: ThemeName) -> &'static str {
    match theme {
        ThemeName::Dark => "dark",
        ThemeName::Light => "light",
        ThemeName::HighContrastDark => "high-contrast-dark",
        ThemeName::HighContrastLight => "high-contrast-light",
    }
}

/// Build the one-line top header.
pub(crate) fn header_line(view: &UiView, palette: &Palette) -> Line<'static> {
    let badge = Style::default()
        .fg(palette.text_primary)
        .bg(palette.elevated)
        .add_modifier(Modifier::BOLD);
    let pill = Style::default()
        .fg(palette.text_secondary)
        .bg(palette.inset);
    let muted = Style::default().fg(palette.text_muted);
    let accent = Style::default()
        .fg(palette.accent_primary)
        .add_modifier(Modifier::BOLD);

    let mut spans = vec![
        Span::styled(" ◆ HERMES ", accent),
        Span::raw(" "),
        Span::styled(format!(" {} ", view.profile), badge),
        Span::raw(" "),
        Span::styled(
            format!(" {} / {} ", view.provider, view.model),
            pill.add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(format!("↑{} ", compact_count(view.input_tokens)), muted),
        Span::styled(format!("↓{} ", compact_count(view.output_tokens)), muted),
        Span::styled(format!("cache {}%", view.cache_percent()), muted),
        Span::raw("  "),
        Span::styled(
            format!(" {} ", theme_label(view.theme)),
            Style::default()
                .fg(palette.text_secondary)
                .bg(palette.elevated),
        ),
        Span::styled("  Ctrl+K ", Style::default().fg(palette.accent_primary)),
    ];
    if view.plan_mode {
        spans.push(Span::styled(
            " PLAN ",
            Style::default()
                .fg(palette.warning)
                .bg(palette.warning_bg)
                .add_modifier(Modifier::BOLD),
        ));
    }
    Line::from(spans)
}

/// Lines for the calm empty-state welcome card.
pub(crate) fn welcome_lines(view: &UiView, palette: &Palette) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::from(""),
        Line::styled(
            "◇  Welcome to Hermes",
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        )
        .alignment(ratatui::layout::Alignment::Center),
        Line::from(""),
        Line::styled(
            "Ask anything. I can inspect your workspace, run tools, and ship changes.",
            Style::default().fg(palette.text_secondary),
        )
        .alignment(ratatui::layout::Alignment::Center),
        Line::styled(
            format!(
                "Type /help for commands · Ctrl+K for the palette · profile {}",
                view.profile
            ),
            Style::default().fg(palette.text_muted),
        )
        .alignment(ratatui::layout::Alignment::Center),
    ];
    if let Some(status) = &view.status {
        lines.push(Line::from(""));
        lines.push(
            Line::styled(status.clone(), Style::default().fg(palette.text_muted))
                .alignment(ratatui::layout::Alignment::Center),
        );
    }
    lines
}

/// Projected transcript rows into styled terminal lines.
pub(crate) fn transcript_lines(
    view: &UiView,
    palette: &Palette,
    width: usize,
) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let width = width.max(12);

    for entry in &view.transcript {
        match entry {
            TranscriptView::User(text) => {
                push_blank(&mut lines);
                push_text_lines(
                    &mut lines,
                    text,
                    "› ",
                    Style::default()
                        .fg(palette.accent_primary)
                        .add_modifier(Modifier::BOLD),
                    Style::default().fg(palette.text_primary),
                );
                push_blank(&mut lines);
            }
            TranscriptView::Assistant { text, streaming } => {
                push_blank(&mut lines);
                lines.push(Line::from(Span::styled(
                    "◇ Hermes",
                    Style::default()
                        .fg(palette.accent_primary)
                        .add_modifier(Modifier::BOLD),
                )));
                let mut rendered = render_markdown(text, palette, width);
                if *streaming {
                    append_cursor(&mut rendered, palette);
                }
                lines.extend(rendered);
                push_blank(&mut lines);
            }
            TranscriptView::Reasoning {
                text,
                collapsed,
                streaming,
            } => {
                let glyph = if *collapsed { "▸" } else { "▾" };
                let suffix = if *streaming { " · live" } else { "" };
                lines.push(Line::from(vec![
                    Span::styled(format!("{glyph} "), Style::default().fg(palette.warning)),
                    Span::styled(
                        "Reasoning",
                        Style::default()
                            .fg(palette.warning)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("  {} chars{suffix}", text.chars().count()),
                        Style::default().fg(palette.text_muted),
                    ),
                ]));
                if !*collapsed {
                    push_reasoning_lines(&mut lines, text, palette);
                }
                push_blank(&mut lines);
            }
            TranscriptView::Tool(tool) => {
                lines.push(tool_header_line(tool, palette));
                if !tool.collapsed && !tool.preview.trim().is_empty() {
                    push_preview_lines(&mut lines, &tool.preview, palette);
                }
                push_blank(&mut lines);
            }
            TranscriptView::System(text) => {
                lines.push(Line::from(vec![
                    Span::styled("ℹ ", Style::default().fg(palette.info)),
                    Span::styled(text.clone(), Style::default().fg(palette.text_secondary)),
                ]));
            }
            TranscriptView::Error(text) => {
                lines.push(Line::from(vec![
                    Span::styled("✗ ", Style::default().fg(palette.danger)),
                    Span::styled(text.clone(), Style::default().fg(palette.danger)),
                ]));
            }
        }
    }

    if view.is_streaming
        && view.streaming_text.trim().is_empty()
        && view.reasoning_text.trim().is_empty()
    {
        lines.push(Line::from(vec![
            Span::styled(
                "▍ ",
                Style::default()
                    .fg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                "Thinking…",
                Style::default()
                    .fg(palette.text_muted)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
    }

    if let Some(status) = &view.status {
        lines.push(Line::from(Span::styled(
            format!("  {status}"),
            Style::default().fg(palette.text_muted),
        )));
    }

    lines
}

/// Build a tool card headline with status icon, duration badge, and preview cue.
pub(crate) fn tool_header_line(tool: &ToolView, palette: &Palette) -> Line<'static> {
    let (icon, label, color) = match tool.state {
        ToolState::Running => ("⠋", "running", palette.info),
        ToolState::Ok => ("✓", "ok", palette.ok),
        ToolState::Failed => ("✗", "failed", palette.danger),
        ToolState::Unknown => ("·", "tool", palette.text_muted),
    };
    let mut spans = vec![
        Span::styled(
            format!("{icon} "),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{} ", tool.name),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some(duration) = tool.duration_ms {
        spans.push(Span::styled(
            format!(" {} ", format_duration(duration)),
            Style::default()
                .fg(palette.text_secondary)
                .bg(palette.inset),
        ));
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled(
        label,
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    ));
    if tool.collapsed {
        spans.push(Span::styled("  ▸", Style::default().fg(palette.text_muted)));
    }
    Line::from(spans)
}

/// Build the one-line composer editor with a visible caret.
pub(crate) fn composer_line(view: &UiView, palette: &Palette, width: u16) -> Line<'static> {
    let prompt = Span::styled(
        "❯ ",
        Style::default()
            .fg(palette.accent_primary)
            .add_modifier(Modifier::BOLD),
    );
    if view.input.is_empty() {
        return Line::from(vec![
            prompt,
            Span::styled("Ask Hermes…", Style::default().fg(palette.text_muted)),
            Span::styled(
                "▏",
                Style::default()
                    .fg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD),
            ),
        ]);
    }

    let available = usize::from(width.saturating_sub(4)).max(8);
    let chars: Vec<char> = view.input.chars().collect();
    let cursor = view.cursor.min(chars.len());
    let start = cursor.saturating_sub(available.saturating_sub(1));
    let end = (start + available).min(chars.len());
    let before: String = chars[start..cursor].iter().collect();
    let after: String = chars[cursor..end].iter().collect();
    let more_left = if start > 0 { "…" } else { "" };
    let more_right = if end < chars.len() { "…" } else { "" };

    Line::from(vec![
        prompt,
        Span::styled(
            format!("{more_left}{before}"),
            Style::default().fg(palette.text_primary),
        ),
        Span::styled(
            "▏",
            Style::default()
                .fg(palette.accent_primary)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{after}{more_right}"),
            Style::default().fg(palette.text_secondary),
        ),
    ])
}

/// Build the persistent keybinding hint bar.
pub(crate) fn hint_line(palette: &Palette) -> Line<'static> {
    Line::styled(
        "Enter send · Ctrl+K palette · Ctrl+T theme · Ctrl+B sidebar · Esc cancel",
        Style::default().fg(palette.text_muted),
    )
    .alignment(ratatui::layout::Alignment::Center)
}

/// Build the right-hand context sidebar.
pub(crate) fn sidebar_lines(view: &UiView, palette: &Palette) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    lines.push(section_line("ACTIVE SUBAGENTS", palette));
    if view.subagents.is_empty() {
        lines.push(Line::styled(
            "  No active subagents",
            Style::default().fg(palette.text_muted),
        ));
    } else {
        for agent in &view.subagents {
            let color = if agent.running {
                palette.info
            } else if agent.status.to_ascii_lowercase().contains("fail") {
                palette.danger
            } else {
                palette.ok
            };
            lines.push(Line::from(vec![
                Span::styled("  ● ", Style::default().fg(color)),
                Span::styled(
                    agent.label.clone(),
                    Style::default().fg(palette.text_primary),
                ),
                Span::styled(
                    format!("  {}", agent.status),
                    Style::default().fg(palette.text_muted),
                ),
            ]));
        }
    }

    lines.push(Line::from(""));
    lines.push(section_line("SESSION", palette));
    lines.push(Line::from(vec![
        Span::styled("  profile  ", Style::default().fg(palette.text_muted)),
        Span::styled(
            view.profile.clone(),
            Style::default().fg(palette.text_primary),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  provider ", Style::default().fg(palette.text_muted)),
        Span::styled(
            view.provider.clone(),
            Style::default().fg(palette.text_secondary),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  model    ", Style::default().fg(palette.text_muted)),
        Span::styled(
            view.model.clone(),
            Style::default().fg(palette.text_secondary),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  tokens   ", Style::default().fg(palette.text_muted)),
        Span::styled(
            format!(
                "{} in · {} out",
                compact_count(view.input_tokens),
                compact_count(view.output_tokens)
            ),
            Style::default().fg(palette.text_secondary),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  cache    ", Style::default().fg(palette.text_muted)),
        Span::styled(
            format!("{}% hit", view.cache_percent()),
            Style::default().fg(palette.ok),
        ),
    ]));

    lines.push(Line::from(""));
    lines.push(section_line("QUICK KEYS", palette));
    for (key, action) in [
        ("Ctrl+K", "palette"),
        ("Ctrl+T", "theme"),
        ("Ctrl+B", "sidebar"),
        ("Esc", "cancel"),
    ] {
        lines.push(Line::from(vec![
            Span::styled(
                format!("  {key:<6} "),
                Style::default()
                    .fg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(action, Style::default().fg(palette.text_muted)),
        ]));
    }
    lines
}

/// Build slash autocomplete rows.
pub(crate) fn slash_popup_lines(
    view: &UiView,
    palette: &Palette,
    width: u16,
) -> Vec<Line<'static>> {
    let inner_width = usize::from(width.saturating_sub(2)).max(8);
    view.slash_suggestions
        .iter()
        .enumerate()
        .take(MAX_SLASH_SUGGESTIONS)
        .map(|(index, suggestion)| {
            let selected =
                index == clamp_selection(view.slash_selected, view.slash_suggestions.len());
            let name = padded(&suggestion.name, 16.min(inner_width));
            let description_budget = inner_width.saturating_sub(name.chars().count() + 1);
            let description = truncate_chars(&suggestion.description, description_budget);
            let style = if selected {
                Style::default()
                    .fg(palette.accent_fg)
                    .bg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            let detail_style = if selected {
                style
            } else {
                Style::default().fg(palette.text_muted)
            };
            Line::from(vec![
                Span::styled(format!(" {name} "), style),
                Span::styled(description, detail_style),
            ])
        })
        .collect()
}

/// Build approval modal content, translating the choice labels when a
/// localized label set is attached.
pub(crate) fn approval_modal_lines(
    view: &UiView,
    palette: &Palette,
    labels: Option<&TuiLabels>,
) -> Vec<Line<'static>> {
    let mut header = vec![Span::styled(
        "⚠  Approval required",
        Style::default()
            .fg(palette.warning)
            .add_modifier(Modifier::BOLD),
    )];
    if let Some(risk) = view.approval_risk {
        let (label, style) = risk_badge(risk, palette);
        header.push(Span::raw("   "));
        header.push(Span::styled(format!("[{label}]"), style));
    }

    let mut lines = vec![Line::from(header), Line::from("")];
    if !view.approval_tool.is_empty() {
        lines.push(Line::from(vec![
            Span::styled("  Tool    ", Style::default().fg(palette.text_muted)),
            Span::styled(
                truncate_display_width(&single_line(&view.approval_tool), 56),
                Style::default()
                    .fg(palette.text_primary)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
    }
    lines.push(Line::from(vec![
        Span::styled("  Action  ", Style::default().fg(palette.text_muted)),
        Span::styled(
            truncate_display_width(&single_line(&view.approval_action), 56),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
    ]));
    lines.push(Line::from(vec![
        Span::styled("  Reason  ", Style::default().fg(palette.text_muted)),
        Span::styled(
            truncate_display_width(&single_line(&view.approval_reason), 56),
            Style::default().fg(palette.text_muted),
        ),
    ]));
    lines.push(Line::from(""));

    let selected = view.approval_selected.min(DEFAULT_APPROVAL_SELECTION);
    let [once, session, _always, deny] = labels.map_or(
        ["Approve once", "Approve session", "Always allow", "Deny"],
        TuiLabels::approval_choices,
    );
    let choices = [
        (format!("[1] {once}"), palette.ok),
        (format!("[2] {session}"), palette.info),
        (format!("[3] {deny}"), palette.danger),
    ];
    let mut choice_spans = Vec::with_capacity(5);
    for (index, (label, color)) in choices.into_iter().enumerate() {
        if index > 0 {
            choice_spans.push(Span::raw("  "));
        }
        let active = index == selected;
        let marker = if active { "▸ " } else { "  " };
        let style = if active {
            let mut active_style = Style::default()
                .fg(palette.accent_fg)
                .bg(color)
                .add_modifier(Modifier::BOLD);
            if palette.no_color {
                active_style = active_style.add_modifier(Modifier::REVERSED);
            }
            active_style
        } else {
            Style::default().fg(color)
        };
        choice_spans.push(Span::styled(format!("{marker}{label}"), style));
    }
    lines.push(Line::from(choice_spans));
    lines.push(Line::from(""));
    lines.push(Line::styled(
        "←→ select · Enter confirm · 1 / 2 / 3 choose · Esc deny",
        Style::default().fg(palette.text_muted),
    ));
    lines
}

fn risk_badge(risk: RiskLevel, palette: &Palette) -> (&'static str, Style) {
    match risk {
        RiskLevel::Low => (
            "LOW",
            Style::default().fg(palette.ok).add_modifier(Modifier::BOLD),
        ),
        RiskLevel::Medium => (
            "MEDIUM",
            Style::default()
                .fg(palette.warning)
                .add_modifier(Modifier::BOLD),
        ),
        RiskLevel::High => (
            "HIGH",
            Style::default()
                .fg(palette.danger)
                .add_modifier(Modifier::BOLD),
        ),
        RiskLevel::Critical => {
            let mut style = Style::default()
                .fg(palette.accent_fg)
                .bg(palette.danger)
                .add_modifier(Modifier::BOLD);
            if palette.no_color {
                style = style.add_modifier(Modifier::REVERSED);
            }
            ("CRITICAL", style)
        }
    }
}

/// Build command-palette modal content.
pub(crate) fn command_palette_lines(view: &UiView, palette: &Palette) -> Vec<Line<'static>> {
    let query = view.command_query.trim().trim_start_matches('/');
    let catalog = command_catalog();
    let matches: Vec<&SlashSuggestion> = catalog
        .iter()
        .filter(|command| {
            query.is_empty()
                || command
                    .name
                    .trim_start_matches('/')
                    .to_ascii_lowercase()
                    .contains(&query.to_ascii_lowercase())
                || command
                    .description
                    .to_ascii_lowercase()
                    .contains(&query.to_ascii_lowercase())
        })
        .take(MAX_PALETTE_ROWS)
        .collect();

    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                "❯ ",
                Style::default()
                    .fg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                view.command_query.clone(),
                Style::default().fg(palette.text_primary),
            ),
            Span::styled(
                "▏",
                Style::default()
                    .fg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
    ];

    if matches.is_empty() {
        lines.push(Line::styled(
            "  No matching commands",
            Style::default().fg(palette.text_muted),
        ));
    } else {
        let selected = clamp_selection(view.command_selected, matches.len());
        for (index, command) in matches.iter().enumerate() {
            let active = index == selected;
            let style = if active {
                Style::default()
                    .fg(palette.accent_fg)
                    .bg(palette.accent_primary)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            let detail = if active {
                style
            } else {
                Style::default().fg(palette.text_muted)
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {:<16} ", command.name), style),
                Span::styled(command.description.clone(), detail),
            ]));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::styled(
        "↑↓ navigate · Enter run · Esc close",
        Style::default().fg(palette.text_muted),
    ));
    lines
}

/// Build saved-session picker content.
pub(crate) fn session_picker_lines(view: &UiView, palette: &Palette) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    if view.sessions.is_empty() {
        lines.push(Line::styled(
            "No saved sessions yet.",
            Style::default().fg(palette.text_muted),
        ));
        lines.push(Line::from(""));
        lines.push(Line::styled(
            "Start a new conversation with /new.",
            Style::default().fg(palette.text_secondary),
        ));
        return lines;
    }

    let query = view.session_query.trim().to_lowercase();
    let matching: Vec<&SessionView> = view
        .sessions
        .iter()
        .filter(|session| {
            query.is_empty()
                || session.title.to_lowercase().contains(&query)
                || session.id.to_lowercase().contains(&query)
        })
        .collect();
    if matching.is_empty() {
        lines.push(Line::styled(
            "No matching sessions.",
            Style::default().fg(palette.text_muted),
        ));
        return lines;
    }

    let selected = clamp_selection(view.session_selected, matching.len());
    for (index, session) in matching.iter().take(MAX_SESSION_ROWS).enumerate() {
        let active = index == selected;
        let style = if active {
            Style::default()
                .fg(palette.accent_fg)
                .bg(palette.accent_primary)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_primary)
        };
        let detail_style = if active {
            style
        } else {
            Style::default().fg(palette.text_muted)
        };
        lines.push(Line::from(vec![
            Span::styled(format!(" {} ", if active { "▸" } else { " " }), style),
            Span::styled(format!("{:<28}", truncate_chars(&session.title, 28)), style),
            Span::styled(
                format!("  {}", truncate_chars(&session.id, 12)),
                detail_style,
            ),
        ]));
        if !session.detail.is_empty() {
            lines.push(Line::styled(
                format!("    {}", session.detail),
                Style::default().fg(palette.text_muted),
            ));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::styled(
        "↑↓ navigate · Enter switch · Esc close",
        Style::default().fg(palette.text_muted),
    ));
    lines
}

/// Build the help modal content covering keyboard shortcuts and every entry in
/// [`SLASH_COMMANDS`], translating the section headings when a localized label
/// set is attached.
///
/// The layout adapts to the modal's real text area (`width` usable columns,
/// `height` usable rows): every two-column row scales its description columns
/// to `width` so rows never wrap, and the section stack compacts to fit
/// `height` with the version footer pinned as the last visible row.  The
/// hotkey section yields before any command row; below the minimum height the
/// command list itself is truncated behind an enlargement hint.
pub(crate) fn help_modal_lines(
    palette: &Palette,
    labels: Option<&TuiLabels>,
    width: usize,
    height: usize,
) -> Vec<Line<'static>> {
    let heading = Style::default()
        .fg(palette.accent_primary)
        .add_modifier(Modifier::BOLD);
    let secondary = Style::default().fg(palette.text_secondary);
    let muted = Style::default().fg(palette.text_muted);
    let hotkeys = labels.map_or("Hermes keyboard shortcuts", |l| l.help_hotkeys.as_str());
    let commands = labels.map_or("Slash commands", |l| l.help_common_commands.as_str());
    // `truncate_chars` may append an ellipsis beyond its budget, so every
    // hard width bound reserves one column for it.
    let bounded = width.saturating_sub(1);
    let footer = Line::styled(
        truncate_chars(&format!("hermes-tui {}", crate::CRATE_VERSION), bounded),
        muted,
    );
    let hint = Line::styled(
        truncate_chars("… more keys and commands on a larger terminal", bounded),
        muted,
    );
    if height <= 1 {
        return vec![footer];
    }

    // Each two-column row splits the usable width into two columns separated
    // by two spaces.  Keys and names keep their natural fixed widths; the
    // description columns absorb the remaining space minus the column the
    // ellipsis may occupy, so scaled rows never wrap.
    let half = width.saturating_sub(2) / 2;
    let key_width = 8.min(half);
    let action_width = half.saturating_sub(key_width + 1).min(23);
    let name_width = 10.min(half);
    let description_width = half.saturating_sub(name_width + 1).min(19);

    let mut hotkey_rows = vec![Line::styled(truncate_chars(hotkeys, bounded), heading)];
    for ((left_key, left_action), (right_key, right_action)) in [
        (("Enter", "send prompt"), ("Ctrl+K", "command palette")),
        (("Ctrl+N", "new session"), ("Ctrl+S", "switch session")),
        (("Ctrl+T", "cycle theme"), ("Ctrl+B", "toggle sidebar")),
        (("Esc", "cancel / close"), ("Ctrl+C", "cancel running turn")),
        (("Ctrl+D", "quit"), ("?", "show this help")),
    ] {
        hotkey_rows.push(Line::from(vec![
            Span::styled(padded(left_key, key_width), heading),
            Span::styled(padded(left_action, action_width), secondary),
            Span::raw("  "),
            Span::styled(padded(right_key, key_width), heading),
            Span::styled(truncate_chars(right_action, action_width), secondary),
        ]));
    }

    let mut command_rows = vec![Line::styled(truncate_chars(commands, bounded), heading)];
    for pair in SLASH_COMMANDS.chunks(2) {
        let mut spans = Vec::with_capacity(5);
        for (column, command) in pair.iter().enumerate() {
            if column == 1 {
                spans.push(Span::raw("  "));
            }
            spans.push(Span::styled(padded(command.name, name_width), heading));
            spans.push(Span::styled(
                padded(command.description, description_width),
                secondary,
            ));
        }
        command_rows.push(Line::from(spans));
    }

    assemble_help_sections(hotkey_rows, command_rows, hint, footer, height)
}

/// Compact the help sections into `height` rows with the footer pinned.
///
/// Section budget ladder: full layout, compact layout (no blank line),
/// commands with a hint (hotkeys dropped first), then the truncated command
/// prefix.  The hint and footer are always the last two rows, so the elision
/// is explained and the version stays visible whenever any content fits.
fn assemble_help_sections(
    hotkey_rows: Vec<Line<'static>>,
    command_rows: Vec<Line<'static>>,
    hint: Line<'static>,
    footer: Line<'static>,
    height: usize,
) -> Vec<Line<'static>> {
    let full = hotkey_rows.len() + 1 + command_rows.len() + 1;
    let compact = hotkey_rows.len() + command_rows.len() + 1;
    let commands_only = command_rows.len() + 2;

    if height >= full {
        let mut lines = hotkey_rows;
        lines.push(Line::from(""));
        lines.extend(command_rows);
        lines.push(footer);
        lines
    } else if height >= compact {
        let mut lines = hotkey_rows;
        lines.extend(command_rows);
        lines.push(footer);
        lines
    } else if height >= commands_only {
        let mut lines = command_rows;
        lines.push(hint);
        lines.push(footer);
        lines
    } else {
        let budget = height.saturating_sub(2);
        let mut lines: Vec<Line<'static>> = command_rows.into_iter().take(budget).collect();
        lines.push(hint);
        lines.push(footer);
        lines
    }
}

/// All slash commands for the command palette.
pub(crate) fn command_catalog() -> Vec<SlashSuggestion> {
    let mut catalog: Vec<SlashSuggestion> = SLASH_COMMANDS
        .iter()
        .map(|command| SlashSuggestion {
            name: command.name.to_owned(),
            description: command.description.to_owned(),
        })
        .collect();
    if catalog.is_empty() {
        catalog = default_commands();
    }
    catalog
}

/// Move a selection by one row, wrapping at both ends.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn navigation_target(current: usize, len: usize, forward: bool) -> usize {
    if len == 0 {
        0
    } else if forward {
        current.saturating_add(1) % len
    } else {
        (current % len + len - 1) % len
    }
}

#[cfg(test)]
fn parse_debug_risk(raw: &str) -> RiskLevel {
    match normalize(raw).as_str() {
        "low" => RiskLevel::Low,
        "high" => RiskLevel::High,
        "critical" => RiskLevel::Critical,
        _ => RiskLevel::Medium,
    }
}

#[cfg(test)]
fn project_entry(entry: &debug::DebugValue) -> Vec<TranscriptView> {
    let tag = debug::variant(entry);
    let normalized_tag = normalize(&tag);
    let role = field_string(entry, &["role", "kind", "entry_type"])
        .map(|value| normalize(&value))
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| normalized_tag.clone());

    if normalized_tag.contains("tool")
        || role.contains("tool")
        || field(entry, &["call_id", "tool_name", "tool"]).is_some()
    {
        return project_tool(entry)
            .into_iter()
            .map(TranscriptView::Tool)
            .collect();
    }

    if normalized_tag.contains("reason") || role.contains("reason") || role.contains("thinking") {
        let text = content_text(entry);
        if text.trim().is_empty() {
            return Vec::new();
        }
        let collapsed = field_bool(entry, &["collapsed", "is_collapsed"])
            .or_else(|| field_bool(entry, &["expanded"]).map(|expanded| !expanded))
            .unwrap_or(false);
        return vec![TranscriptView::Reasoning {
            text,
            collapsed,
            streaming: false,
        }];
    }

    if normalized_tag.contains("error") || role.contains("error") || role.contains("fail") {
        let text = content_text(entry);
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptView::Error(text)]
        };
    }

    if normalized_tag.contains("system")
        || normalized_tag.contains("status")
        || normalized_tag.contains("info")
        || role.contains("system")
    {
        let text = content_text(entry);
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptView::System(text)]
        };
    }

    if normalized_tag.contains("user")
        || normalized_tag.contains("human")
        || role.contains("user")
        || role.contains("human")
    {
        let text = content_text(entry);
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![TranscriptView::User(text)]
        };
    }

    if normalized_tag.contains("assistant")
        || normalized_tag.contains("model")
        || role.contains("assistant")
        || role.contains("model")
    {
        let mut views = Vec::new();
        let text = content_text(entry);
        if !text.trim().is_empty() {
            views.push(TranscriptView::Assistant {
                text,
                streaming: false,
            });
        }
        if let Some(reasoning) = field_string(
            entry,
            &["reasoning", "reasoning_text", "thinking", "thought"],
        ) && !reasoning.trim().is_empty()
        {
            let collapsed =
                field_bool(entry, &["reasoning_collapsed", "collapsed"]).unwrap_or(false);
            views.push(TranscriptView::Reasoning {
                text: reasoning,
                collapsed,
                streaming: false,
            });
        }
        if let Some(items) = field(entry, &["tool_calls", "tools", "calls"]).and_then(list_items) {
            for item in items {
                if let Some(tool) = project_tool(item) {
                    views.push(TranscriptView::Tool(tool));
                }
            }
        }
        return views;
    }

    let text = content_text(entry);
    if text.trim().is_empty() {
        Vec::new()
    } else {
        vec![TranscriptView::System(text)]
    }
}

#[cfg(test)]
fn project_tool(entry: &debug::DebugValue) -> Option<ToolView> {
    let card = tool_body(entry);
    let name = field_string(
        card,
        &["name", "tool_name", "tool", "title", "label", "command"],
    )
    .or_else(|| field_string(entry, &["name", "tool_name", "tool", "title"]))
    .unwrap_or_else(|| {
        let variant = debug::variant(entry);
        if normalize(&variant) == "tool" {
            "tool".to_owned()
        } else {
            variant
        }
    });
    if name.trim().is_empty() {
        return None;
    }
    let preview = field_string(
        card,
        &[
            "preview",
            "summary",
            "output",
            "result",
            "args",
            "arguments",
            "description",
        ],
    )
    .map_or_default(|value| truncate_chars(&value, 240));
    let duration_ms = field(card, &["duration_ms", "elapsed_ms", "duration", "elapsed"])
        .and_then(value_duration_ms);
    let state = project_tool_state(card);
    let collapsed = field_bool(card, &["collapsed", "is_collapsed"])
        .or_else(|| field_bool(card, &["expanded"]).map(|expanded| !expanded))
        .unwrap_or(false);

    Some(ToolView {
        name,
        state,
        duration_ms,
        preview,
        collapsed,
    })
}

#[cfg(test)]
fn project_tool_state(card: &debug::DebugValue) -> ToolState {
    if let Some(status) = field_string(card, &["status", "state", "phase", "outcome", "result"]) {
        let status = normalize(&status);
        if status.contains("run")
            || status.contains("start")
            || status.contains("pending")
            || status.contains("progress")
        {
            return ToolState::Running;
        }
        if status.contains("fail")
            || status.contains("error")
            || status.contains("deny")
            || status.contains("cancel")
        {
            return ToolState::Failed;
        }
        if status.contains("ok")
            || status.contains("success")
            || status.contains("complete")
            || status.contains("done")
            || status.contains("finish")
        {
            return ToolState::Ok;
        }
    }
    if field_bool(card, &["running", "in_progress", "pending"]).unwrap_or(false) {
        return ToolState::Running;
    }
    if field_bool(card, &["failed", "error"]).unwrap_or(false) {
        return ToolState::Failed;
    }
    if let Some(ok) = field_bool(card, &["ok", "success"]) {
        return if ok { ToolState::Ok } else { ToolState::Failed };
    }
    if field(card, &["error", "failure"]).is_some_and(option_present) {
        return ToolState::Failed;
    }
    if field(card, &["duration_ms", "duration", "elapsed_ms"]).is_some() {
        return ToolState::Ok;
    }
    ToolState::Unknown
}

#[cfg(test)]
fn project_slash(value: &debug::DebugValue) -> Option<SlashSuggestion> {
    if let Some(index) = debug::as_u64(value) {
        let command = SLASH_COMMANDS.get(usize::try_from(index).ok()?)?;
        return project_slash(&DebugParser::new(&format!("{command:?}")).parse());
    }
    let raw_name = field_string(
        value,
        &["name", "command", "slash", "invocation", "trigger"],
    )
    .or_else(|| debug::as_text(value))?;
    let name = if raw_name.starts_with('/') {
        raw_name
    } else {
        format!("/{raw_name}")
    };
    let description =
        field_string(value, &["description", "help", "summary", "doc"]).unwrap_or_default();
    Some(SlashSuggestion { name, description })
}

#[cfg(test)]
fn project_session(value: &debug::DebugValue) -> SessionView {
    let title = field_string(value, &["title", "name", "summary", "label"])
        .or_else(|| debug::as_text(value))
        .unwrap_or_else(|| "Untitled session".to_owned());
    let id = field_string(value, &["id", "session_id", "uuid"]).unwrap_or_default();
    let detail = field_string(value, &["detail", "subtitle", "description"])
        .or_else(|| {
            let provider = field_string(value, &["provider", "provider_name"]);
            let model = field_string(value, &["model", "model_name"]);
            match (provider, model) {
                (Some(provider), Some(model)) => Some(format!("{provider} / {model}")),
                (Some(provider), None) => Some(provider),
                (None, Some(model)) => Some(model),
                (None, None) => None,
            }
        })
        .unwrap_or_default();
    SessionView { id, title, detail }
}

#[cfg(test)]
fn project_subagent(value: &debug::DebugValue) -> SubagentView {
    let label = field_string(value, &["label", "name", "title", "task", "role"])
        .or_else(|| debug::as_text(value))
        .unwrap_or_else(|| "subagent".to_owned());
    let status = field_string(value, &["status", "state", "phase"]).unwrap_or_else(|| {
        if field_bool(value, &["running", "active"]).unwrap_or(false) {
            "running".to_owned()
        } else {
            "done".to_owned()
        }
    });
    let normalized = normalize(&status);
    let running = normalized.contains("run")
        || normalized.contains("active")
        || normalized.contains("pending")
        || normalized.contains("working");
    SubagentView {
        label,
        status,
        running,
    }
}

#[cfg(test)]
fn project_modal(root: &debug::DebugValue) -> Option<ModalView> {
    let mut raw =
        field(root, &["modal", "active_modal", "modal_kind"]).map_or_default(debug::variant);
    if raw.is_empty() || normalize(&raw) == "none" {
        if field_bool(root, &["show_help", "help_open", "help_visible"]).unwrap_or(false) {
            raw.clear();
            raw.push_str("Help");
        } else if field_bool(
            root,
            &[
                "show_command_palette",
                "palette_open",
                "command_palette_open",
            ],
        )
        .unwrap_or(false)
        {
            raw.clear();
            raw.push_str("CommandPalette");
        } else if field_bool(
            root,
            &[
                "show_session_picker",
                "session_picker_open",
                "sessions_open",
            ],
        )
        .unwrap_or(false)
        {
            raw.clear();
            raw.push_str("SessionPicker");
        } else if field(root, &["approval", "pending_approval", "approval_request"])
            .is_some_and(option_present)
        {
            raw.clear();
            raw.push_str("Approval");
        }
    }
    let normalized = normalize(&raw);
    if normalized.contains("approval") {
        Some(ModalView::Approval)
    } else if normalized.contains("commandpalette")
        || normalized.contains("command")
        || normalized.contains("palette")
    {
        Some(ModalView::CommandPalette)
    } else if normalized.contains("session") {
        Some(ModalView::SessionPicker)
    } else if normalized.contains("help") {
        Some(ModalView::Help)
    } else {
        None
    }
}

#[cfg(test)]
fn content_text(entry: &debug::DebugValue) -> String {
    if let Some(text) = field_string(
        entry,
        &["text", "content", "markdown", "message", "body", "delta"],
    ) {
        return text;
    }
    if let Some(text) = debug::first_text(entry) {
        return text;
    }
    String::new()
}

#[cfg(test)]
fn tool_body(entry: &debug::DebugValue) -> &debug::DebugValue {
    if let Some(card) = field(entry, &["card", "tool"]) {
        return debug::unwrap_some(card);
    }
    let unwrapped = debug::unwrap_some(entry);
    if let debug::DebugValue::Tuple { items, .. } = unwrapped
        && items.len() == 1
    {
        return &items[0];
    }
    unwrapped
}

#[cfg(test)]
fn parse_theme(raw: &str) -> ThemeName {
    match normalize(raw).as_str() {
        "light" => ThemeName::Light,
        "highcontrastdark" | "hcdark" | "contrastdark" => ThemeName::HighContrastDark,
        "highcontrastlight" | "hclight" | "contrastlight" => ThemeName::HighContrastLight,
        _ => ThemeName::Dark,
    }
}

#[cfg(test)]
fn field<'a>(value: &'a debug::DebugValue, names: &[&str]) -> Option<&'a debug::DebugValue> {
    let value = debug::unwrap_some(value);
    let debug::DebugValue::Struct { fields, .. } = value else {
        return None;
    };
    fields
        .iter()
        .rev()
        .find(|(key, _)| names.iter().any(|name| same_name(key, name)))
        .map(|(_, value)| value)
}

#[cfg(test)]
fn field_string(value: &debug::DebugValue, names: &[&str]) -> Option<String> {
    field(value, names).and_then(debug::as_text)
}

#[cfg(test)]
fn field_bool(value: &debug::DebugValue, names: &[&str]) -> Option<bool> {
    field(value, names).and_then(debug::as_bool)
}

#[cfg(test)]
fn field_number(value: &debug::DebugValue, names: &[&str]) -> Option<u64> {
    field(value, names).and_then(debug::as_u64)
}

#[cfg(test)]
fn number_field(value: &debug::DebugValue, names: &[&str]) -> Option<u64> {
    field_number(value, names)
}

#[cfg(test)]
fn list_items(value: &debug::DebugValue) -> Option<&[debug::DebugValue]> {
    match value {
        debug::DebugValue::List(items) => Some(items),
        _ => None,
    }
}

#[cfg(test)]
fn option_present(value: &debug::DebugValue) -> bool {
    let value = debug::unwrap_some(value);
    match value {
        debug::DebugValue::Atom(atom) => {
            let normalized = normalize(atom);
            normalized != "none" && normalized != "false" && normalized != "null"
        }
        debug::DebugValue::Text(text) => !text.is_empty(),
        debug::DebugValue::List(items) | debug::DebugValue::Tuple { items, .. } => {
            !items.is_empty()
        }
        debug::DebugValue::Map(items) => !items.is_empty(),
        debug::DebugValue::Struct { .. } => true,
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn value_duration_ms(value: &debug::DebugValue) -> Option<u64> {
    let value = debug::unwrap_some(value);
    if let debug::DebugValue::Text(text) | debug::DebugValue::Atom(text) = value {
        let trimmed = text.trim();
        if trimmed.ends_with("ms") || trimmed.ends_with('s') || trimmed.contains('.') {
            let number = trimmed
                .chars()
                .take_while(|character| character.is_ascii_digit() || *character == '.')
                .collect::<String>();
            let parsed = number.parse::<f64>().ok()?;
            if !parsed.is_finite() || parsed < 0.0 {
                return None;
            }
            if trimmed.ends_with("ms") {
                return Some(parsed as u64);
            }
            if trimmed.ends_with('s') {
                return Some((parsed * 1000.0) as u64);
            }
            return Some(parsed as u64);
        }
    }
    if let Some(number) = debug::as_u64(value) {
        return Some(number);
    }
    if let debug::DebugValue::Struct { fields, .. } = value {
        let seconds = fields
            .iter()
            .find(|(key, _)| same_name(key, "secs") || same_name(key, "seconds"))
            .and_then(|(_, value)| debug::as_u64(value))
            .unwrap_or(0);
        let millis = fields
            .iter()
            .find(|(key, _)| same_name(key, "millis") || same_name(key, "milliseconds"))
            .and_then(|(_, value)| debug::as_u64(value))
            .unwrap_or(0);
        let nanos = fields
            .iter()
            .find(|(key, _)| same_name(key, "nanos") || same_name(key, "nanoseconds"))
            .and_then(|(_, value)| debug::as_u64(value))
            .unwrap_or(0);
        if seconds > 0 || millis > 0 || nanos > 0 {
            return Some(
                seconds
                    .saturating_mul(1000)
                    .saturating_add(millis)
                    .saturating_add(nanos / 1_000_000),
            );
        }
    }
    None
}

fn push_text_lines(
    lines: &mut Vec<Line<'static>>,
    text: &str,
    first_prefix: &str,
    prefix_style: Style,
    body_style: Style,
) {
    let mut parts = text.lines();
    let first = parts.next().unwrap_or("");
    lines.push(Line::from(vec![
        Span::styled(first_prefix.to_owned(), prefix_style),
        Span::styled(first.to_owned(), body_style),
    ]));
    for part in parts {
        lines.push(Line::from(vec![
            Span::styled("  ".to_owned(), prefix_style),
            Span::styled(part.to_owned(), body_style),
        ]));
    }
}

fn push_reasoning_lines(lines: &mut Vec<Line<'static>>, text: &str, palette: &Palette) {
    for part in text.lines().take(MAX_REASONING_LINES) {
        lines.push(Line::from(vec![
            Span::styled("│ ", Style::default().fg(palette.border_subtle)),
            Span::styled(
                part.to_owned(),
                Style::default()
                    .fg(palette.text_muted)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
    }
    if text.lines().count() > MAX_REASONING_LINES {
        lines.push(Line::styled(
            "│ … reasoning truncated",
            Style::default().fg(palette.text_muted),
        ));
    }
}

fn push_preview_lines(lines: &mut Vec<Line<'static>>, preview: &str, palette: &Palette) {
    for part in preview.lines().take(4) {
        lines.push(Line::from(vec![
            Span::styled("  │ ", Style::default().fg(palette.border_subtle)),
            Span::styled(
                truncate_chars(part, 180),
                Style::default().fg(palette.text_secondary),
            ),
        ]));
    }
}

fn push_blank(lines: &mut Vec<Line<'static>>) {
    if lines
        .last()
        .is_some_and(|line| line.spans.iter().any(|span| !span.content.is_empty()))
    {
        lines.push(Line::from(""));
    }
}

fn append_cursor(lines: &mut Vec<Line<'static>>, palette: &Palette) {
    let cursor = Span::styled(
        "▍",
        Style::default()
            .fg(palette.accent_primary)
            .add_modifier(Modifier::BOLD),
    );
    if let Some(last) = lines.last_mut() {
        last.push_span(cursor);
    } else {
        lines.push(Line::from(cursor));
    }
}

fn section_line(title: &str, palette: &Palette) -> Line<'static> {
    Line::styled(
        format!(" {title}"),
        Style::default()
            .fg(palette.text_muted)
            .add_modifier(Modifier::BOLD),
    )
}

#[allow(clippy::cast_precision_loss)]
fn compact_count(value: u64) -> String {
    if value >= 1_000_000_000 {
        format!("{:.1}B", value as f64 / 1_000_000_000.0)
    } else if value >= 1_000_000 {
        format!("{:.1}M", value as f64 / 1_000_000.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

#[allow(clippy::cast_precision_loss)]
fn format_duration(milliseconds: u64) -> String {
    if milliseconds >= 1000 {
        format!("{:.1}s", milliseconds as f64 / 1000.0)
    } else {
        format!("{milliseconds}ms")
    }
}

fn truncate_chars(value: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    let mut output = String::new();
    for (index, character) in value.chars().enumerate() {
        if index >= max {
            output.push('…');
            break;
        }
        output.push(character);
    }
    output
}

fn padded(value: &str, width: usize) -> String {
    let truncated = truncate_chars(value, width);
    let visible = truncated.chars().count();
    if visible >= width {
        truncated
    } else {
        format!("{truncated}{}", " ".repeat(width - visible))
    }
}

fn clamp_selection(selected: usize, len: usize) -> usize {
    if len == 0 { 0 } else { selected.min(len - 1) }
}

fn is_bidi_override(ch: char) -> bool {
    is_bidi_char(ch)
}

fn strip_bidi(value: &str) -> String {
    if !value.chars().any(is_bidi_override) {
        return value.to_owned();
    }
    value.chars().filter(|ch| !is_bidi_override(*ch)).collect()
}

#[cfg(test)]
fn strip_bidi_in_place(value: &mut String) {
    if value.chars().any(is_bidi_override) {
        value.retain(|ch| !is_bidi_override(ch));
    }
}

fn truncate_display_width(value: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    let mut output = String::new();
    let mut used: usize = 0;
    for ch in value.chars() {
        let width = UnicodeWidthChar::width(ch).unwrap_or(0);
        if used.saturating_add(width) > max_width {
            while used.saturating_add(1) > max_width {
                let Some(popped) = output.pop() else {
                    break;
                };
                used = used.saturating_sub(UnicodeWidthChar::width(popped).unwrap_or(0));
            }
            if used.saturating_add(1) <= max_width {
                output.push('…');
            }
            break;
        }
        output.push(ch);
        used = used.saturating_add(width);
    }
    output
}

fn single_line(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            output.push(' ');
        } else if !ch.is_control() {
            output.push(ch);
        }
    }
    output
}

fn subagent_is_running(status: &str) -> bool {
    let normalized = status.to_ascii_lowercase();
    normalized.contains("run")
        || normalized.contains("active")
        || normalized.contains("pending")
        || normalized.contains("working")
}

#[cfg(test)]
fn same_name(left: &str, right: &str) -> bool {
    normalize(left) == normalize(right)
}

#[cfg(test)]
fn normalize(value: &str) -> String {
    value
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

fn default_commands() -> Vec<SlashSuggestion> {
    [
        ("/help", "Show keyboard shortcuts and help"),
        ("/clear", "Clear the current transcript"),
        ("/new", "Start a new session"),
        ("/sessions", "Browse and switch saved sessions"),
        ("/model", "Choose the active provider and model"),
        ("/theme", "Cycle the colour theme"),
        ("/sidebar", "Toggle the context sidebar"),
        ("/quit", "Exit Hermes"),
    ]
    .into_iter()
    .map(|(name, description)| SlashSuggestion {
        name: name.to_owned(),
        description: description.to_owned(),
    })
    .collect()
}

/// Small, dependency-free parser for Rust's pretty `Debug` representation.
#[cfg(test)]
mod debug {
    /// Structural value produced by the debug parser.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) enum DebugValue {
        /// Bare identifier, number, bool, or path.
        Atom(String),
        /// Quoted scalar.
        Text(String),
        /// Sequence (`[a, b]`).
        List(Vec<DebugValue>),
        /// Map (`{key: value}`).
        Map(Vec<(DebugValue, DebugValue)>),
        /// Tuple or tuple-struct (`Some(value)`).
        Tuple {
            /// Nominal tuple name, empty for anonymous tuples.
            name: String,
            /// Tuple members.
            items: Vec<DebugValue>,
        },
        /// Structure or struct-like enum variant.
        Struct {
            /// Nominal type or variant name.
            name: String,
            /// Named fields in declaration order.
            fields: Vec<(String, DebugValue)>,
        },
    }

    /// Recursive-descent parser for pretty or compact `Debug` output.
    pub(super) struct DebugParser<'a> {
        input: &'a str,
        position: usize,
    }

    impl<'a> DebugParser<'a> {
        /// Create a parser over a debug representation.
        pub(super) fn new(input: &'a str) -> Self {
            Self { input, position: 0 }
        }

        /// Parse the whole input, tolerating trailing whitespace.
        pub(super) fn parse(mut self) -> DebugValue {
            self.skip_whitespace();
            let value = self.value();
            self.skip_whitespace();
            value
        }

        fn value(&mut self) -> DebugValue {
            self.skip_whitespace();
            match self.peek() {
                Some('"') => self.string(),
                Some('[') => self.sequence(),
                Some('{') => self.braces(),
                Some('(') => self.anonymous_tuple(),
                Some('\'') => self.character(),
                Some(_) => self.named(),
                None => DebugValue::Atom(String::new()),
            }
        }

        fn named(&mut self) -> DebugValue {
            let name = self.atom();
            self.skip_whitespace();
            match self.peek() {
                Some('{') => DebugValue::Struct {
                    name,
                    fields: self.fields(),
                },
                Some('(') => DebugValue::Tuple {
                    name,
                    items: self.paren_items(),
                },
                _ => DebugValue::Atom(name),
            }
        }

        fn fields(&mut self) -> Vec<(String, DebugValue)> {
            let mut fields = Vec::new();
            self.expect('{');
            loop {
                self.skip_whitespace();
                if self.consume('}') || self.peek().is_none() {
                    break;
                }
                let key = self.identifier();
                self.skip_whitespace();
                self.expect(':');
                self.skip_whitespace();
                let value = self.value();
                if !key.is_empty() {
                    fields.push((key, value));
                }
                self.skip_whitespace();
                self.consume(',');
            }
            fields
        }

        fn sequence(&mut self) -> DebugValue {
            let mut items = Vec::new();
            self.expect('[');
            loop {
                self.skip_whitespace();
                if self.consume(']') || self.peek().is_none() {
                    break;
                }
                items.push(self.value());
                self.skip_whitespace();
                self.consume(',');
            }
            DebugValue::List(items)
        }

        fn braces(&mut self) -> DebugValue {
            self.expect('{');
            self.skip_whitespace();
            if self.consume('}') {
                return DebugValue::Map(Vec::new());
            }
            let first = self.value();
            self.skip_whitespace();
            if self.consume(':') {
                let value = self.value();
                let mut entries = vec![(first, value)];
                loop {
                    self.skip_whitespace();
                    if self.consume('}') || self.peek().is_none() {
                        break;
                    }
                    let key = self.value();
                    self.skip_whitespace();
                    self.expect(':');
                    self.skip_whitespace();
                    let value = self.value();
                    entries.push((key, value));
                    self.skip_whitespace();
                    self.consume(',');
                }
                DebugValue::Map(entries)
            } else {
                let mut items = vec![first];
                loop {
                    self.skip_whitespace();
                    if self.consume('}') || self.peek().is_none() {
                        break;
                    }
                    items.push(self.value());
                    self.skip_whitespace();
                    self.consume(',');
                }
                DebugValue::List(items)
            }
        }

        fn anonymous_tuple(&mut self) -> DebugValue {
            DebugValue::Tuple {
                name: String::new(),
                items: self.paren_items(),
            }
        }

        fn paren_items(&mut self) -> Vec<DebugValue> {
            let mut items = Vec::new();
            self.expect('(');
            loop {
                self.skip_whitespace();
                if self.consume(')') || self.peek().is_none() {
                    break;
                }
                items.push(self.value());
                self.skip_whitespace();
                self.consume(',');
            }
            items
        }

        fn string(&mut self) -> DebugValue {
            self.expect('"');
            let mut output = String::new();
            while let Some(character) = self.bump() {
                match character {
                    '"' => break,
                    '\\' => {
                        if let Some(escaped) = self.bump() {
                            match escaped {
                                'n' => output.push('\n'),
                                'r' => output.push('\r'),
                                't' => output.push('\t'),
                                '\\' => output.push('\\'),
                                '"' => output.push('"'),
                                '\'' => output.push('\''),
                                '0' => output.push('\0'),
                                'x' => output.push(self.hex_escape()),
                                'u' => output.push(self.unicode_escape()),
                                '\n' => {}
                                other => output.push(other),
                            }
                        }
                    }
                    other => output.push(other),
                }
            }
            DebugValue::Text(output)
        }

        fn character(&mut self) -> DebugValue {
            self.expect('\'');
            let mut output = String::new();
            while let Some(character) = self.bump() {
                match character {
                    '\'' => break,
                    '\\' => {
                        if let Some(escaped) = self.bump() {
                            match escaped {
                                'n' => output.push('\n'),
                                'r' => output.push('\r'),
                                't' => output.push('\t'),
                                '\\' => output.push('\\'),
                                '\'' => output.push('\''),
                                'u' => output.push(self.unicode_escape()),
                                other => output.push(other),
                            }
                        }
                    }
                    other => output.push(other),
                }
            }
            DebugValue::Text(output)
        }

        fn hex_escape(&mut self) -> char {
            let mut value = 0_u32;
            for _ in 0..2 {
                let Some(character) = self.bump() else {
                    return '\u{FFFD}';
                };
                let Some(digit) = character.to_digit(16) else {
                    return '\u{FFFD}';
                };
                value = value * 16 + digit;
            }
            char::from_u32(value).unwrap_or('\u{FFFD}')
        }

        fn unicode_escape(&mut self) -> char {
            if !self.consume('{') {
                return '\u{FFFD}';
            }
            let mut value = 0_u32;
            while let Some(character) = self.bump() {
                if character == '}' {
                    break;
                }
                let Some(digit) = character.to_digit(16) else {
                    continue;
                };
                value = value.saturating_mul(16).saturating_add(digit);
            }
            char::from_u32(value).unwrap_or('\u{FFFD}')
        }

        fn atom(&mut self) -> String {
            self.skip_whitespace();
            let start = self.position;
            while let Some(character) = self.peek() {
                if character.is_whitespace()
                    || matches!(character, '{' | '}' | '(' | ')' | '[' | ']' | ',')
                {
                    break;
                }
                self.bump();
            }
            self.input[start..self.position].trim().to_owned()
        }

        fn identifier(&mut self) -> String {
            self.skip_whitespace();
            let start = self.position;
            while let Some(character) = self.peek() {
                if character.is_ascii_alphanumeric() || character == '_' {
                    self.bump();
                } else {
                    break;
                }
            }
            self.input[start..self.position].to_owned()
        }

        fn skip_whitespace(&mut self) {
            while self.peek().is_some_and(char::is_whitespace) {
                self.bump();
            }
        }

        fn expect(&mut self, expected: char) -> bool {
            self.skip_whitespace();
            if self.peek() == Some(expected) {
                self.bump();
                true
            } else {
                false
            }
        }

        fn consume(&mut self, expected: char) -> bool {
            if self.peek() == Some(expected) {
                self.bump();
                true
            } else {
                false
            }
        }

        fn peek(&self) -> Option<char> {
            self.input[self.position..].chars().next()
        }

        fn bump(&mut self) -> Option<char> {
            let character = self.peek()?;
            self.position += character.len_utf8();
            Some(character)
        }
    }

    /// Remove `Some(...)` wrappers from an optional value.
    pub(super) fn unwrap_some(value: &DebugValue) -> &DebugValue {
        let mut current = value;
        while let DebugValue::Tuple { name, items } = current {
            if name.rsplit("::").next() == Some("Some") && items.len() == 1 {
                current = &items[0];
            } else {
                break;
            }
        }
        current
    }

    /// Extract the last path segment of a nominal value.
    pub(super) fn variant(value: &DebugValue) -> String {
        match unwrap_some(value) {
            DebugValue::Atom(atom) | DebugValue::Text(atom) => {
                atom.rsplit("::").next().unwrap_or(atom).to_owned()
            }
            DebugValue::Tuple { name, .. } | DebugValue::Struct { name, .. } => {
                name.rsplit("::").next().unwrap_or(name).to_owned()
            }
            DebugValue::List(_) | DebugValue::Map(_) => String::new(),
        }
    }

    /// Extract a scalar string, unwrapping common newtypes.
    pub(super) fn as_text(value: &DebugValue) -> Option<String> {
        match unwrap_some(value) {
            DebugValue::Text(text) => (!text.is_empty()).then(|| text.clone()),
            DebugValue::Atom(text) => (!text.is_empty() && text != "None").then(|| text.clone()),
            DebugValue::Tuple { items, .. } if items.len() == 1 => as_text(&items[0]),
            _ => None,
        }
    }

    /// Extract an unsigned integer.
    pub(super) fn as_u64(value: &DebugValue) -> Option<u64> {
        match unwrap_some(value) {
            DebugValue::Atom(atom) => atom
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse::<u64>()
                .ok(),
            DebugValue::Text(text) => text.parse::<u64>().ok(),
            DebugValue::Tuple { items, .. } if items.len() == 1 => as_u64(&items[0]),
            _ => None,
        }
    }

    /// Extract a boolean, including common numeric truthiness.
    pub(super) fn as_bool(value: &DebugValue) -> Option<bool> {
        match unwrap_some(value) {
            DebugValue::Atom(atom) => match atom.as_str() {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            },
            DebugValue::Tuple { items, .. } if items.len() == 1 => as_bool(&items[0]),
            DebugValue::List(items) => Some(!items.is_empty()),
            _ => None,
        }
    }

    /// Find the first textual value inside a compound debug value.
    pub(super) fn first_text(value: &DebugValue) -> Option<String> {
        match unwrap_some(value) {
            DebugValue::Text(text) => Some(text.clone()),
            DebugValue::Tuple { items, .. } | DebugValue::List(items) => {
                items.iter().find_map(first_text)
            }
            DebugValue::Struct { fields, .. } => fields
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "id" | "call_id" | "tool_call_id"))
                .find_map(|(_, value)| first_text(value)),
            DebugValue::Map(entries) => entries.iter().find_map(|(_, value)| first_text(value)),
            DebugValue::Atom(_) => None,
        }
    }
}
