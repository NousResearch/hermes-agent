//! `hermes-tui`: the `mad-core-ux` terminal interface for Hermes Agent.
//!
//! The crate is intentionally split into a theme layer, a Markdown renderer, a
//! testable application-state model, pure widget builders, a frame compositor,
//! and a transport-agnostic terminal runner.  The runner depends only on
//! [`TuiDriver`], never on concrete agent internals.

#![forbid(unsafe_code)]

pub mod markdown;
pub mod render;
pub mod runner;
pub mod state;
pub mod theme;
pub mod widgets;

pub use markdown::*;
pub use render::*;
pub use runner::*;
pub use state::*;
pub use theme::*;
pub use widgets::*;

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use hermes_core::{AgentEvent, SessionId, ThemeName, TokenUsage};
    use hermes_security::RiskLevel;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use ratatui::style::Color;

    use crate::state::{AppState, ModalKind, TranscriptEntry, UiAction};
    use crate::widgets::{ModalView, UiView, navigation_target};

    fn app_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "gpt-4o",
            ThemeName::Dark,
            false,
            SessionId("session-1".to_owned()),
        )
    }

    fn view_raw(theme: &str, trailing_fields: &str) -> UiView {
        let raw = format!(
            r#"AppState {{
                theme: {theme},
                profile: "dev",
                provider: "openai",
                model: "gpt-5",
                usage: TokenUsage {{
                    input_tokens: 1200,
                    output_tokens: 340,
                    cache_read_tokens: 800,
                    cache_write_tokens: 0,
                    reasoning_tokens: 12,
                }},
                transcript: [],
                input: "",
                cursor: 0,
                show_sidebar: false,
                slash_suggestions: [],
                modal: None{trailing_fields}
            }}"#
        );
        UiView::from_debug(&raw)
    }

    fn draw_buffer(view: &UiView, width: u16, height: u16) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|frame| crate::render::render_view(frame, view))
            .unwrap();
        terminal.backend().buffer().clone()
    }

    fn snapshot(view: &UiView, width: u16, height: u16) -> String {
        let buffer = draw_buffer(view, width, height);
        let mut output = String::new();
        for y in 0..height {
            for x in 0..width {
                output.push_str(
                    buffer
                        .cell((x, y))
                        .map_or(" ", ratatui::buffer::Cell::symbol),
                );
            }
            output.push('\n');
        }
        output
    }

    fn assert_contains(view: &UiView, width: u16, height: u16, needle: &str) {
        let rendered = snapshot(view, width, height);
        assert!(
            rendered.contains(needle),
            "expected {needle:?} in {width}x{height} frame:\n{rendered}"
        );
    }

    #[test]
    fn crate_version_is_non_empty() {
        assert!(!crate::CRATE_VERSION.is_empty());
    }

    #[test]
    fn render_public_signature_is_stable() {
        let _: for<'frame, 'state> fn(&mut ratatui::Frame<'frame>, &'state AppState) =
            crate::render;
    }

    #[test]
    fn dark_theme_snapshot_has_header_and_welcome_card() {
        let view = view_raw("Dark", "");
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("◆ HERMES"));
        assert!(rendered.contains("Welcome to Hermes"));
        assert!(rendered.contains("Ctrl+K"));
    }

    #[test]
    fn light_theme_is_projected_and_rendered() {
        let view = view_raw("Light", "");
        assert_eq!(view.theme, ThemeName::Light);
        assert_contains(&view, 100, 30, "light");
    }

    #[test]
    fn high_contrast_dark_theme_is_projected_and_rendered() {
        let view = view_raw("HighContrastDark", "");
        assert_eq!(view.theme, ThemeName::HighContrastDark);
        assert_contains(&view, 100, 30, "high-contrast-dark");
    }

    #[test]
    fn high_contrast_light_theme_is_projected_and_rendered() {
        let view = view_raw("HighContrastLight", "");
        assert_eq!(view.theme, ThemeName::HighContrastLight);
        assert_contains(&view, 100, 30, "high-contrast-light");
    }

    #[test]
    fn no_color_neutralises_every_palette_role() {
        let view = view_raw("Dark", ", no_color: true");
        let buffer = draw_buffer(&view, 100, 30);
        assert!(view.no_color);
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset),
            "NO_COLOR frames must not emit chromatic cells"
        );
    }

    #[test]
    fn narrow_60x20_layout_stays_inside_bounds() {
        let view = view_raw("Dark", "");
        let rendered = snapshot(&view, 60, 20);
        assert_eq!(rendered.lines().count(), 20);
        assert!(rendered.contains("Transcript"));
        assert!(!rendered.contains("ACTIVE SUBAGENTS"));
    }

    #[test]
    fn wide_140x40_layout_has_room_for_context() {
        let view = view_raw("Dark", "");
        let rendered = snapshot(&view, 140, 40);
        assert_eq!(rendered.lines().count(), 40);
        assert!(rendered.contains("Compose"));
        assert!(rendered.contains("Ctrl+K"));
    }

    #[test]
    fn empty_state_renders_calm_welcome_card() {
        let view = view_raw("Dark", "");
        assert!(view.is_empty());
        assert_contains(&view, 90, 26, "Ask anything");
    }

    #[test]
    fn streaming_delta_renders_live_cursor() {
        let view = view_raw(
            "Dark",
            r#", is_streaming: true, streaming_text: "Hello from the stream""#,
        );
        assert_contains(&view, 100, 30, "Hello from the stream");
        assert_contains(&view, 100, 30, "▍");
    }

    #[test]
    fn streaming_reasoning_renders_live_reasoning_block() {
        let view = view_raw(
            "Dark",
            r#", is_streaming: true, reasoning_text: "checking the workspace""#,
        );
        assert_contains(&view, 100, 30, "Reasoning");
        assert_contains(&view, 100, 30, "checking the workspace");
    }

    #[test]
    fn collapsed_reasoning_hides_its_body() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Reasoning { text: "private chain", collapsed: true }]"#,
        );
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("▸ Reasoning"));
        assert!(!rendered.contains("private chain"));
    }

    #[test]
    fn expanded_reasoning_shows_its_body() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Reasoning { text: "visible chain", collapsed: false }]"#,
        );
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("▾ Reasoning"));
        assert!(rendered.contains("visible chain"));
    }

    #[test]
    fn running_tool_card_has_spinner_name_duration_and_preview() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Tool(ToolCard { name: "cargo check", status: Running, duration_ms: Some(42), preview: "compiling", collapsed: false })]"#,
        );
        let rendered = snapshot(&view, 110, 32);
        assert!(rendered.contains("⠋ cargo check"));
        assert!(rendered.contains("42ms"));
        assert!(rendered.contains("compiling"));
    }

    #[test]
    fn successful_tool_card_uses_check_mark() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Tool(ToolCard { name: "cargo test", status: Ok, duration_ms: Some(1500), preview: "all tests passed", collapsed: false })]"#,
        );
        assert_contains(&view, 110, 32, "✓ cargo test");
        assert_contains(&view, 110, 32, "1.5s");
    }

    #[test]
    fn failed_tool_card_uses_cross_mark() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Tool(ToolCard { name: "cargo clippy", status: Failed, duration_ms: Some(8), preview: "warning denied", collapsed: false })]"#,
        );
        assert_contains(&view, 110, 32, "✗ cargo clippy");
        assert_contains(&view, 110, 32, "failed");
    }

    #[test]
    fn collapsed_tool_card_hides_preview() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Tool(ToolCard { name: "rg TODO", status: Ok, duration_ms: Some(5), preview: "hidden preview text", collapsed: true })]"#,
        );
        let rendered = snapshot(&view, 110, 32);
        assert!(rendered.contains("rg TODO"));
        assert!(!rendered.contains("hidden preview text"));
        assert!(rendered.contains("▸"));
    }

    #[test]
    fn approval_modal_shows_all_three_choices() {
        let view = view_raw(
            "Dark",
            r#", modal: Some(ModalKind::Approval { action: "rm -rf target", reason: "destructive command" })"#,
        );
        let rendered = snapshot(&view, 90, 28);
        assert!(rendered.contains("Approval required"));
        assert!(rendered.contains("[1] Approve once"));
        assert!(rendered.contains("[2] Approve session"));
        assert!(rendered.contains("[3] Deny"));
    }

    #[test]
    fn command_palette_modal_renders_filter_and_footer() {
        let view = view_raw(
            "Dark",
            r#", modal: Some(CommandPalette), command_query: "" "#,
        );
        let rendered = snapshot(&view, 90, 30);
        assert!(rendered.contains("Command Palette"));
        assert!(rendered.contains("navigate"));
        assert!(rendered.contains('/'));
    }

    #[test]
    fn session_picker_modal_lists_saved_sessions() {
        let view = view_raw(
            "Dark",
            r#", sessions: [SessionMetadata { id: SessionId("abc123"), title: "Fix the TUI", provider: "openai", model: "gpt-5" }], session_selected: 0, modal: Some(SessionPicker)"#,
        );
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("Session Picker"));
        assert!(rendered.contains("Fix the TUI"));
        assert!(rendered.contains("abc123"));
    }

    #[test]
    fn empty_session_picker_explains_how_to_start() {
        let view = view_raw("Dark", ", modal: Some(SessionPicker)");
        let rendered = snapshot(&view, 90, 26);
        assert!(rendered.contains("No saved sessions yet"));
        assert!(rendered.contains("/new"));
    }

    #[test]
    fn help_modal_lists_keybindings() {
        let view = view_raw("Dark", ", modal: Some(Help)");
        let rendered = snapshot(&view, 90, 30);
        assert!(rendered.contains("Hermes keyboard shortcuts"));
        assert!(rendered.contains("Ctrl+K"));
        assert!(rendered.contains("command palette"));
        assert!(rendered.contains(crate::CRATE_VERSION));
    }

    #[test]
    fn slash_autocomplete_popover_lists_suggestions() {
        let view = view_raw(
            "Dark",
            r#", slash_suggestions: [SlashCommandSpec { name: "/help", description: "Show help" }, SlashCommandSpec { name: "/theme", description: "Cycle theme" }], slash_selected: 0, input: "/" "#,
        );
        let rendered = snapshot(&view, 90, 28);
        assert!(rendered.contains("Commands"));
        assert!(rendered.contains("/help"));
        assert!(rendered.contains("Show help"));
    }

    #[test]
    fn slash_autocomplete_selected_row_is_stable() {
        let view = view_raw(
            "Dark",
            r#", slash_suggestions: [SlashCommandSpec { name: "/help", description: "Show help" }, SlashCommandSpec { name: "/theme", description: "Cycle theme" }], slash_selected: 1, input: "/" "#,
        );
        let buffer = draw_buffer(&view, 90, 28);
        assert!(
            buffer
                .content
                .iter()
                .any(|cell| cell.bg != Color::Reset && cell.fg != Color::Reset)
        );
    }

    #[test]
    fn keyboard_navigation_wraps_in_both_directions() {
        assert_eq!(navigation_target(0, 3, true), 1);
        assert_eq!(navigation_target(2, 3, true), 0);
        assert_eq!(navigation_target(0, 3, false), 2);
        assert_eq!(navigation_target(0, 0, true), 0);
    }

    #[test]
    fn markdown_heading_is_rendered() {
        let view = view_raw(
            "Dark",
            r##", transcript: [Assistant { markdown: "# Release notes\n\nBody text" }]"##,
        );
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("Release notes"));
        assert!(rendered.contains("Body text"));
    }

    #[test]
    fn markdown_code_block_is_rendered() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Assistant { markdown: "Example:\n\n```rust\nfn main() {}\n```" }]"#,
        );
        let rendered = snapshot(&view, 100, 32);
        assert!(rendered.contains("Example"));
        assert!(rendered.contains("fn main"));
    }

    #[test]
    fn markdown_list_is_rendered() {
        let view = view_raw(
            "Dark",
            r#", transcript: [Assistant { markdown: "- first item\n- second item" }]"#,
        );
        let rendered = snapshot(&view, 100, 30);
        assert!(rendered.contains("first item"));
        assert!(rendered.contains("second item"));
    }

    #[test]
    fn sidebar_appears_on_wide_terminals_when_enabled() {
        let view = view_raw(
            "Dark",
            r#", show_sidebar: true, subagents: [SubagentItem { label: "researcher", status: "running" }]"#,
        );
        let rendered = snapshot(&view, 140, 40);
        assert!(rendered.contains("ACTIVE SUBAGENTS"));
        assert!(rendered.contains("researcher"));
        assert!(rendered.contains("QUICK KEYS"));
    }

    #[test]
    fn sidebar_is_suppressed_on_narrow_terminals() {
        let view = view_raw("Dark", ", show_sidebar: true");
        let rendered = snapshot(&view, 60, 20);
        assert!(!rendered.contains("ACTIVE SUBAGENTS"));
    }

    #[test]
    fn composer_displays_input_and_caret() {
        let view = view_raw("Dark", r#", input: "hello", cursor: 5"#);
        let rendered = snapshot(&view, 80, 24);
        assert!(rendered.contains("hello"));
        assert!(rendered.contains("▏"));
    }

    #[test]
    fn header_displays_token_and_cache_usage() {
        let view = view_raw("Dark", "");
        let rendered = snapshot(&view, 140, 40);
        assert!(rendered.contains("↑1.2k"));
        assert!(rendered.contains("↓340"));
        assert!(rendered.contains("cache 40%"));
    }

    #[test]
    fn debug_projection_unescapes_strings() {
        let view = view_raw("Dark", r#", input: "line\nquote \"x\"", cursor: 4"#);
        assert_eq!(view.input, "line\nquote \"x\"");
        assert_eq!(view.cursor, 4);
    }

    #[test]
    fn command_catalog_is_non_empty_and_slash_prefixed() {
        let catalog = crate::widgets::command_catalog();
        assert!(!catalog.is_empty());
        assert!(catalog.iter().all(|command| command.name.starts_with('/')));
    }

    #[test]
    fn status_banner_is_rendered_without_dominating_the_frame() {
        let view = view_raw("Dark", r#", status: "Reconnected""#);
        assert_contains(&view, 80, 24, "Reconnected");
    }

    #[test]
    fn transcript_user_and_assistant_turns_are_distinct() {
        let view = view_raw(
            "Dark",
            r#", transcript: [User { content: "explain this" }, Assistant { markdown: "Here is the answer" }]"#,
        );
        let rendered = snapshot(&view, 100, 32);
        assert!(rendered.contains("› explain this"));
        assert!(rendered.contains("◇ Hermes"));
        assert!(rendered.contains("Here is the answer"));
    }

    #[test]
    fn cache_percent_handles_zero_usage() {
        let view = view_raw(
            "Dark",
            ", usage: TokenUsage { input_tokens: 0, output_tokens: 0, cache_read_tokens: 0, cache_write_tokens: 0 }",
        );
        assert_eq!(view.cache_percent(), 0);
    }

    #[test]
    fn approval_requested_event_opens_and_renders_the_approval_modal() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-1".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf target".to_owned(),
            risk: "high".to_owned(),
            reason: "destructive command".to_owned(),
        });
        assert!(matches!(
            &state.modal,
            ModalKind::Approval {
                call_id,
                tool,
                command,
                risk,
                reason,
                selected,
            } if call_id == "call-1"
                && tool == "terminal"
                && command == "rm -rf target"
                && *risk == RiskLevel::High
                && reason == "destructive command"
                && *selected == 2
        ));
        let view = UiView::from_state(&state);
        assert!(matches!(view.modal, Some(ModalView::Approval)));
        assert_contains(&view, 90, 28, "Approval required");
        assert_contains(&view, 90, 28, "terminal");
        assert_contains(&view, 90, 28, "[HIGH]");
        assert_contains(&view, 90, 28, "rm -rf target");
        assert_contains(&view, 90, 28, "[1] Approve once");
        assert_contains(&view, 90, 28, "[2] Approve session");
        assert_contains(&view, 90, 28, "▸ [3] Deny");
    }

    #[test]
    fn approval_requested_event_parses_every_risk_tier() {
        let mut state = app_state();
        for (label, expected) in [
            ("low", RiskLevel::Low),
            ("medium", RiskLevel::Medium),
            ("high", RiskLevel::High),
            ("critical", RiskLevel::Critical),
            // Unknown tiers fail closed to the gated middle tier.
            ("unexpected", RiskLevel::Medium),
        ] {
            state.apply_agent_event(AgentEvent::ApprovalRequested {
                call_id: "call-1".to_owned(),
                tool: "terminal".to_owned(),
                command_preview: "echo hi".to_owned(),
                risk: label.to_owned(),
                reason: "gated".to_owned(),
            });
            assert_eq!(
                state.modal,
                ModalKind::Approval {
                    call_id: "call-1".to_owned(),
                    tool: "terminal".to_owned(),
                    command: "echo hi".to_owned(),
                    risk: expected,
                    reason: "gated".to_owned(),
                    selected: 2,
                },
                "risk label {label}"
            );
        }
    }

    #[test]
    fn session_switched_event_resets_state_and_applies_later_turn_events() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::TextDelta {
            delta: "stale stream".to_owned(),
        });
        state.apply_agent_event(AgentEvent::ReasoningDelta {
            delta: "stale reasoning".to_owned(),
        });
        state.transcript.push(TranscriptEntry::User {
            content: "old message".to_owned(),
            timestamp: time::OffsetDateTime::now_utc(),
        });
        state.is_busy = true;
        state.scroll_offset = 12;
        state.auto_follow = false;
        let next = SessionId("session-2".to_owned());

        state.apply_agent_event(AgentEvent::SessionSwitched {
            session_id: next.clone(),
            title: "Fresh session".to_owned(),
            usage: TokenUsage {
                input_tokens: 7,
                ..TokenUsage::default()
            },
        });

        assert_eq!(state.session_id, next);
        assert_eq!(state.session_title, "Fresh session");
        assert_eq!(state.usage.input_tokens, 7);
        assert!(!state.is_busy);
        assert!(state.transcript.is_empty());
        assert!(state.streaming_text.is_empty());
        assert!(state.streaming_reasoning.is_empty());
        assert_eq!(state.scroll_offset, 0);
        assert!(state.auto_follow);

        // Subsequent turn events for the new session apply instead of being
        // dropped as stale.
        state.apply_agent_event(AgentEvent::TurnCompleted {
            session_id: next,
            final_response: "applied".to_owned(),
            usage: TokenUsage::default(),
        });
        assert!(!state.is_busy);
        assert!(state.transcript.iter().any(|entry| matches!(
            entry,
            TranscriptEntry::Assistant { content, .. } if content == "applied"
        )));
    }

    #[test]
    fn turn_failed_event_clears_busy_and_shows_error_status() {
        let mut state = app_state();
        state.is_busy = true;
        state.apply_agent_event(AgentEvent::TextDelta {
            delta: "half a reply".to_owned(),
        });

        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: SessionId("session-1".to_owned()),
            error: "provider timeout".to_owned(),
        });

        assert!(!state.is_busy);
        assert!(state.streaming_text.is_empty());
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert!(message.contains("provider timeout"));
        assert!(state.transcript.iter().any(|entry| matches!(
            entry,
            TranscriptEntry::SystemNotice { level, message }
                if level == "error" && message.contains("provider timeout")
        )));

        // Failures for a different session never clear the local busy flag.
        state.is_busy = true;
        state.apply_agent_event(AgentEvent::TurnFailed {
            session_id: SessionId("elsewhere".to_owned()),
            error: "stale session failure".to_owned(),
        });
        assert!(state.is_busy);
    }

    #[test]
    fn ctrl_n_and_ctrl_s_map_to_new_session_and_session_picker() {
        let mut state = app_state();
        let action = state
            .handle_key(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL))
            .unwrap();
        assert_eq!(action, UiAction::NewSession);

        state.handle_key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL));
        assert!(matches!(
            state.modal,
            ModalKind::SessionPicker { ref query, selected } if query.is_empty() && selected == 0
        ));
    }

    #[test]
    fn slash_model_command_updates_state_and_returns_change_model_action() {
        let mut state = app_state();
        for ch in "/model gpt-4.1-mini".chars() {
            state.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        let action = state
            .handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE))
            .unwrap();
        assert_eq!(action, UiAction::ChangeModel("gpt-4.1-mini".to_owned()));
        assert_eq!(state.model, "gpt-4.1-mini");

        // The bare form only reports the active model and issues no action.
        for ch in "/model".chars() {
            state.handle_key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert_eq!(
            state.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            None
        );
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(level, _)| level.as_str()),
            Some("info")
        );
    }

    #[test]
    fn escape_in_approval_modal_denies_pending_prompt() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-esc".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf build".to_owned(),
            risk: "high".to_owned(),
            reason: "destructive".to_owned(),
        });
        assert!(matches!(state.modal, ModalKind::Approval { .. }));
        let action = state.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert_eq!(
            action,
            Some(UiAction::ApprovalDecision {
                call_id: "call-esc".to_owned(),
                choice: hermes_core::ApprovalChoice::Deny,
            })
        );
        assert_eq!(state.modal, ModalKind::None);
    }

    #[test]
    fn approval_modal_defaults_to_deny_and_enter_denies() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-crit".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf /".to_owned(),
            risk: "critical".to_owned(),
            reason: "destructive".to_owned(),
        });
        assert!(matches!(
            state.modal,
            ModalKind::Approval { selected: 2, .. }
        ));
        let action = state.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert_eq!(
            action,
            Some(UiAction::ApprovalDecision {
                call_id: "call-crit".to_owned(),
                choice: hermes_core::ApprovalChoice::Deny,
            })
        );
        assert_eq!(state.modal, ModalKind::None);
    }

    #[test]
    fn ctrl_k_and_f1_are_blocked_while_approval_modal_is_open() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-keep".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "chmod 777 /".to_owned(),
            risk: "high".to_owned(),
            reason: "unsafe".to_owned(),
        });
        let expected = state.modal.clone();
        assert_eq!(
            state.handle_key(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::CONTROL)),
            None
        );
        assert_eq!(state.modal, expected);
        assert_eq!(
            state.handle_key(KeyEvent::new(KeyCode::F(1), KeyModifiers::NONE)),
            None
        );
        assert_eq!(state.modal, expected);
    }

    #[test]
    fn approval_modal_renders_tool_risk_tiers_and_highlights_selected_option() {
        let mut state = app_state();
        for (raw_risk, badge) in [
            ("low", "[LOW]"),
            ("medium", "[MEDIUM]"),
            ("high", "[HIGH]"),
            ("critical", "[CRITICAL]"),
        ] {
            state.apply_agent_event(AgentEvent::ApprovalRequested {
                call_id: format!("call-{raw_risk}"),
                tool: "execute_code".to_owned(),
                command_preview: "python script.py".to_owned(),
                risk: raw_risk.to_owned(),
                reason: "review needed".to_owned(),
            });
            let view = UiView::from_state(&state);
            let rendered = snapshot(&view, 90, 28);
            assert!(rendered.contains("execute_code"), "{rendered}");
            assert!(rendered.contains("python script.py"), "{rendered}");
            assert!(rendered.contains(badge), "missing {badge}:\n{rendered}");
            assert!(rendered.contains("▸ [3] Deny"), "{rendered}");
        }

        // Moving right wraps from Deny (2) to Approve once (0).
        state.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        let rendered = snapshot(&UiView::from_state(&state), 90, 28);
        assert!(rendered.contains("▸ [1] Approve once"), "{rendered}");
        assert!(!rendered.contains("▸ [3] Deny"), "{rendered}");

        // Moving right again highlights Approve session (1).
        state.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        let rendered = snapshot(&UiView::from_state(&state), 90, 28);
        assert!(rendered.contains("▸ [2] Approve session"), "{rendered}");
    }

    struct RecordingDriver {
        decisions: std::sync::Mutex<Vec<(String, hermes_core::ApprovalChoice)>>,
    }

    impl crate::runner::TuiDriver for RecordingDriver {
        fn submit_prompt(&self, _prompt: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, _prompt: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn cancel(&self) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(
            &self,
            choice: hermes_core::ApprovalChoice,
        ) -> crate::runner::DriverFuture<'_, ()> {
            self.decisions
                .lock()
                .unwrap()
                .push(("<fallback>".to_owned(), choice));
            Box::pin(async { Ok(()) })
        }

        fn respond_approval_for_call(
            &self,
            call_id: &str,
            choice: hermes_core::ApprovalChoice,
        ) -> crate::runner::DriverFuture<'_, ()> {
            self.decisions
                .lock()
                .unwrap()
                .push((call_id.to_owned(), choice));
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(
            &self,
        ) -> crate::runner::DriverFuture<'_, crate::runner::TuiEventReceiver> {
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
    }

    #[tokio::test]
    async fn superseded_approvals_and_session_switch_are_explicitly_denied_with_call_id() {
        let mut state = app_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-1".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "ls".to_owned(),
            risk: "low".to_owned(),
            reason: "first".to_owned(),
        });
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-2".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "pwd".to_owned(),
            risk: "low".to_owned(),
            reason: "second".to_owned(),
        });
        assert_eq!(state.take_pending_denials(), vec!["call-1".to_owned()]);

        // Re-queue via session switch while call-2 is pending.
        state.apply_agent_event(AgentEvent::SessionSwitched {
            session_id: SessionId("session-2".to_owned()),
            title: "Other".to_owned(),
            usage: TokenUsage::default(),
        });
        assert_eq!(state.modal, ModalKind::None);

        let recording = std::sync::Arc::new(RecordingDriver {
            decisions: std::sync::Mutex::new(Vec::new()),
        });
        let driver: std::sync::Arc<dyn crate::runner::TuiDriver> = recording.clone();
        crate::runner::flush_pending_denials(&mut state, &driver).await;
        crate::runner::dispatch_action(
            &mut state,
            &driver,
            UiAction::ApprovalDecision {
                call_id: "call-3".to_owned(),
                choice: hermes_core::ApprovalChoice::ApproveOnce,
            },
        )
        .await;

        assert_eq!(
            *recording.decisions.lock().unwrap(),
            vec![
                ("call-2".to_owned(), hermes_core::ApprovalChoice::Deny),
                (
                    "call-3".to_owned(),
                    hermes_core::ApprovalChoice::ApproveOnce
                ),
            ]
        );
    }

    #[test]
    fn per_frame_event_drain_is_capped() {
        let mut state = app_state();
        let total = crate::runner::MAX_EVENTS_PER_FRAME + 25;
        let (tx, mut rx) = tokio::sync::mpsc::channel(total);
        for index in 0..total {
            tx.try_send(AgentEvent::Status {
                level: "info".to_owned(),
                message: format!("msg-{index}"),
            })
            .unwrap();
        }
        let first = crate::runner::drain_events_bounded(
            &mut state,
            &mut rx,
            crate::runner::MAX_EVENTS_PER_FRAME,
        );
        assert_eq!(first, crate::runner::MAX_EVENTS_PER_FRAME);
        let second = crate::runner::drain_events_bounded(
            &mut state,
            &mut rx,
            crate::runner::MAX_EVENTS_PER_FRAME,
        );
        assert_eq!(second, 25);
        assert_eq!(
            state.status_banner.as_ref().map(|(_, m)| m.as_str()),
            Some(format!("msg-{}", total - 1).as_str())
        );
    }

    #[test]
    fn report_driver_error_redacts_secrets() {
        let mut state = app_state();
        let error = hermes_core::HermesError::Protocol(
            "upstream failed: Authorization: Bearer super-secret-token-value-123456".to_owned(),
        );
        crate::runner::report_driver_error(&mut state, &error);
        let (level, message) = state.status_banner.unwrap();
        assert_eq!(level, "error");
        assert!(
            !message.contains("super-secret-token-value-123456"),
            "{message}"
        );
    }

    #[test]
    fn state_buffers_are_bounded() {
        let mut state = app_state();
        for index in 0..(crate::state::MAX_TRANSCRIPT_ENTRIES + 50) {
            state.apply_agent_event(AgentEvent::ContextCompressed {
                before_messages: index + 1,
                after_messages: index,
            });
        }
        assert_eq!(state.transcript.len(), crate::state::MAX_TRANSCRIPT_ENTRIES);

        let chunk = "é".repeat(4_096); // 8,192 bytes per chunk (multi-byte UTF-8)
        for _ in 0..200 {
            state.apply_agent_event(AgentEvent::TextDelta {
                delta: chunk.clone(),
            });
            state.apply_agent_event(AgentEvent::ReasoningDelta {
                delta: chunk.clone(),
            });
        }
        assert!(state.streaming_text.len() <= crate::state::MAX_STREAMING_BYTES);
        assert!(state.streaming_reasoning.len() <= crate::state::MAX_STREAMING_BYTES);
        assert!(state.streaming_text.len() > crate::state::MAX_STREAMING_BYTES - 8);
        assert!(state.streaming_reasoning.len() > crate::state::MAX_STREAMING_BYTES - 8);

        for index in 0..(crate::state::MAX_INPUT_HISTORY + 40) {
            state.composer = format!("/model m-{index}");
            let _ = state.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        }
        assert_eq!(state.input_history.len(), crate::state::MAX_INPUT_HISTORY);

        for index in 0..(crate::state::MAX_SUBAGENTS + 20) {
            state.apply_agent_event(AgentEvent::SubagentUpdated {
                child_id: SessionId(format!("child-{index}")),
                label: "worker".to_owned(),
                state: "running".to_owned(),
            });
        }
        assert_eq!(state.subagents.len(), crate::state::MAX_SUBAGENTS);
    }

    #[test]
    fn widgets_strip_bidi_overrides_and_project_state_fields_directly() {
        let mut state = app_state();
        state.is_busy = true;
        state.streaming_reasoning = "step \u{202E}live\u{202C}".to_owned();
        state.composer = "hello \u{2066}world\u{2069}".to_owned();
        state.status_banner = Some(("info".to_owned(), "status \u{202D}ok".to_owned()));
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-bidi".to_owned(),
            tool: "term\u{202E}inal".to_owned(),
            command_preview: "cat \u{202A}safe.txt\u{202E}hs.live".to_owned(),
            risk: "high".to_owned(),
            reason: "check \u{2067}cmd\u{2069}".to_owned(),
        });
        let view = UiView::from_state(&state);
        assert!(view.is_streaming);
        assert_eq!(view.reasoning_text, "step live");
        assert_eq!(view.input, "hello world");
        assert_eq!(view.cursor, "hello world".chars().count());
        assert_eq!(view.status.as_deref(), Some("status ok"));
        assert_eq!(view.approval_tool, "terminal");
        assert_eq!(view.approval_action, "cat safe.txths.live");
        assert_eq!(view.approval_reason, "check cmd");
        let rendered = snapshot(&view, 90, 28);
        assert!(
            !rendered
                .chars()
                .any(|ch| matches!(ch, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')),
            "bidi override leaked into rendered frame:\n{rendered}"
        );
    }

    #[test]
    fn quit_clears_approval_modal_and_queues_denial() {
        for (key_char, call_id) in [('c', "call-ctrl-c"), ('q', "call-ctrl-q")] {
            let mut state = app_state();
            state.apply_agent_event(AgentEvent::ApprovalRequested {
                call_id: call_id.to_owned(),
                tool: "terminal".to_owned(),
                command_preview: "rm -rf /tmp/x".to_owned(),
                risk: "high".to_owned(),
                reason: "destructive".to_owned(),
            });
            let action = state.handle_key(KeyEvent::new(
                KeyCode::Char(key_char),
                KeyModifiers::CONTROL,
            ));
            assert_eq!(action, Some(UiAction::Quit));
            assert!(state.should_quit);
            assert_eq!(state.modal, ModalKind::None);
            assert_eq!(state.take_pending_denials(), vec![call_id.to_owned()]);
        }
    }

    #[test]
    fn approval_modal_strips_control_chars_and_truncates_by_display_width() {
        let mut state = app_state();
        // 40 wide CJK chars = 80 display columns (would wrap under scalar-only 56-char cap).
        let wide = "漢".repeat(40);
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-wide".to_owned(),
            tool: format!("tool\x1b\x00\t{wide}"),
            command_preview: format!("cmd\x1b[31m\n{wide}"),
            risk: "critical".to_owned(),
            reason: format!("why\r\n\x07{wide}"),
        });
        let view = UiView::from_state(&state);
        let rendered = snapshot(&view, 90, 28);
        assert!(!rendered.contains('\x1b'), "ESC leaked:\n{rendered}");
        assert!(!rendered.contains('\x00'), "NUL leaked:\n{rendered}");
        assert!(!rendered.contains('\x07'), "BEL leaked:\n{rendered}");
        // Wide lines must stay single-line so all three choices remain visible.
        assert!(rendered.contains("[1] Approve once"), "{rendered}");
        assert!(rendered.contains("[2] Approve session"), "{rendered}");
        assert!(rendered.contains("▸ [3] Deny"), "{rendered}");
    }

    #[test]
    fn help_modal_includes_every_slash_command_and_plan_badge_respects_no_color() {
        let view = view_raw("Dark", ", modal: Some(Help)");
        let rendered = snapshot(&view, 90, 30);
        for spec in crate::state::SLASH_COMMANDS {
            assert!(
                rendered.contains(spec.name),
                "help modal missing {}:\n{rendered}",
                spec.name
            );
        }

        let mut state = app_state();
        assert!(!snapshot(&UiView::from_state(&state), 120, 24).contains("PLAN"));
        state.plan_mode = true;
        assert_contains(&UiView::from_state(&state), 120, 24, "PLAN");

        state.no_color = true;
        let buffer = draw_buffer(&UiView::from_state(&state), 120, 24);
        assert!(
            buffer
                .content
                .iter()
                .all(|cell| cell.fg == Color::Reset && cell.bg == Color::Reset)
        );
    }

    struct PlanModeDriver;

    impl crate::runner::TuiDriver for PlanModeDriver {
        fn submit_prompt(&self, _prompt: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn steer(&self, _prompt: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn cancel(&self) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn new_session(&self) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn switch_session(&self, _session_id: String) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn respond_approval(
            &self,
            _choice: hermes_core::ApprovalChoice,
        ) -> crate::runner::DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }
        fn subscribe_events(
            &self,
        ) -> crate::runner::DriverFuture<'_, crate::runner::TuiEventReceiver> {
            let (_tx, rx) = tokio::sync::mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
        fn set_plan_mode(&self, _enabled: bool) -> crate::runner::DriverFuture<'_, Option<String>> {
            Box::pin(async { Ok(None) })
        }
    }

    #[tokio::test]
    async fn runner_dispatches_all_new_actions_with_safe_default_notices() {
        let mut state = app_state();
        let recording = std::sync::Arc::new(RecordingDriver {
            decisions: std::sync::Mutex::new(Vec::new()),
        });
        let driver: std::sync::Arc<dyn crate::runner::TuiDriver> = recording;

        for (action, needle) in [
            (UiAction::Compact, "Context compaction"),
            (UiAction::Undo, "Checkpoint rollback"),
            (UiAction::ForkSession(Some("branch".to_owned())), "forking"),
            (UiAction::ShowStatus, "session-1"),
            (UiAction::ShowCron, "Cron job"),
            (UiAction::ShowHooks, "Tool hook"),
        ] {
            let quit = crate::runner::dispatch_action(&mut state, &driver, action).await;
            assert!(!quit);
            let (level, message) = state.status_banner.clone().unwrap();
            assert_eq!(level, "info");
            assert!(
                message.contains(needle),
                "expected {needle:?} in {message:?}"
            );
        }

        // Default driver fails closed on plan mode: state stays false and badge stays hidden.
        crate::runner::dispatch_action(&mut state, &driver, UiAction::SetPlanMode(true)).await;
        assert!(!state.plan_mode);
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "warn");
        assert!(
            message.contains("Plan mode is not supported by the active driver."),
            "{message}"
        );
        assert!(!snapshot(&UiView::from_state(&state), 120, 24).contains("PLAN"));

        // A driver confirming plan mode (`Ok(None)`) flips state cleanly in both directions.
        let plan_driver: std::sync::Arc<dyn crate::runner::TuiDriver> =
            std::sync::Arc::new(PlanModeDriver);
        crate::runner::dispatch_action(&mut state, &plan_driver, UiAction::SetPlanMode(true)).await;
        assert!(state.plan_mode);
        crate::runner::dispatch_action(&mut state, &plan_driver, UiAction::ShowStatus).await;
        let (_, status_msg) = state.status_banner.clone().unwrap();
        assert!(status_msg.contains("plan (read-only)"), "{status_msg}");
        crate::runner::dispatch_action(&mut state, &plan_driver, UiAction::SetPlanMode(false))
            .await;
        assert!(!state.plan_mode);
    }

    #[test]
    fn status_summary_and_driver_notice_strip_c0_c1_and_bidi_controls() {
        let mut state = AppState::new(
            "prof\u{009B}31m",
            "prov\x1b[31m",
            "mod\u{202E}el",
            ThemeName::Dark,
            false,
            SessionId("s\u{009B}1\u{202E}".to_owned()),
        );
        let summary = state.status_summary();
        assert!(!summary.contains('\u{009B}'), "{summary:?}");
        assert!(!summary.contains('\u{202E}'), "{summary:?}");
        assert!(!summary.contains('\x1b'), "{summary:?}");
        assert!(summary.contains("s1"));
        assert!(summary.contains("prov[31m/model"));

        crate::runner::report_driver_notice(
            &mut state,
            "info",
            "ok \u{009B}31mred \u{202E}rlo \x1b[0mdone",
        );
        let (_, notice) = state.status_banner.clone().unwrap();
        assert!(!notice.contains('\u{009B}'), "{notice:?}");
        assert!(!notice.contains('\u{202E}'), "{notice:?}");
        assert!(!notice.contains('\x1b'), "{notice:?}");

        let view = UiView::from_state(&state);
        assert!(!view.profile.contains('\u{009B}'));
        assert!(!view.provider.contains('\x1b'));
        assert!(!view.model.contains('\u{202E}'));
    }
}
