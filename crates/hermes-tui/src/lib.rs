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
    use hermes_core::ThemeName;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::buffer::Buffer;
    use ratatui::style::Color;

    use crate::state::AppState;
    use crate::widgets::{UiView, navigation_target};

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
}
