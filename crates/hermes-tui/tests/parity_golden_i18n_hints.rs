#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden parity checks for optional `I18nCatalog` runtime hint rendering.
//!
//! `hermes_tui::state::sanitize_terminal_inline` is crate-private
//! (`pub(crate) fn sanitize_terminal_inline(text: &str) -> String`), so the
//! control/ANSI/bidi cases drive it through the public
//! `hermes_tui::render::render_translated_label` helper, which is the exact
//! function `hermes_tui::render::render` uses for the keybinding hint bar.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_core::{HermesHome, I18nCatalog, SessionId, ThemeName};
use hermes_tui::render::{render, render_translated_label};
use hermes_tui::state::AppState;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::{Buffer, Cell};
use serde::Deserialize;
use serde::de::DeserializeOwned;

const UPSTREAM_SHA: &str = "db233300833e0a3db4927e59171af5df15e2b3fd";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<HintCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HintCase {
    name: String,
    catalog: Option<CatalogSpec>,
    key: String,
    fallback: String,
    frame: FrameSize,
    expected: Outcome,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogSpec {
    language: String,
    yaml: String,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameSize {
    width: u16,
    height: u16,
}

#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    catalog_attached: bool,
    language: Option<String>,
    label: String,
    hint_row: String,
    frame_changed: bool,
}

fn load_json<T: DeserializeOwned>(file_name: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity")
        .join(file_name);
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn base_state() -> AppState {
    AppState::new(
        "fixture-profile",
        "fixture-provider",
        "fixture-model",
        ThemeName::Dark,
        false,
        SessionId("fixture-session".to_owned()),
    )
}

fn load_catalog(spec: &CatalogSpec) -> I18nCatalog {
    let dir = tempfile::tempdir().unwrap();
    let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let locale = home.locales_dir().join(format!("{}.yaml", spec.language));
    std::fs::write(locale, spec.yaml.as_bytes()).unwrap();
    I18nCatalog::load(&home, None, spec.language.as_str()).unwrap()
}

fn render_buffer(state: &AppState, size: FrameSize) -> Buffer {
    let backend = TestBackend::new(size.width, size.height);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|frame| render(frame, state)).unwrap();
    terminal.backend().buffer().clone()
}

fn buffer_text(buffer: &Buffer, size: FrameSize) -> String {
    let mut text = String::new();
    for y in 0..size.height {
        for x in 0..size.width {
            text.push_str(buffer.cell((x, y)).map_or(" ", Cell::symbol));
        }
        text.push('\n');
    }
    text
}

fn buffer_hint_row(buffer: &Buffer, size: FrameSize) -> String {
    let y = size.height.saturating_sub(1);
    let mut row = String::new();
    for x in 0..size.width {
        row.push_str(buffer.cell((x, y)).map_or(" ", Cell::symbol));
    }
    row.trim().to_owned()
}

fn evaluate(case: &HintCase) -> Outcome {
    let state = case.catalog.as_ref().map_or_else(base_state, |spec| {
        base_state().with_i18n_catalog(load_catalog(spec))
    });
    let default_frame = render_buffer(&base_state(), case.frame);
    let rendered_frame = render_buffer(&state, case.frame);
    Outcome {
        catalog_attached: state.i18n.is_some(),
        language: state
            .i18n
            .as_ref()
            .map(|catalog| catalog.language().to_owned()),
        label: render_translated_label(&state, case.key.as_str(), case.fallback.as_str()),
        hint_row: buffer_hint_row(&rendered_frame, case.frame),
        frame_changed: buffer_text(&rendered_frame, case.frame)
            != buffer_text(&default_frame, case.frame),
    }
}

const fn is_bidi_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn assert_clean(text: &str, case: &str) {
    assert!(
        !text.chars().any(|ch| ch.is_control() || is_bidi_mark(ch)),
        "case {case} kept control or bidi characters: {text:?}"
    );
}

#[test]
fn i18n_runtime_hints_contract_matches_every_golden_case_twice() {
    let fixture: GoldenFixture = load_json("i18n_runtime_hints_contract.json");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "i18n_runtime_hints_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 7);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let default_case = fixture.cases.first().unwrap();
    assert!(default_case.catalog.is_none());
    assert!(!default_case.expected.catalog_attached);
    assert!(!default_case.expected.frame_changed);
    assert_eq!(default_case.expected.label, default_case.expected.hint_row);

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case);
        let second = evaluate(case);
        assert_eq!(first, second, "{name} must render deterministically");
        assert_eq!(first, case.expected, "{name}");
        assert_clean(&first.label, name);
        assert_clean(&first.hint_row, name);
        match &case.catalog {
            Some(spec) => assert_eq!(
                first.language.as_deref(),
                Some(spec.language.as_str()),
                "{name}"
            ),
            None => assert_eq!(first.language, None, "{name}"),
        }
    }
}

#[test]
fn translated_label_helper_signature_is_stable() {
    let helper: for<'state, 'key, 'fallback> fn(
        &'state AppState,
        &'key str,
        &'fallback str,
    ) -> String = render_translated_label;
    let state = base_state();
    assert_eq!(helper(&state, "tui.hint.absent", "fallback"), "fallback");
}
