#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden parity checks for panel- and modal-chrome localization through the
//! layered `I18nCatalog` TUI overlay loader.
//!
//! Cases drive the public `hermes_tui::render::render` compositor exactly like
//! the live event loop: a projected `AppState` with an attached catalog built
//! by `I18nCatalog::load_with_tui_overlay`, rendered onto a `TestBackend`
//! buffer.  Every case is evaluated twice and must render byte-identical
//! frames; every rendered row must stay free of terminal control and
//! bidirectional formatting characters.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hermes_core::{HermesHome, I18nCatalog, SessionId, ThemeName, normalize_language};
use hermes_security::approval::RiskLevel;
use hermes_tui::render::{render, render_translated_label};
use hermes_tui::state::{
    AppState, DEFAULT_APPROVAL_SELECTION, ModalKind, SlashCommandSpec, TranscriptEntry,
};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::buffer::{Buffer, Cell};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use time::OffsetDateTime;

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
    cases: Vec<PanelCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PanelCase {
    name: String,
    catalog: Option<CatalogSpec>,
    state: StateSpec,
    frame: FrameSize,
    expected: ExpectedOutcome,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CatalogSpec {
    language: String,
    #[serde(default)]
    use_bundled: bool,
    #[serde(default)]
    profile_yaml: Option<String>,
    #[serde(default)]
    profile_tui_yaml: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StateSpec {
    #[serde(default)]
    transcript_entries: usize,
    #[serde(default)]
    modal: Option<String>,
    #[serde(default)]
    slash_suggestions: bool,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameSize {
    width: u16,
    height: u16,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedOutcome {
    catalog_attached: bool,
    language: Option<String>,
    labels: Vec<LabelExpectation>,
    frame_contains: Vec<String>,
    frame_not_contains: Vec<String>,
    frame_changed: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LabelExpectation {
    key: String,
    fallback: String,
    value: String,
}

fn load_json<T: DeserializeOwned>(file_name: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity")
        .join(file_name);
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn bundled_locales_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/locales")
}

fn build_state(spec: &StateSpec) -> AppState {
    let mut state = AppState::new(
        "fixture-profile",
        "fixture-provider",
        "fixture-model",
        ThemeName::Dark,
        false,
        SessionId("fixture-session".to_owned()),
    );
    for index in 0..spec.transcript_entries {
        state.transcript.push(TranscriptEntry::User {
            content: format!("fixture message {index}"),
            timestamp: OffsetDateTime::UNIX_EPOCH,
        });
    }
    if spec.slash_suggestions {
        state.slash_suggestions = vec![SlashCommandSpec {
            name: "/fixture",
            description: "fixture suggestion",
        }];
    }
    state.modal = match spec.modal.as_deref() {
        None => ModalKind::None,
        Some("approval") => ModalKind::Approval {
            call_id: "fixture-call".to_owned(),
            tool: "fixture-tool".to_owned(),
            command: "fixture --command".to_owned(),
            risk: RiskLevel::Medium,
            reason: "fixture reason".to_owned(),
            selected: DEFAULT_APPROVAL_SELECTION,
        },
        Some("help") => ModalKind::Help,
        Some("sessionPicker") => ModalKind::SessionPicker {
            query: String::new(),
            selected: 0,
        },
        Some("commandPalette") => ModalKind::CommandPalette {
            query: String::new(),
            selected: 0,
        },
        Some(other) => panic!("unknown modal spec {other:?}"),
    };
    state
}

fn load_catalog(spec: &CatalogSpec) -> I18nCatalog {
    let dir = tempfile::tempdir().unwrap();
    let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let language = normalize_language(&spec.language);
    if let Some(yaml) = &spec.profile_yaml {
        std::fs::write(home.locales_dir().join(format!("{language}.yaml")), yaml).unwrap();
    }
    if let Some(yaml) = &spec.profile_tui_yaml {
        std::fs::write(
            home.locales_dir().join(format!("{language}.tui.yaml")),
            yaml,
        )
        .unwrap();
    }
    let bundled_dir = spec.use_bundled.then(bundled_locales_dir);
    let bundled = bundled_dir.as_deref();
    I18nCatalog::load_with_tui_overlay(&home, bundled, &spec.language).unwrap()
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
        let mut x = 0;
        while x < size.width {
            let symbol = buffer.cell((x, y)).map_or(" ", Cell::symbol);
            text.push_str(symbol);
            let width = u16::try_from(ratatui::text::Span::raw(symbol).width()).unwrap_or(1);
            x = x.saturating_add(width.max(1));
        }
        text.push('\n');
    }
    text
}

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    catalog_attached: bool,
    language: Option<String>,
    labels: Vec<String>,
    frame_text: String,
    frame_changed: bool,
}

fn evaluate(case: &PanelCase) -> Outcome {
    let state = case.catalog.as_ref().map_or_else(
        || build_state(&case.state),
        |spec| build_state(&case.state).with_i18n_catalog(load_catalog(spec)),
    );
    let rendered = render_buffer(&state, case.frame);
    let frame_text = buffer_text(&rendered, case.frame);
    let default_state = build_state(&case.state);
    let default_frame = render_buffer(&default_state, case.frame);
    Outcome {
        catalog_attached: state.i18n.is_some(),
        language: state
            .i18n
            .as_ref()
            .map(|catalog| catalog.language().to_owned()),
        labels: case
            .expected
            .labels
            .iter()
            .map(|label| render_translated_label(&state, &label.key, &label.fallback))
            .collect(),
        frame_changed: frame_text != buffer_text(&default_frame, case.frame),
        frame_text,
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
fn i18n_panel_localization_contract_matches_every_golden_case_twice() {
    let fixture: GoldenFixture = load_json("i18n_panel_localization_contract.json");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "i18n_panel_localization_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 8);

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
    assert!(
        default_case
            .expected
            .labels
            .iter()
            .all(|label| label.value == label.fallback)
    );

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case);
        let second = evaluate(case);
        assert_eq!(first, second, "{name} must render deterministically");

        let expected = &case.expected;
        assert_eq!(first.catalog_attached, expected.catalog_attached, "{name}");
        assert_eq!(first.language, expected.language, "{name}");
        assert_eq!(first.labels.len(), expected.labels.len(), "{name}");
        for (value, label) in first.labels.iter().zip(&expected.labels) {
            assert_eq!(value, &label.value, "{name} label {}", label.key);
        }
        for needle in &expected.frame_contains {
            assert!(
                first.frame_text.contains(needle.as_str()),
                "{name} must contain {needle:?}:\n{}",
                first.frame_text
            );
        }
        for needle in &expected.frame_not_contains {
            assert!(
                !first.frame_text.contains(needle.as_str()),
                "{name} must not contain {needle:?}:\n{}",
                first.frame_text
            );
        }
        assert_eq!(first.frame_changed, expected.frame_changed, "{name}");
        for row in first.frame_text.split('\n') {
            assert_clean(row, name);
        }
        match &case.catalog {
            Some(spec) => assert_eq!(
                first.language.as_deref(),
                Some(normalize_language(&spec.language).as_str()),
                "{name}"
            ),
            None => assert_eq!(first.language, None, "{name}"),
        }
    }
}

#[test]
fn tui_overlay_loader_signature_is_stable() {
    let loader: fn(&HermesHome, Option<&Path>, &str) -> hermes_core::HermesResult<I18nCatalog> =
        I18nCatalog::load_with_tui_overlay;
    let dir = tempfile::tempdir().unwrap();
    let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let catalog = loader(&home, None, "fr").unwrap();
    assert_eq!(catalog.language(), "fr");
}
