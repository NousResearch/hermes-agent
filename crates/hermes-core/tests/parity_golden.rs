#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden continuation wire strings and locale catalog key-set checks.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_core::ContinuationReason;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_yaml_ng::Value;

const UPSTREAM_SHA: &str = "41a682ef336b99a71e80a30ea09641415caa6876";
const TUI_OVERLAY_UPSTREAM_SHA: &str = "db233300833e0a3db4927e59171af5df15e2b3fd";
const REQUIRED_SHARED_KEYS: [&str; 3] = [
    "explainer.persistence.tool_round",
    "explainer.persistence.tool_round_busy",
    "explainer.persistence.tool_round_check",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireFixture {
    upstream_sha: String,
    family: String,
    description: String,
    cases: Vec<WireCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCase {
    name: String,
    expected: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocaleFixture {
    upstream_sha: String,
    family: String,
    description: String,
    cases: Vec<LocaleCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LocaleCase {
    name: String,
    top_level_key_count: usize,
    top_level_keys: Vec<String>,
    flattened_key_count: usize,
    flattened_keys: Vec<String>,
    required_shared_keys: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TuiLocaleFixture {
    upstream_sha: String,
    family: String,
    description: String,
    cases: Vec<TuiLocaleCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TuiLocaleCase {
    name: String,
    top_level_key_count: usize,
    top_level_keys: Vec<String>,
    flattened_key_count: usize,
    flattened_keys: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
struct CatalogKeys {
    top_level: Vec<String>,
    flattened: BTreeSet<String>,
}

fn load_json<T: DeserializeOwned>(file_name: &str) -> T {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity")
        .join(file_name);
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn check_metadata(upstream_sha: &str, family: &str, description: &str, expected_family: &str) {
    assert_eq!(upstream_sha, UPSTREAM_SHA);
    assert_eq!(family, expected_family);
    assert_ne!(description.trim(), "");
}

const fn continuation_reasons() -> [ContinuationReason; 17] {
    [
        ContinuationReason::Eligible,
        ContinuationReason::FenceUnreadable,
        ContinuationReason::UnverifiedWorkerHold,
        ContinuationReason::UserStopped,
        ContinuationReason::PendingWait,
        ContinuationReason::FollowupAlreadyStarted,
        ContinuationReason::MissingTurnAnchor,
        ContinuationReason::MalformedRow,
        ContinuationReason::UnexpectedUserRow,
        ContinuationReason::UnexpectedMessageRole,
        ContinuationReason::AlreadyAnswered,
        ContinuationReason::ParallelToolRound,
        ContinuationReason::UnidentifiedToolCall,
        ContinuationReason::UnansweredToolCall,
        ContinuationReason::UnmatchedToolResult,
        ContinuationReason::UnverifiedToolResult,
        ContinuationReason::NoVerifiedToolResult,
    ]
}

#[test]
fn continuation_wire_strings_match_golden_order_and_set_twice() {
    let fixture: WireFixture = load_json("session_rules_wire_strings.json");
    check_metadata(
        &fixture.upstream_sha,
        &fixture.family,
        &fixture.description,
        "session_rules_wire_strings",
    );
    assert_eq!(fixture.cases.len(), 17);

    let reasons = continuation_reasons();
    let first: Vec<&str> = reasons.iter().map(|reason| reason.as_str()).collect();
    let second: Vec<&str> = reasons.iter().map(|reason| reason.as_str()).collect();
    assert_eq!(first, second);

    for (case, actual) in fixture.cases.iter().zip(first.iter().copied()) {
        assert_eq!(case.expected, actual, "{}", case.name);
    }
    let actual_set: BTreeSet<&str> = first.iter().copied().collect();
    let expected_set: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.expected.as_str())
        .collect();
    assert_eq!(actual_set.len(), 17);
    assert_eq!(actual_set, expected_set);
}

fn flatten_yaml_keys(value: &Value, prefix: &mut String, keys: &mut BTreeSet<String>) {
    if let Value::Mapping(mapping) = value {
        for (key, nested) in mapping {
            let key = key.as_str().unwrap();
            let prefix_len = prefix.len();
            if !prefix.is_empty() {
                prefix.push('.');
            }
            prefix.push_str(key);
            flatten_yaml_keys(nested, prefix, keys);
            prefix.truncate(prefix_len);
        }
    } else if matches!(value, Value::String(_)) && !prefix.is_empty() {
        keys.insert(prefix.clone());
    }
}

fn parse_catalog_keys(source: &str) -> CatalogKeys {
    let value: Value = serde_yaml_ng::from_str(source).unwrap();
    let mapping = value.as_mapping().unwrap();
    let mut top_level: Vec<String> = mapping
        .keys()
        .map(|key| key.as_str().unwrap().to_owned())
        .collect();
    top_level.sort_unstable();
    let mut flattened = BTreeSet::new();
    flatten_yaml_keys(&value, &mut String::new(), &mut flattened);
    CatalogKeys {
        top_level,
        flattened,
    }
}

fn read_catalog_keys(path: &Path) -> CatalogKeys {
    let source = std::fs::read_to_string(path).unwrap();
    parse_catalog_keys(&source)
}

fn catalog_keys_bytes(keys: &CatalogKeys) -> Vec<u8> {
    let mut rendered = String::new();
    for key in &keys.top_level {
        rendered.push_str(key);
        rendered.push('\n');
    }
    rendered.push('\0');
    for key in &keys.flattened {
        rendered.push_str(key);
        rendered.push('\n');
    }
    rendered.into_bytes()
}

fn base_catalog_names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .filter_map(|entry| {
            let file_name = entry.unwrap().file_name();
            let name = file_name.to_str().unwrap();
            if !Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml"))
                || name.ends_with(".tui.yaml")
            {
                return None;
            }
            Some(name.strip_suffix(".yaml").unwrap().to_owned())
        })
        .collect();
    names.sort_unstable();
    names
}

fn assert_sorted_unique(keys: &[String]) {
    assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn every_base_locale_catalog_matches_its_golden_key_sets_twice() {
    let fixture: LocaleFixture = load_json("locale_catalog_keys.json");
    check_metadata(
        &fixture.upstream_sha,
        &fixture.family,
        &fixture.description,
        "locale_catalog_keys",
    );
    assert_eq!(fixture.cases.len(), 17);

    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    let expected_names: Vec<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(base_catalog_names(&directory), expected_names);

    for case in &fixture.cases {
        assert_eq!(case.top_level_key_count, case.top_level_keys.len());
        assert_eq!(case.flattened_key_count, case.flattened_keys.len());
        assert_sorted_unique(&case.top_level_keys);
        assert_sorted_unique(&case.flattened_keys);
        assert_sorted_unique(&case.required_shared_keys);
        assert_eq!(case.required_shared_keys, REQUIRED_SHARED_KEYS);

        let path = directory.join(format!("{}.yaml", case.name));
        let first = read_catalog_keys(&path);
        let second = read_catalog_keys(&path);
        assert_eq!(first, second, "{}", case.name);
        assert_eq!(first.top_level, case.top_level_keys, "{}", case.name);
        let flattened: Vec<String> = first.flattened.into_iter().collect();
        assert_eq!(flattened, case.flattened_keys, "{}", case.name);
        for key in REQUIRED_SHARED_KEYS {
            assert!(case.flattened_keys.iter().any(|candidate| candidate == key));
            assert!(flattened.iter().any(|candidate| candidate == key));
        }
    }
}

#[test]
fn tui_locale_overlays_match_golden_keys_twice() {
    let fixture: TuiLocaleFixture = load_json("locale_tui_overlay_keys.json");
    assert_eq!(fixture.upstream_sha, TUI_OVERLAY_UPSTREAM_SHA);
    assert_eq!(fixture.family, "locale_tui_overlay_keys");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 16);

    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    for case in &fixture.cases {
        assert_eq!(case.top_level_key_count, case.top_level_keys.len());
        assert_eq!(case.flattened_key_count, case.flattened_keys.len());
        assert_eq!(case.flattened_key_count, 1471);
        assert_sorted_unique(&case.top_level_keys);
        assert_sorted_unique(&case.flattened_keys);

        let path = directory.join(&case.name);
        let first_source = std::fs::read_to_string(&path).unwrap();
        let second_source = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            first_source.as_bytes(),
            second_source.as_bytes(),
            "{}",
            case.name
        );

        let first = parse_catalog_keys(&first_source);
        let second = parse_catalog_keys(&second_source);
        assert_eq!(first, second, "{}", case.name);
        assert_eq!(
            catalog_keys_bytes(&first),
            catalog_keys_bytes(&second),
            "{}",
            case.name
        );

        assert_eq!(
            first.top_level.len(),
            case.top_level_key_count,
            "{}",
            case.name
        );
        assert_eq!(first.top_level, case.top_level_keys, "{}", case.name);
        let flattened: Vec<String> = first.flattened.into_iter().collect();
        assert_eq!(flattened.len(), case.flattened_key_count, "{}", case.name);
        assert_eq!(flattened, case.flattened_keys, "{}", case.name);
    }
}
