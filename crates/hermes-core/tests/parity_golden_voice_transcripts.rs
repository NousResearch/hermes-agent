#![forbid(unsafe_code)]

//! Golden live voice transcript metadata contracts.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use hermes_core::{
    MAX_VOICE_ENVELOPES, MAX_VOICE_LINES, MAX_VOICE_METADATA_BYTES, MAX_VOICE_METADATA_DEPTH,
    MAX_VOICE_METADATA_NODES, MAX_VOICE_WINDOW_BYTES, MAX_VOICE_WINDOWS, VOICE_CONTEXT_LIMIT,
    VOICE_TRANSCRIPT_HEADER, VOICE_TRANSCRIPT_METADATA_KEY, merge_voice_windows,
    merged_batch_display_metadata, user_row_content, without_voice_transcript,
};
use serde::Deserialize;
use serde_json::{Map, Value};

const UPSTREAM_SHA: &str = "6abadf242e9a57b98e2e940871cf84bb29bb0c95";
const UPSTREAM_PATHS: [&str; 1] = ["session_rules/voice_transcripts.py"];
const FIXTURE_FAMILY: &str = "voice_transcripts_contract";
const FIXTURE_DERIVATION: &str = "Ported from 6abadf242e9a: live voice window overlap merging, display metadata stripping and batch folding, and budgeted user row transcript formatting in voice_transcripts.py.";
const EXPECTED_CASES: usize = 36;
const BANNED_DERIVATION_MARKERS: [&str; 16] = [
    "agent",
    "card",
    "confidential",
    "finding",
    "internal",
    "model",
    "private",
    "proprietary",
    "scanner",
    "tool",
    "unknown",
    "todo",
    "example",
    "dummy",
    "fake",
    "none",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    kind: String,
    #[serde(default)]
    windows: Vec<String>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    envelopes: Vec<Option<Map<String, Value>>>,
    #[serde(default)]
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    display_metadata: Option<Map<String, Value>>,
    #[serde(default)]
    quoted_lines: Option<Vec<String>>,
    #[serde(default)]
    budget: Option<usize>,
    expected: Value,
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/voice_transcripts_contract.json")
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let bytes = std::fs::read(fixture_path())?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_metadata(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    let expected_paths = UPSTREAM_PATHS
        .iter()
        .copied()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    assert_eq!(fixture.upstream_paths, expected_paths);
    assert_eq!(fixture.derivation, FIXTURE_DERIVATION);
    let derivation_length = fixture.derivation.chars().count();
    assert!((10..=240).contains(&derivation_length));
    let lowered = fixture.derivation.to_lowercase();
    for marker in BANNED_DERIVATION_MARKERS {
        assert!(
            !lowered.contains(marker),
            "fixture derivation contains a banned marker"
        );
    }

    assert_eq!(fixture.family, FIXTURE_FAMILY);
    let path = fixture_path();
    let file_stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| invalid("parity fixture path has no UTF-8 file stem"))?;
    assert_eq!(fixture.family, file_stem);
    assert_ne!(fixture.description.trim(), "");
    Ok(())
}

fn evaluate_case(case: &Case) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "merge_voice_windows" => {
            let windows = case.windows.iter().map(String::as_str).collect::<Vec<_>>();
            Ok(Value::String(merge_voice_windows(&windows)?))
        }
        "without_voice_transcript" => {
            let metadata = case
                .metadata
                .as_ref()
                .ok_or_else(|| invalid(format!("case {} has no metadata", case.name)))?;
            Ok(serde_json::to_value(without_voice_transcript(metadata)?)?)
        }
        "merged_batch_display_metadata" => Ok(serde_json::to_value(
            merged_batch_display_metadata(&case.envelopes)?,
        )?),
        "user_row_content" => {
            let quoted = case
                .quoted_lines
                .as_ref()
                .map(|entries| entries.iter().cloned().collect::<BTreeSet<_>>());
            Ok(Value::String(user_row_content(
                &case.role,
                &case.content,
                case.display_metadata.as_ref(),
                quoted.as_ref(),
                case.budget,
            )?))
        }
        other => Err(invalid(format!(
            "unknown voice transcript case kind {other:?}"
        ))),
    }
}

#[test]
fn voice_transcripts_match_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture)?;
    assert_eq!(fixture.cases.len(), EXPECTED_CASES);

    let mut names = BTreeSet::new();
    let mut kind_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate voice transcript case name {}",
            case.name
        );
        *kind_counts.entry(case.kind.as_str()).or_default() += 1;

        let first = evaluate_case(case)?;
        let second = evaluate_case(case)?;
        assert_eq!(first, case.expected, "golden mismatch in {}", case.name);
        assert_eq!(second, case.expected, "second mismatch in {}", case.name);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "voice transcript case {} is not byte-stable",
            case.name
        );
    }

    assert_eq!(names.len(), EXPECTED_CASES);
    assert_eq!(kind_counts.len(), 4);
    assert_eq!(kind_counts.get("merge_voice_windows"), Some(&10));
    assert_eq!(kind_counts.get("without_voice_transcript"), Some(&4));
    assert_eq!(kind_counts.get("merged_batch_display_metadata"), Some(&10));
    assert_eq!(kind_counts.get("user_row_content"), Some(&12));
    assert_eq!(kind_counts.values().copied().sum::<usize>(), EXPECTED_CASES);
    Ok(())
}

fn metadata_with(entries: &[(&str, Value)]) -> Map<String, Value> {
    entries
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).clone()))
        .collect()
}

fn nested_metadata(array_count: usize) -> Map<String, Value> {
    let mut nested = Value::Null;
    for _ in 0..array_count {
        nested = Value::Array(vec![nested]);
    }
    metadata_with(&[("nested", nested)])
}

#[test]
fn voice_window_count_limit_fails_closed() -> Result<(), Box<dyn Error>> {
    let accepted = vec![""; MAX_VOICE_WINDOWS];
    assert_eq!(merge_voice_windows(&accepted)?, "");
    let rejected = vec![""; MAX_VOICE_WINDOWS + 1];
    assert!(merge_voice_windows(&rejected).is_err());
    Ok(())
}

#[test]
fn voice_window_bytes_limit_fails_closed() -> Result<(), Box<dyn Error>> {
    let accepted = "a".repeat(MAX_VOICE_WINDOW_BYTES);
    let merged = merge_voice_windows(&[accepted.as_str()])?;
    assert_eq!(merged.chars().count(), VOICE_CONTEXT_LIMIT);
    let unchanged = user_row_content("user", &accepted, None, None, None)?;
    assert_eq!(unchanged, accepted);

    let rejected = "a".repeat(MAX_VOICE_WINDOW_BYTES + 1);
    assert!(merge_voice_windows(&[rejected.as_str()]).is_err());
    assert!(user_row_content("user", &rejected, None, None, None).is_err());
    Ok(())
}

#[test]
fn voice_envelope_count_limit_fails_closed() -> Result<(), Box<dyn Error>> {
    let accepted = vec![None; MAX_VOICE_ENVELOPES];
    assert_eq!(merged_batch_display_metadata(&accepted)?, None);
    let rejected = vec![None; MAX_VOICE_ENVELOPES + 1];
    assert!(merged_batch_display_metadata(&rejected).is_err());
    Ok(())
}

#[test]
fn voice_line_count_limit_fails_closed() -> Result<(), Box<dyn Error>> {
    let accepted = "abcdef\n".repeat(MAX_VOICE_LINES);
    let merged = merge_voice_windows(&[accepted.as_str()])?;
    assert_eq!(merged.chars().count(), VOICE_CONTEXT_LIMIT);
    let rejected = "abcdef\n".repeat(MAX_VOICE_LINES + 1);
    assert!(merge_voice_windows(&[rejected.as_str()]).is_err());

    let transcript = Value::String(rejected);
    let metadata = metadata_with(&[(VOICE_TRANSCRIPT_METADATA_KEY, transcript)]);
    assert!(user_row_content("user", "content", Some(&metadata), None, None).is_err());
    Ok(())
}

#[test]
fn voice_metadata_depth_limit_fails_closed() {
    let accepted = nested_metadata(MAX_VOICE_METADATA_DEPTH - 2);
    assert!(without_voice_transcript(&accepted).is_ok());
    let rejected = nested_metadata(MAX_VOICE_METADATA_DEPTH - 1);
    assert!(without_voice_transcript(&rejected).is_err());

    let envelope = Some(rejected);
    assert!(merged_batch_display_metadata(&[envelope]).is_err());
}

#[test]
fn voice_metadata_node_limit_fails_closed() {
    let mut accepted = Map::new();
    for index in 0..(MAX_VOICE_METADATA_NODES - 1) {
        accepted.insert(format!("key_{index}"), Value::Bool(true));
    }
    assert!(without_voice_transcript(&accepted).is_ok());

    let mut rejected = accepted;
    rejected.insert("extra".to_owned(), Value::Bool(true));
    assert!(without_voice_transcript(&rejected).is_err());

    let envelope = Some(rejected);
    assert!(merged_batch_display_metadata(&[envelope]).is_err());
}

#[test]
fn voice_metadata_byte_limit_fails_closed() {
    let key = "payload";
    let accepted_len = MAX_VOICE_METADATA_BYTES - key.len();
    let accepted = metadata_with(&[(key, Value::String("a".repeat(accepted_len)))]);
    assert!(without_voice_transcript(&accepted).is_ok());

    let rejected = metadata_with(&[(key, Value::String("a".repeat(MAX_VOICE_METADATA_BYTES + 1)))]);
    assert!(without_voice_transcript(&rejected).is_err());
    assert!(user_row_content("user", "content", Some(&rejected), None, None).is_err());
    assert!(merged_batch_display_metadata(&[Some(rejected)]).is_err());
}

#[test]
fn user_row_budget_usize_max_succeeds_without_overflow() -> Result<(), Box<dyn Error>> {
    let transcript = "User: first\nUser: second";
    let metadata = metadata_with(&[(
        VOICE_TRANSCRIPT_METADATA_KEY,
        Value::String(transcript.to_owned()),
    )]);
    let rendered = user_row_content("user", "content", Some(&metadata), None, Some(usize::MAX))?;
    assert_eq!(
        rendered,
        format!("content\n{VOICE_TRANSCRIPT_HEADER}{transcript}\n]")
    );
    Ok(())
}
