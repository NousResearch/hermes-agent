#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden continuation wire strings.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_core::ContinuationReason;
use serde::Deserialize;
use serde::de::DeserializeOwned;

const UPSTREAM_SHA: &str = "41a682ef336b99a71e80a30ea09641415caa6876";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<WireCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCase {
    name: String,
    expected: String,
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
