#![forbid(unsafe_code)]

//! Golden fail-closed MEDIA marker extraction and policy filtering checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;

use hermes_platforms::delivery::extract_safe_media_markers_with_policy;
use hermes_security::OutboundSafetyPolicy;
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "f9a7fa48559b76f239242c4ec7c66d03a8612bd2";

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
    homes: Vec<String>,
    hermes_roots: Vec<String>,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    input: String,
    expected: Expected,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    cleaned_text: String,
    kept_markers: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Evaluation {
    cleaned_text: String,
    kept_markers: Vec<String>,
}

fn evaluate(input: &str, policy: &OutboundSafetyPolicy) -> Evaluation {
    let (cleaned_text, kept_markers) = extract_safe_media_markers_with_policy(input, policy);
    Evaluation {
        cleaned_text,
        kept_markers,
    }
}

#[test]
fn platform_media_markers_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/platform_media_markers_contract.json"
    ))?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "platform_media_markers_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_ne!(fixture.homes, [] as [String; 0]);
    assert_ne!(fixture.hermes_roots, [] as [String; 0]);
    assert_eq!(fixture.cases.len(), 13);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let policy = OutboundSafetyPolicy::new(
        fixture
            .homes
            .iter()
            .map(|home| PathBuf::from(home.as_str())),
        fixture
            .hermes_roots
            .iter()
            .map(|root| PathBuf::from(root.as_str())),
    );

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(&case.input, &policy);
        let second = evaluate(&case.input, &policy);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected output");
        assert_eq!(
            first.cleaned_text, case.expected.cleaned_text,
            "{name} cleaned text"
        );
        assert_eq!(
            first.kept_markers, case.expected.kept_markers,
            "{name} kept markers"
        );
    }
    Ok(())
}
