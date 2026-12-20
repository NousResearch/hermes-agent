#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden response-size phrase masking checks.

use std::collections::BTreeSet;

use hermes_providers::failure::mask_response_size_phrases;
use serde::Deserialize;

const UPSTREAM_SHA: &str = "41a682ef336b99a71e80a30ea09641415caa6876";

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
    cases: Vec<MaskCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskCase {
    name: String,
    input: String,
    expected: String,
}

fn load_fixture() -> GoldenFixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/mask_response_size_phrases.json");
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn response_size_mask_matches_every_golden_case_twice() {
    let fixture = load_fixture();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "mask_response_size_phrases");
    assert_ne!(fixture.description.trim(), "");
    assert!(fixture.cases.len() >= 10);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in fixture.cases {
        let first = mask_response_size_phrases(&case.input);
        let second = mask_response_size_phrases(&case.input);
        assert_eq!(first.as_bytes(), second.as_bytes(), "{}", case.name);
        assert_eq!(first.as_bytes(), case.expected.as_bytes(), "{}", case.name);
    }
}
