#![forbid(unsafe_code)]

//! Golden browser URL policy scheme, credential, domain, and private-host checks.
//!
//! `BrowserUrlPolicy::validate_url` inspects only the literal URL, so these
//! cases perform no DNS resolution and no network I/O.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_browser::url_policy::BrowserUrlPolicy;
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "45b4acabd014fb2f57db0a4d14857d809522617e";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    input: Input,
    expected: Vec<Outcome>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    urls: Vec<String>,
    allowlist: Vec<String>,
    denylist: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    allowed: bool,
    normalized_url: Option<String>,
}

fn evaluate(case: &ContractCase) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let name = case.name.as_str();
    assert_eq!(
        case.expected.len(),
        case.input.urls.len(),
        "{name} outcome count"
    );
    let policy = build_policy(case)?;
    let mut outcomes = Vec::with_capacity(case.input.urls.len());
    for raw in &case.input.urls {
        outcomes.push(match policy.validate_url(raw) {
            Ok(url) => Outcome {
                allowed: true,
                normalized_url: Some(url.as_str().to_owned()),
            },
            Err(_) => Outcome {
                allowed: false,
                normalized_url: None,
            },
        });
    }
    Ok(outcomes)
}

fn build_policy(case: &ContractCase) -> Result<BrowserUrlPolicy, Box<dyn Error>> {
    let mut policy = BrowserUrlPolicy::new();
    if !case.input.allowlist.is_empty() {
        policy = policy.with_domain_allowlist(&case.input.allowlist)?;
    }
    if !case.input.denylist.is_empty() {
        policy = policy.with_domain_denylist(&case.input.denylist)?;
    }
    Ok(policy)
}

#[test]
fn browser_url_policy_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/browser_url_policy_contract.json"
    ))?;
    assert_eq!(fixture.family, "browser_url_policy_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 14);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        assert!(!case.expected.is_empty(), "{name} has expected outcomes");
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected outcomes");
    }
    Ok(())
}
