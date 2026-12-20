#![forbid(unsafe_code)]

//! Golden fail-closed outbound path-validation checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::{Path, PathBuf};

use hermes_security::{OutboundPathDenial, OutboundSafetyPolicy};
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "6f415df206dd20882f5a15e69e6466a049460d7b";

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
    path: String,
    expected: Expected,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    allowed: bool,
    denial: Option<String>,
}

#[derive(Debug, Serialize)]
struct Evaluation {
    allowed: bool,
    denial: Option<&'static str>,
}

fn evaluate(policy: &OutboundSafetyPolicy, path: &str) -> Evaluation {
    match policy.check_outbound_path(Path::new(path)) {
        Ok(_) => Evaluation {
            allowed: true,
            denial: None,
        },
        Err(denial) => Evaluation {
            allowed: false,
            denial: Some(denial_name(denial)),
        },
    }
}

fn denial_name(denial: OutboundPathDenial) -> &'static str {
    match denial {
        OutboundPathDenial::InvalidPath => "InvalidPath",
        OutboundPathDenial::BroadRoot => "BroadRoot",
        OutboundPathDenial::HomeCredentialDir => "HomeCredentialDir",
        OutboundPathDenial::CredentialFileName => "CredentialFileName",
        OutboundPathDenial::HermesCredentialStore => "HermesCredentialStore",
        OutboundPathDenial::BlockedDevicePath => "BlockedDevicePath",
        OutboundPathDenial::PseudoFilesystemWrite => "PseudoFilesystemWrite",
        OutboundPathDenial::NotRegularFile => "NotRegularFile",
        OutboundPathDenial::IoError => "IoError",
    }
}

#[test]
fn outbound_safety_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/outbound_safety_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "outbound_safety_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_ne!(fixture.homes, [] as [String; 0]);
    assert_ne!(fixture.hermes_roots, [] as [String; 0]);
    assert_eq!(fixture.cases.len(), 14);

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
        let first = evaluate(&policy, &case.path);
        let second = evaluate(&policy, &case.path);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected output");
        assert_eq!(first.allowed, case.expected.allowed, "{name} allowed");
        assert_eq!(
            first.denial,
            case.expected.denial.as_deref(),
            "{name} denial"
        );
    }
    Ok(())
}
