#![forbid(unsafe_code)]

//! Golden strict SemVer parsing, tag-prefix, and ordering checks.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::error::Error;

use hermes_ecosystem::updater::SemVer;
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "6f415df206dd20882f5a15e69e6466a049460d7b";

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
    mode: Mode,
    input: Option<String>,
    left: Option<String>,
    right: Option<String>,
    expected: Evaluation,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Parse,
    ParseTag,
    Compare,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    accepted: bool,
    canonical: Option<String>,
    ordering: Option<String>,
}

fn compare_ordering(left: &str, right: &str) -> Option<&'static str> {
    let left_version = SemVer::parse(left).ok()?;
    let right_version = SemVer::parse(right).ok()?;
    Some(match left_version.cmp(&right_version) {
        Ordering::Less => "less",
        Ordering::Equal => "equal",
        Ordering::Greater => "greater",
    })
}

fn evaluate(case: &ContractCase) -> Result<Evaluation, Box<dyn Error>> {
    match case.mode {
        Mode::Parse | Mode::ParseTag => {
            let input = case
                .input
                .as_deref()
                .ok_or("parse case is missing its input string")?;
            let parsed = if case.mode == Mode::Parse {
                SemVer::parse(input)
            } else {
                SemVer::parse_tag(input)
            };
            Ok(match parsed {
                Ok(version) => Evaluation {
                    accepted: true,
                    canonical: Some(version.to_string()),
                    ordering: None,
                },
                Err(_) => Evaluation {
                    accepted: false,
                    canonical: None,
                    ordering: None,
                },
            })
        }
        Mode::Compare => {
            let left = case.left.as_deref().ok_or("compare case is missing left")?;
            let right = case
                .right
                .as_deref()
                .ok_or("compare case is missing right")?;
            let ordering = compare_ordering(left, right);
            Ok(Evaluation {
                accepted: ordering.is_some(),
                canonical: None,
                ordering: ordering.map(str::to_owned),
            })
        }
    }
}

#[test]
fn updater_semver_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/updater_semver_contract.json"
    ))?;
    assert_eq!(fixture.family, "updater_semver_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 14);
    assert_ne!(fixture.cases.len(), 0);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected evaluation");
        match case.mode {
            Mode::Parse | Mode::ParseTag => {
                assert_eq!(first.canonical, case.expected.canonical, "{name} canonical");
                assert_eq!(first.ordering, None, "{name} parse ordering absent");
            }
            Mode::Compare => {
                assert_eq!(first.canonical, None, "{name} compare canonical absent");
                assert!(
                    matches!(
                        first.ordering.as_deref(),
                        Some("less" | "equal" | "greater")
                    ),
                    "{name} compare ordering value"
                );
            }
        }
    }
    Ok(())
}
