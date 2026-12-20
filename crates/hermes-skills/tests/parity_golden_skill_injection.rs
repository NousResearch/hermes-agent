#![forbid(unsafe_code)]

//! Golden slash-skill invocation parsing checks.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_skills::parse_slash_skill;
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
    input: String,
    expected: Evaluation,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    matched: bool,
    skill_name: Option<String>,
    args: Option<String>,
}

fn evaluate(case: &ContractCase) -> Evaluation {
    match parse_slash_skill(case.input.as_str()) {
        Some((skill_name, args)) => Evaluation {
            matched: true,
            skill_name: Some(skill_name.to_owned()),
            args: Some(args.to_owned()),
        },
        None => Evaluation {
            matched: false,
            skill_name: None,
            args: None,
        },
    }
}

#[test]
fn skill_injection_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/skill_injection_contract.json"
    ))?;
    assert_eq!(fixture.family, "skill_injection_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 16);
    assert_ne!(fixture.cases.len(), 0);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case);
        let second = evaluate(case);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected evaluation");
        assert_eq!(
            first.matched, case.expected.matched,
            "{name} expected matched flag"
        );
        assert_eq!(
            first.skill_name, case.expected.skill_name,
            "{name} expected skill name"
        );
        assert_eq!(first.args, case.expected.args, "{name} expected args");
    }
    Ok(())
}
