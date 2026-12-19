#![forbid(unsafe_code)]

//! Golden canonical tool alias and toolset name normalization checks.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_tools::{canonical_tool_name, canonical_toolset_name, is_tool_alias};
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "6f415df206dd20882f5a15e69e6466a049460d7b";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    mode: Mode,
    input: String,
    expected: Evaluation,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    ToolAlias,
    ToolsetName,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    canonical: String,
    is_alias: Option<bool>,
}

fn evaluate(case: &ContractCase) -> Evaluation {
    match case.mode {
        Mode::ToolAlias => Evaluation {
            canonical: canonical_tool_name(case.input.as_str()).to_owned(),
            is_alias: Some(is_tool_alias(case.input.as_str())),
        },
        Mode::ToolsetName => Evaluation {
            canonical: canonical_toolset_name(case.input.as_str()),
            is_alias: None,
        },
    }
}

#[test]
fn tool_registry_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/tool_registry_contract.json"
    ))?;
    assert_eq!(fixture.family, "tool_registry_contract");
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
        let first = evaluate(case);
        let second = evaluate(case);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected evaluation");
        match case.mode {
            Mode::ToolAlias => {
                assert_eq!(
                    first.canonical,
                    canonical_tool_name(case.input.as_str()),
                    "{name} canonical tool name"
                );
                assert_eq!(
                    first.is_alias,
                    Some(is_tool_alias(case.input.as_str())),
                    "{name} alias detection"
                );
            }
            Mode::ToolsetName => {
                assert_eq!(
                    first.canonical,
                    canonical_toolset_name(case.input.as_str()),
                    "{name} canonical toolset name"
                );
                assert_eq!(first.is_alias, None, "{name} toolset alias flag absent");
            }
        }
    }
    Ok(())
}
