#![forbid(unsafe_code)]

//! Golden code-language parsing metadata and cloud sandbox config validation.
//!
//! `ModalTerminal::new` and `DaytonaTerminal::new` only inspect the literal
//! configuration they are given, so these cases perform no DNS resolution and
//! no network I/O.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_core::HermesError;
use hermes_sandbox::{CodeLanguage, DaytonaConfig, DaytonaTerminal, ModalConfig, ModalTerminal};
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
    input: Probe,
    expected: Vec<Outcome>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Probe {
    CodeLanguageFromStr { inputs: Vec<String> },
    CodeLanguageSerde { inputs: Vec<String> },
    ModalConfig { configs: Vec<ModalInput> },
    DaytonaConfig { configs: Vec<DaytonaInput> },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModalInput {
    api_base_url: String,
    workspace: String,
    app_name: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DaytonaInput {
    api_base_url: String,
    sandbox_id: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    interpreter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_extension: Option<String>,
}

fn accepted_outcome() -> Outcome {
    Outcome {
        accepted: true,
        value: None,
        interpreter: None,
        file_extension: None,
    }
}

fn denied_outcome(value: &str) -> Outcome {
    Outcome {
        accepted: false,
        value: Some(value.to_owned()),
        interpreter: None,
        file_extension: None,
    }
}

fn language_outcome(language: CodeLanguage) -> Outcome {
    Outcome {
        accepted: true,
        value: Some(language.slug().to_owned()),
        interpreter: Some(language.interpreter().to_owned()),
        file_extension: Some(language.file_extension().to_owned()),
    }
}

fn error_class(error: &HermesError) -> &'static str {
    match error {
        HermesError::Security(_) => "security",
        HermesError::Validation(_) => "validation",
        _ => "other",
    }
}

fn evaluate(case: &ContractCase) -> Vec<Outcome> {
    let name = case.name.as_str();
    let expected_count = case.expected.len();
    match &case.input {
        Probe::CodeLanguageFromStr { inputs } => {
            assert_eq!(
                expected_count,
                inputs.len(),
                "{name} from_str outcome count"
            );
            let mut outcomes = Vec::with_capacity(inputs.len());
            for input in inputs {
                outcomes.push(match input.parse::<CodeLanguage>() {
                    Ok(language) => language_outcome(language),
                    Err(_) => denied_outcome("from_str"),
                });
            }
            outcomes
        }
        Probe::CodeLanguageSerde { inputs } => {
            assert_eq!(expected_count, inputs.len(), "{name} serde outcome count");
            let mut outcomes = Vec::with_capacity(inputs.len());
            for input in inputs {
                let value = serde_json::Value::String(input.clone());
                outcomes.push(match serde_json::from_value::<CodeLanguage>(value) {
                    Ok(language) => language_outcome(language),
                    Err(_) => denied_outcome("serde"),
                });
            }
            outcomes
        }
        Probe::ModalConfig { configs } => {
            assert_eq!(expected_count, configs.len(), "{name} modal outcome count");
            let mut outcomes = Vec::with_capacity(configs.len());
            for config in configs {
                let terminal = ModalTerminal::new(ModalConfig::new(
                    config.api_base_url.clone(),
                    config.workspace.clone(),
                    config.app_name.clone(),
                ));
                outcomes.push(match terminal {
                    Ok(_) => accepted_outcome(),
                    Err(error) => denied_outcome(error_class(&error)),
                });
            }
            outcomes
        }
        Probe::DaytonaConfig { configs } => {
            assert_eq!(
                expected_count,
                configs.len(),
                "{name} daytona outcome count"
            );
            let mut outcomes = Vec::with_capacity(configs.len());
            for config in configs {
                let terminal = DaytonaTerminal::new(DaytonaConfig::new(
                    config.api_base_url.clone(),
                    config.sandbox_id.clone(),
                ));
                outcomes.push(match terminal {
                    Ok(_) => accepted_outcome(),
                    Err(error) => denied_outcome(error_class(&error)),
                });
            }
            outcomes
        }
    }
}

#[test]
fn sandbox_config_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/sandbox_config_contract.json"
    ))?;
    assert_eq!(fixture.family, "sandbox_config_contract");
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
        let first = evaluate(case);
        let second = evaluate(case);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected outcomes");
    }
    Ok(())
}
