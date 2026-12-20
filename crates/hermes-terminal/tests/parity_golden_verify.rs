#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden argv-only recipe, readiness URL, and Compose parsing checks.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

use hermes_terminal::verify::{
    ComposeServiceStatus, VerifyPhase, VerifyRecipe, parse_compose_ps_output,
    validate_readiness_url,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const UPSTREAM_SHA: &str = "2c772fda02709747d85929a7cde7559b9e8b3d20";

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
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractCase {
    VerifyRecipe {
        name: String,
        phase: RecipePhase,
        recipe_name: String,
        program: String,
        args: Vec<String>,
        timeout_ms: u64,
        expected: Value,
    },
    ReadinessUrl {
        name: String,
        input: String,
        expected: Value,
    },
    ComposePs {
        name: String,
        input: String,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        match self {
            Self::VerifyRecipe { name, expected, .. }
            | Self::ReadinessUrl { name, expected, .. }
            | Self::ComposePs { name, expected, .. } => (name, expected),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum RecipePhase {
    Lint,
    Test,
    Build,
    VerifyApp,
    ComposeProbe,
}

impl RecipePhase {
    const fn into_hermes(self) -> VerifyPhase {
        match self {
            Self::Lint => VerifyPhase::Lint,
            Self::Test => VerifyPhase::Test,
            Self::Build => VerifyPhase::Build,
            Self::VerifyApp => VerifyPhase::VerifyApp,
            Self::ComposeProbe => VerifyPhase::ComposeProbe,
        }
    }
}

#[derive(Serialize)]
struct RecipeOutput<'a> {
    phase: &'a str,
    name: &'a str,
    program: &'a str,
    args: &'a [String],
    timeout_ms: u64,
}

#[derive(Serialize)]
struct ComposeOutput<'a> {
    name: &'a str,
    service: &'a str,
    state: &'a str,
    health: Option<&'a str>,
    running: bool,
}

impl<'a> From<&'a ComposeServiceStatus> for ComposeOutput<'a> {
    fn from(status: &'a ComposeServiceStatus) -> Self {
        Self {
            name: &status.name,
            service: &status.service,
            state: &status.state,
            health: status.health.as_deref(),
            running: status.running,
        }
    }
}

fn evaluate_recipe(
    phase: RecipePhase,
    recipe_name: &str,
    program: &str,
    args: &[String],
    timeout_ms: u64,
) -> Value {
    match VerifyRecipe::new(
        phase.into_hermes(),
        recipe_name,
        program,
        args.to_vec(),
        Duration::from_millis(timeout_ms),
    ) {
        Ok(recipe) => serde_json::to_value(RecipeOutput {
            phase: recipe.phase.as_str(),
            name: &recipe.name,
            program: &recipe.program,
            args: &recipe.args,
            timeout_ms: u64::try_from(recipe.timeout.as_millis()).unwrap(),
        })
        .unwrap(),
        Err(error) => Value::String(error.to_string()),
    }
}

fn evaluate(case: &ContractCase) -> Value {
    match case {
        ContractCase::VerifyRecipe {
            phase,
            recipe_name,
            program,
            args,
            timeout_ms,
            ..
        } => evaluate_recipe(*phase, recipe_name, program, args, *timeout_ms),
        ContractCase::ReadinessUrl { input, .. } => match validate_readiness_url(input) {
            Ok(normalized) => Value::String(normalized),
            Err(error) => Value::String(error.to_string()),
        },
        ContractCase::ComposePs { input, .. } => match parse_compose_ps_output(input) {
            Ok(statuses) => {
                let output: Vec<ComposeOutput<'_>> =
                    statuses.iter().map(ComposeOutput::from).collect();
                serde_json::to_value(output).unwrap()
            }
            Err(error) => Value::String(error.to_string()),
        },
    }
}

#[test]
fn project_verify_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/project_verify_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "project_verify_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 24);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
