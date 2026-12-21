#![forbid(unsafe_code)]

//! Golden error-surface descriptor classification checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_agent::error_surface::{
    AuthErrorInput, build_auth_error_surface, build_error_surface_from_result,
};
use serde::Deserialize;
use serde_json::Value;

const UPSTREAM_SHA: &str = "e2b8af9c4b7e994c28311c5417098ab91c233942";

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
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    kind: String,
    #[serde(default)]
    result: Value,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    now_unix_secs: Option<f64>,
    #[serde(default)]
    status_code: Option<u16>,
    #[serde(default)]
    auth_error: Option<AuthErrorInput>,
    expected: Option<Value>,
}

fn evaluate(case: &ContractCase) -> Result<Option<Value>, Box<dyn Error>> {
    match case.kind.as_str() {
        "from_result" => Ok(build_error_surface_from_result(
            &case.result,
            &case.provider,
            &case.model,
        )),
        "auth_error" => {
            let error = case.auth_error.as_ref().ok_or_else(|| {
                format!("{}: auth_error case without an auth_error input", case.name)
            })?;
            let mut owned_error = error.clone();
            if owned_error.status_code.is_none() {
                owned_error.status_code = case.status_code;
            }
            Ok(Some(build_auth_error_surface(
                &owned_error,
                &case.provider,
                &case.model,
                case.now_unix_secs,
            )))
        }
        other => Err(format!("{}: unknown case kind {other}", case.name).into()),
    }
}

#[test]
fn error_surface_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/error_surface_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "error_surface_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 50);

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
        let first_wire = serde_json::to_string(&first)?;
        let second_wire = serde_json::to_string(&second)?;
        assert_eq!(first_wire, second_wire, "{name} repeated evaluation");
        assert_eq!(first, case.expected, "{name} expected surface");
    }
    Ok(())
}
