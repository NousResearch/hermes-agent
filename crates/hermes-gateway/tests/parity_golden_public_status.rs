#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden contract integration tests for public gateway status projection.

use std::collections::{BTreeSet, HashSet};
use std::error::Error;
use std::path::Path;

use hermes_gateway::public_status::{
    classify_exit_reason, classify_gateway_error, is_profile_platform_status_key,
    merge_profile_gateway_platforms, normalize_updated_at, project_gateway_platforms,
    project_public_platform_map, public_exit_reason, public_platform_entry,
    status_platform_key_allowed, strip_private_platform_entry_keys,
};
use serde::Deserialize;
use serde_json::{Map, Value};

const UPSTREAM_SHA: &str = "8849af4ecf7d595356b8fb1b1a1a670a8857d77c";
const FAMILY: &str = "public_status_contract";
const CASE_COUNT: usize = 48;

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    #[allow(dead_code)]
    derivation: String,
    family: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
struct ContractCase {
    name: String,
    kind: String,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    configured: Option<Vec<String>>,
    #[serde(default)]
    value: Value,
    #[serde(default)]
    gateway_platforms: Map<String, Value>,
    #[serde(default)]
    profile_platforms: Map<String, Value>,
    #[serde(default)]
    active: Option<String>,
    #[serde(default)]
    gateway_running: Option<bool>,
    #[serde(default)]
    gateway_state: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    raw: Option<String>,
    #[serde(default)]
    restart_requested: Option<bool>,
    #[serde(default)]
    now_unix_secs: Option<f64>,
    #[serde(default)]
    expected: Value,
}

fn configured_set(configured: Option<&[String]>) -> Option<HashSet<String>> {
    configured.map(|values| values.iter().cloned().collect())
}

fn json_string_option(value: Option<String>) -> Value {
    value.map_or(Value::Null, Value::String)
}

fn static_string_option(value: Option<&'static str>) -> Value {
    value.map_or(Value::Null, |text| Value::String(text.to_owned()))
}

fn evaluate(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    let configured = configured_set(case.configured.as_deref());
    let value = match case.kind.as_str() {
        "is_profile_platform_status_key" => {
            let key = case
                .key
                .as_deref()
                .ok_or_else(|| format!("{}: missing key", case.name))?;
            Value::Bool(is_profile_platform_status_key(key))
        }
        "status_platform_key_allowed" => {
            let key = case
                .key
                .as_deref()
                .ok_or_else(|| format!("{}: missing key", case.name))?;
            Value::Bool(status_platform_key_allowed(key, configured.as_ref()))
        }
        "strip_private_platform_entry_keys" => strip_private_platform_entry_keys(&case.value),
        "merge_profile_gateway_platforms" => {
            let active = case.active.as_deref().unwrap_or("default");
            Value::Object(merge_profile_gateway_platforms(
                &case.gateway_platforms,
                &case.profile_platforms,
                active,
            ))
        }
        "project_gateway_platforms" => Value::Object(project_gateway_platforms(
            &case.gateway_platforms,
            configured.as_ref(),
            case.gateway_running.unwrap_or(false),
            case.gateway_state.as_deref(),
        )),
        "project_public_platform_map" => Value::Object(project_public_platform_map(
            &case.gateway_platforms,
            configured.as_ref(),
            case.gateway_running.unwrap_or(false),
            case.gateway_state.as_deref(),
        )),
        "public_platform_entry" => Value::Object(public_platform_entry(&case.value)),
        "normalize_updated_at" => {
            json_string_option(normalize_updated_at(&case.value, case.now_unix_secs))
        }
        "classify_gateway_error" => Value::String(
            classify_gateway_error(case.raw.as_deref().or(case.reason.as_deref())).to_owned(),
        ),
        "classify_exit_reason" => static_string_option(classify_exit_reason(
            case.raw.as_deref().or(case.reason.as_deref()),
            case.state.as_deref(),
            case.restart_requested.unwrap_or(false),
        )),
        "public_exit_reason" => json_string_option(public_exit_reason(
            case.reason.as_deref(),
            case.state.as_deref(),
        )),
        other => return Err(format!("{}: unknown case kind {other}", case.name).into()),
    };
    Ok(value)
}

#[test]
fn public_status_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/public_status_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, FAMILY);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), CASE_COUNT);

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
        let expected_wire = serde_json::to_string(&case.expected)?;
        assert_eq!(first_wire, expected_wire, "{name} expected wire");
        assert_eq!(first, case.expected, "{name} expected value");
    }
    Ok(())
}
