#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden contract integration tests for gateway drain control.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_gateway::drain_control::{
    DrainMarkerState, evaluate_drain_marker, restart_wait_read, ws_method_refused_while_draining,
};
use serde::Deserialize;
use serde_json::{Value, json};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

const UPSTREAM_SHA: &str = "db230aed6d41b1bd3e48133980a7b491474c0bee";
const FAMILY: &str = "gateway_drain_control_contract";
const CASE_COUNT: usize = 55;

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
    method: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    draining: Option<bool>,
    #[serde(default)]
    running: Option<bool>,
    #[serde(default)]
    drain_reason: Option<String>,
    #[serde(default)]
    raw: Option<String>,
    #[serde(default)]
    current_epoch: Option<String>,
    #[serde(default)]
    now_iso: Option<String>,
    expected: Value,
}

fn evaluate(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "restart_wait_read" => {
            let method = case
                .method
                .as_deref()
                .ok_or_else(|| format!("{}: missing method", case.name))?;
            let draining = case
                .draining
                .ok_or_else(|| format!("{}: missing draining", case.name))?;
            let running = case
                .running
                .ok_or_else(|| format!("{}: missing running", case.name))?;
            Ok(Value::Bool(restart_wait_read(
                method,
                case.path.as_deref(),
                draining,
                running,
                case.drain_reason.as_deref(),
            )))
        }
        "ws_method_refused_while_draining" => {
            let method = case
                .method
                .as_deref()
                .ok_or_else(|| format!("{}: missing method", case.name))?;
            let draining = case
                .draining
                .ok_or_else(|| format!("{}: missing draining", case.name))?;
            Ok(Value::Bool(ws_method_refused_while_draining(
                draining, method,
            )))
        }
        "evaluate_drain_marker" => {
            let now_iso = case
                .now_iso
                .as_deref()
                .ok_or_else(|| format!("{}: missing now_iso", case.name))?;
            let now = OffsetDateTime::parse(now_iso, &Rfc3339)
                .map_err(|error| format!("{}: invalid now_iso: {error}", case.name))?;
            let current_epoch = case.current_epoch.as_deref().unwrap_or("");
            let state: DrainMarkerState =
                evaluate_drain_marker(case.raw.as_deref(), current_epoch, now);
            Ok(json!({
                "active": state.active,
                "suppress_notification": state.suppress_notification,
            }))
        }
        other => Err(format!("{}: unknown case kind {other}", case.name).into()),
    }
}

fn evaluate_suite(fixture: &GoldenFixture) -> Result<Vec<Value>, Box<dyn Error>> {
    let mut results = Vec::with_capacity(fixture.cases.len());
    for case in &fixture.cases {
        let actual = evaluate(case)?;
        let actual_wire = serde_json::to_string(&actual)?;
        let expected_wire = serde_json::to_string(&case.expected)?;
        assert_eq!(
            actual_wire, expected_wire,
            "{} expected byte-identical wire",
            case.name
        );
        assert_eq!(actual, case.expected, "{} expected value", case.name);
        results.push(actual);
    }
    Ok(results)
}

#[test]
fn gateway_drain_control_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_drain_control_contract.json");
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

    let first = evaluate_suite(&fixture)?;
    let second = evaluate_suite(&fixture)?;
    let first_wire = serde_json::to_string(&first)?;
    let second_wire = serde_json::to_string(&second)?;
    assert_eq!(first_wire, second_wire, "repeated suite evaluation");
    assert_eq!(first, second, "repeated suite values");
    Ok(())
}
