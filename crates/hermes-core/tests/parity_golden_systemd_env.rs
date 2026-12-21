#![forbid(unsafe_code)]

//! Golden systemd environment decoding and unset-application contracts.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::ErrorKind;
use std::path::Path;

use hermes_core::{
    MAX_SYSTEMD_ENV_BYTES, MAX_SYSTEMD_ENV_ENTRIES, apply_systemd_unset_environment,
    parse_systemd_manager_environment,
};
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "7911d1967194b2fa9bfb659c8576000d875231b2";
const FIXTURE_FAMILY: &str = "systemd_env_decode_contract";
const FIXTURE_DERIVATION: &str = "Derived from systemd quoting and unset-environment semantics exercised by upstream service checks.";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    kind: String,
    raw: String,
    #[serde(default)]
    initial: BTreeMap<String, String>,
    expected: Value,
    #[serde(default)]
    must_not_leak: Option<String>,
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/systemd_env_decode_contract.json");
    let bytes = std::fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_metadata(fixture: &Fixture) {
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, FIXTURE_FAMILY);
    assert_eq!(fixture.derivation, FIXTURE_DERIVATION);
    assert_eq!(
        fixture.upstream_paths,
        vec![
            "hermes_cli/gateway_runtime_service_identity.py".to_owned(),
            "tests/hermes_cli/gateway_migrate_backends_apply/test_gateway_service_environment.py"
                .to_owned(),
        ]
    );
    assert_ne!(fixture.description.trim(), "");
}

fn error_observation(error: impl std::fmt::Display) -> Value {
    json!({"status": "error", "message": error.to_string()})
}

fn evaluate_case(case: &Case) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "decode" => Ok(match parse_systemd_manager_environment(&case.raw) {
            Ok(environment) => json!({"status": "ok", "environment": environment}),
            Err(error) => error_observation(error),
        }),
        "unset" => {
            let mut environment = case.initial.clone();
            Ok(
                match apply_systemd_unset_environment(&mut environment, &case.raw) {
                    Ok(()) => json!({"status": "ok", "environment": environment}),
                    Err(error) => error_observation(error),
                },
            )
        }
        other => Err(invalid(format!(
            "unknown systemd environment case kind {other:?}"
        ))),
    }
}

#[test]
fn systemd_environment_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture);
    assert!(
        fixture.cases.len() >= 24,
        "systemd environment needs comprehensive golden coverage"
    );

    let mut names = BTreeSet::new();
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate systemd environment case name {}",
            case.name
        );
        let first = evaluate_case(case)?;
        let second = evaluate_case(case)?;
        assert_eq!(first, case.expected, "golden mismatch in {}", case.name);
        assert_eq!(second, case.expected, "second mismatch in {}", case.name);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "systemd environment case {} is not byte-stable",
            case.name
        );
        if let Some(secret) = &case.must_not_leak {
            assert!(
                !String::from_utf8_lossy(&first_bytes).contains(secret),
                "systemd environment case {} exposed its value",
                case.name
            );
        }
    }
    Ok(())
}

#[test]
fn systemd_environment_resource_limits_fail_closed() -> Result<(), Box<dyn Error>> {
    let oversized = "A".repeat(MAX_SYSTEMD_ENV_BYTES + 1);
    let error = parse_systemd_manager_environment(&oversized)
        .err()
        .ok_or_else(|| invalid("oversized manager environment was accepted"))?;
    assert_eq!(
        error.to_string(),
        "validation error: the manager environment exceeds the 262144 byte limit"
    );

    let mut environment = BTreeMap::from([("KEEP".to_owned(), "1".to_owned())]);
    let error = apply_systemd_unset_environment(&mut environment, &oversized)
        .err()
        .ok_or_else(|| invalid("oversized unset environment was accepted"))?;
    assert_eq!(
        error.to_string(),
        "validation error: the unset environment exceeds the 262144 byte limit"
    );
    assert_eq!(environment.len(), 1);
    assert_eq!(environment.get("KEEP").map(String::as_str), Some("1"));

    let too_many = "KEY=value\n".repeat(MAX_SYSTEMD_ENV_ENTRIES + 1);
    let error = parse_systemd_manager_environment(&too_many)
        .err()
        .ok_or_else(|| invalid("too many manager environment entries were accepted"))?;
    assert_eq!(
        error.to_string(),
        "validation error: the manager environment exceeds the 4096 entry limit"
    );

    let at_limit = "KEY=value\n".repeat(MAX_SYSTEMD_ENV_ENTRIES);
    let parsed = parse_systemd_manager_environment(&at_limit)?;
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed.get("KEY").map(String::as_str), Some("value"));

    let mut environment = BTreeMap::from([
        ("A".to_owned(), "2".to_owned()),
        ("KEEP".to_owned(), "1".to_owned()),
    ]);
    let before = environment.clone();
    let too_many_items = vec!["A"; MAX_SYSTEMD_ENV_ENTRIES + 1].join(" ");
    assert!(too_many_items.len() < MAX_SYSTEMD_ENV_BYTES);
    let error = apply_systemd_unset_environment(&mut environment, &too_many_items)
        .err()
        .ok_or_else(|| invalid("oversized unset environment entry list was accepted"))?;
    assert_eq!(
        error.to_string(),
        "validation error: the unset environment exceeds the 4096 entry limit"
    );
    assert_eq!(environment, before);
    Ok(())
}
