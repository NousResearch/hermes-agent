#![forbid(unsafe_code)]

//! Golden checks for the canonical upstream configuration key contract.

use std::collections::BTreeSet;
use std::error::Error;
use std::io::ErrorKind;
use std::path::Path;

use hermes_core::{
    ConfigKeyClassification, HermesConfig, UPSTREAM_CONFIG_KEYS, is_known_upstream_config_key,
    parse_and_classify_config_keys,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const UPSTREAM_SHA: &str = "d1cde52d3c10b38d0adb2d58ac1810fb9435ee42";
const FIXTURE_FAMILY: &str = "config_keys_contract";
const FIXTURE_DERIVATION: &str =
    "Derived from upstream default configuration schema keys and nested dotted paths.";

#[derive(Debug, Deserialize)]
struct Fixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    upstream_config_keys: Vec<String>,
    upstream_defaults: Value,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    kind: String,
    #[serde(default)]
    yaml: Option<String>,
    #[serde(default)]
    expected: Option<Value>,
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/config_keys_contract.json");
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
            "hermes_cli/config.py".to_owned(),
            "hermes_cli/config_defaults.py".to_owned(),
        ]
    );
    assert_ne!(fixture.description.trim(), "");
}

fn upstream_default_yaml(fixture: &Fixture) -> Result<String, Box<dyn Error>> {
    Ok(serde_yaml_ng::to_string(&fixture.upstream_defaults)?)
}

fn parse_upstream_defaults(fixture: &Fixture) -> Result<HermesConfig, Box<dyn Error>> {
    let yaml = upstream_default_yaml(fixture)?;
    let config: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
    config.validate()?;
    Ok(config)
}

fn evaluate_case(fixture: &Fixture, case: &Case) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "registry" => {
            let expected: Vec<&str> = fixture
                .upstream_config_keys
                .iter()
                .map(String::as_str)
                .collect();
            let actual: Vec<&str> = UPSTREAM_CONFIG_KEYS.iter().copied().collect();
            assert_eq!(actual, expected);
            assert_eq!(actual.len(), fixture.upstream_config_keys.len());
            for key in &fixture.upstream_config_keys {
                assert!(
                    is_known_upstream_config_key(key),
                    "fixture key {key:?} must be known to the registry"
                );
            }
            Ok(json!({
                "count": actual.len(),
                "keys": actual,
            }))
        }
        "upstream_defaults" => {
            let config = parse_upstream_defaults(fixture)?;
            Ok(serde_json::to_value(config)?)
        }
        "roundtrip" => {
            let config = parse_upstream_defaults(fixture)?;
            let yaml = serde_yaml_ng::to_string(&config)?;
            let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(&yaml)?;
            let serialized = serde_json::to_value(document)?;
            assert_eq!(serialized["auxiliary"]["transient_retries"], json!(2));
            assert_eq!(serialized["auxiliary"]["stream_only_base_urls"], json!([]));
            let reparsed: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
            assert_eq!(config, reparsed);
            assert_eq!(
                reparsed.get_dot_path("auxiliary.transient_retries")?,
                json!(2)
            );
            assert_eq!(
                reparsed.get_dot_path("auxiliary.stream_only_base_urls")?,
                json!([])
            );
            Ok(serde_json::to_value(reparsed)?)
        }
        "classification" => {
            let raw = case
                .yaml
                .as_deref()
                .ok_or_else(|| invalid("classification case requires a YAML string"))?;
            let actual = parse_and_classify_config_keys(raw)?;
            let expected_value = case
                .expected
                .clone()
                .ok_or_else(|| invalid("classification case requires expected values"))?;
            let expected: Vec<ConfigKeyClassification> = serde_json::from_value(expected_value)?;
            assert_eq!(actual, expected);
            Ok(serde_json::to_value(actual)?)
        }
        "defaults" => {
            let config = parse_upstream_defaults(fixture)?;
            let expected = case
                .expected
                .as_ref()
                .and_then(Value::as_object)
                .ok_or_else(|| invalid("defaults case requires an expected object"))?;
            let mut object = Map::new();
            for key in expected.keys() {
                object.insert(key.clone(), config.get_dot_path(key)?);
            }
            let actual = Value::Object(object);
            assert_eq!(actual, Value::Object(expected.clone()));
            Ok(actual)
        }
        other => Err(invalid(format!("unknown config key case kind {other:?}"))),
    }
}

#[test]
fn config_keys_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture);
    assert_ne!(fixture.upstream_config_keys.len(), 0);
    assert!(
        fixture
            .upstream_config_keys
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
    assert_eq!(
        fixture.upstream_config_keys.len(),
        fixture
            .upstream_config_keys
            .iter()
            .collect::<BTreeSet<_>>()
            .len()
    );

    let mut names = BTreeSet::new();
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate config key case name {}",
            case.name
        );
        let first = evaluate_case(&fixture, case)?;
        let second = evaluate_case(&fixture, case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "config key case {} is not byte-stable",
            case.name
        );
    }
    assert!(names.len() >= 5);
    Ok(())
}
