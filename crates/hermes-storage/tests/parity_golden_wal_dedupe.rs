#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden detached-result dedupe, pruning, and quick-check checks.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_storage::StateStore;
use serde::Deserialize;
use serde_json::Value;

const UPSTREAM_SHA: &str = "f9a7fa48559b76f239242c4ec7c66d03a8612bd2";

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
    steps: Vec<ContractStep>,
    expected: Vec<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractStep {
    RecordDetachedResultOnce {
        result_key: String,
        #[serde(default)]
        session_id: Option<String>,
        payload_sha256: String,
        recorded_at: i64,
    },
    HasDetachedResult {
        result_key: String,
    },
    PruneDetachedResultsBefore {
        cutoff_unix_ts: i64,
    },
    QuickCheck {},
}

fn evaluate_step(store: &StateStore, step: &ContractStep) -> Value {
    match step {
        ContractStep::RecordDetachedResultOnce {
            result_key,
            session_id,
            payload_sha256,
            recorded_at,
        } => match store.record_detached_result_once(
            result_key,
            session_id.as_deref(),
            payload_sha256,
            *recorded_at,
        ) {
            Ok(inserted) => Value::Bool(inserted),
            Err(error) => Value::String(error.to_string()),
        },
        ContractStep::HasDetachedResult { result_key } => {
            match store.has_detached_result(result_key) {
                Ok(present) => Value::Bool(present),
                Err(error) => Value::String(error.to_string()),
            }
        }
        ContractStep::PruneDetachedResultsBefore { cutoff_unix_ts } => {
            match store.prune_detached_results_before(*cutoff_unix_ts) {
                Ok(removed) => Value::from(removed),
                Err(error) => Value::String(error.to_string()),
            }
        }
        ContractStep::QuickCheck {} => match store.quick_check() {
            Ok(healthy) => Value::Bool(healthy),
            Err(error) => Value::String(error.to_string()),
        },
    }
}

fn evaluate(case: &ContractCase) -> Value {
    let store = StateStore::open_in_memory().unwrap();
    let outputs: Vec<Value> = case
        .steps
        .iter()
        .map(|step| evaluate_step(&store, step))
        .collect();
    serde_json::to_value(outputs).unwrap()
}

#[test]
fn storage_wal_dedupe_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/storage_wal_dedupe_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "storage_wal_dedupe_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 10);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(&case.expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
