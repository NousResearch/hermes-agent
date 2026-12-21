#![forbid(unsafe_code)]

//! Golden replay store-read projection and partial-batch recovery contracts.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use hermes_core::{
    MAX_BRIDGE_ARGS_BYTES, MAX_BRIDGE_JSON_DEPTH, MAX_BRIDGE_JSON_NODES, MAX_BRIDGED_CALLS,
    MAX_REPLAY_ID_BYTES, MAX_REPLAY_ID_SEGMENTS, MAX_REPLAY_TOOL_CALLS_PER_TURN, MAX_REPLAY_TURNS,
    RecoveryMessage, RecoveryToolCall, TOOL_CALL_NAME, normalize_tool_call_entries,
    project_partial_batches, project_store_read_batches, tool_may_have_side_effect,
    trailing_tool_run_has_receipt, without_projected_orphans,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const UPSTREAM_SHA: &str = "997291122501b5e6040065ddfd8f00417b9abc46";
const UPSTREAM_PATHS: [&str; 3] = [
    "session_rules/recovery.py",
    "session_rules/turns.py",
    "session_rules/tool_call_uids.py",
];
const FIXTURE_FAMILY: &str = "replay_store_read_projection_contract";
const FIXTURE_DERIVATION: &str = "Ported from 997291122501: side-effect policy, bridged call normalization, durable batch span merging, ownership matching, and store-read orphan notice projection in recovery.py, turns.py, and call UID helpers.";
const EXPECTED_CASES: usize = 40;
const EXPECTED_STORE_READ_CASES: usize = 14;
const EXPECTED_PARTIAL_ONLY_CASES: usize = 6;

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
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    args: Option<Value>,
    #[serde(default)]
    messages: Vec<RecoveryMessage>,
    #[serde(default)]
    include_empty: bool,
    expected: Value,
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/replay_store_read_projection_contract.json")
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let bytes = std::fs::read(fixture_path())?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_metadata(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    let expected_paths = UPSTREAM_PATHS
        .iter()
        .copied()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    assert_eq!(fixture.upstream_paths, expected_paths);
    assert_eq!(fixture.derivation, FIXTURE_DERIVATION);
    let derivation_length = fixture.derivation.chars().count();
    assert!((10..=240).contains(&derivation_length));
    assert_eq!(fixture.family, FIXTURE_FAMILY);
    let path = fixture_path();
    let file_stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or_else(|| invalid("parity fixture path has no UTF-8 file stem"))?;
    assert_eq!(fixture.family, file_stem);
    assert_ne!(fixture.description.trim(), "");
    Ok(())
}

fn evaluate_case(case: &Case) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "tool_may_have_side_effect" => {
            let tool_name = case
                .tool_name
                .as_deref()
                .ok_or_else(|| invalid(format!("case {} has no tool_name", case.name)))?;
            Ok(json!(tool_may_have_side_effect(tool_name)))
        }
        "normalize_tool_call_entries" => {
            let args = case
                .args
                .as_ref()
                .ok_or_else(|| invalid(format!("case {} has no args", case.name)))?;
            let entries = normalize_tool_call_entries(args).map_err(invalid)?;
            Ok(serde_json::to_value(entries)?)
        }
        "trailing_tool_run_has_receipt" => Ok(json!(trailing_tool_run_has_receipt(&case.messages))),
        "without_projected_orphans" => Ok(serde_json::to_value(without_projected_orphans(
            &case.messages,
        ))?),
        "project_batches" => {
            let (messages, repairs) = project_partial_batches(&case.messages, case.include_empty)?;
            Ok(json!({"messages": messages, "repairs": repairs}))
        }
        "project_store_read_batches" => {
            let (messages, repairs) = project_store_read_batches(&case.messages)?;
            Ok(json!({"messages": messages, "repairs": repairs}))
        }
        other => Err(invalid(format!(
            "unknown replay recovery case kind {other:?}"
        ))),
    }
}

#[test]
fn replay_recovery_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture)?;
    assert_eq!(fixture.cases.len(), EXPECTED_CASES);

    let mut names = BTreeSet::new();
    let mut kind_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut store_read_cases = 0;
    let mut partial_only_cases = 0;
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate replay recovery case name {}",
            case.name
        );
        *kind_counts.entry(case.kind.as_str()).or_default() += 1;
        if case.kind == "project_batches" {
            if case.include_empty {
                store_read_cases += 1;
            } else {
                partial_only_cases += 1;
            }
        }

        let first = evaluate_case(case)?;
        let second = evaluate_case(case)?;
        assert_eq!(first, case.expected, "golden mismatch in {}", case.name);
        assert_eq!(second, case.expected, "second mismatch in {}", case.name);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "replay recovery case {} is not byte-stable",
            case.name
        );
    }

    assert_eq!(names.len(), EXPECTED_CASES);
    assert_eq!(kind_counts.len(), 5);
    assert_eq!(kind_counts.get("tool_may_have_side_effect"), Some(&8));
    assert_eq!(kind_counts.get("normalize_tool_call_entries"), Some(&8));
    assert_eq!(kind_counts.get("trailing_tool_run_has_receipt"), Some(&2));
    assert_eq!(kind_counts.get("without_projected_orphans"), Some(&2));
    assert_eq!(kind_counts.get("project_batches"), Some(&20));
    let total_cases: usize = kind_counts.values().copied().sum();
    assert_eq!(total_cases, EXPECTED_CASES);
    assert_eq!(store_read_cases, EXPECTED_STORE_READ_CASES);
    assert_eq!(partial_only_cases, EXPECTED_PARTIAL_ONLY_CASES);
    Ok(())
}

#[test]
fn store_read_projection_matches_partial_projection_with_empty_batches()
-> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    for case in fixture
        .cases
        .iter()
        .filter(|case| case.kind == "project_batches")
    {
        let (store_messages, store_repairs) = project_store_read_batches(&case.messages)?;
        let (partial_messages, partial_repairs) = project_partial_batches(&case.messages, true)?;
        assert_eq!(store_messages, partial_messages, "{}", case.name);
        assert_eq!(store_repairs, partial_repairs, "{}", case.name);
    }
    Ok(())
}

fn empty_call() -> RecoveryToolCall {
    RecoveryToolCall {
        id: None,
        call_id: None,
        response_item_id: None,
        name: None,
        arguments: None,
    }
}

fn write_call(call_id: &str) -> RecoveryToolCall {
    RecoveryToolCall {
        call_id: Some(call_id.to_owned()),
        name: Some("write_file".to_owned()),
        arguments: Some(json!({})),
        ..empty_call()
    }
}

fn durable_assistant(tool_calls: Vec<RecoveryToolCall>) -> RecoveryMessage {
    RecoveryMessage {
        role: "assistant".to_owned(),
        db_persisted: true,
        tool_calls,
        ..RecoveryMessage::default()
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn replay_recovery_resource_limits_fail_closed() -> Result<(), Box<dyn Error>> {
    let at_turn_limit = vec![RecoveryMessage::default(); MAX_REPLAY_TURNS];
    let (messages, repairs) = project_partial_batches(&at_turn_limit, true)?;
    assert_eq!(messages.len(), MAX_REPLAY_TURNS);
    assert_eq!(repairs, 0);
    let over_turn_limit = vec![RecoveryMessage::default(); MAX_REPLAY_TURNS + 1];
    assert!(project_partial_batches(&over_turn_limit, true).is_err());

    let at_tool_limit = durable_assistant(vec![empty_call(); MAX_REPLAY_TOOL_CALLS_PER_TURN]);
    let (messages, repairs) = project_store_read_batches(&[at_tool_limit])?;
    assert_eq!(messages.len(), 1);
    assert_eq!(repairs, 0);
    let over_tool_limit = durable_assistant(vec![empty_call(); MAX_REPLAY_TOOL_CALLS_PER_TURN + 1]);
    assert!(project_store_read_batches(&[over_tool_limit]).is_err());
    let half_of_tool_limit = MAX_REPLAY_TOOL_CALLS_PER_TURN / 2 + 1;
    let union_over_limit = [
        durable_assistant(vec![empty_call(); half_of_tool_limit]),
        durable_assistant(vec![empty_call(); half_of_tool_limit]),
    ];
    assert!(project_partial_batches(&union_over_limit, true).is_err());

    let oversized_id = "a".repeat(MAX_REPLAY_ID_BYTES + 1);
    let oversized_call = durable_assistant(vec![write_call(&oversized_id)]);
    assert!(project_store_read_batches(&[oversized_call]).is_err());
    let oversized_result = RecoveryMessage {
        role: "tool".to_owned(),
        tool_call_id: Some(oversized_id),
        ..RecoveryMessage::default()
    };
    assert!(project_partial_batches(&[oversized_result], true).is_err());

    let over_segment_id = (0..=MAX_REPLAY_ID_SEGMENTS)
        .map(|index| format!("segment-{index}"))
        .collect::<Vec<_>>()
        .join("|");
    let over_segment_call = durable_assistant(vec![write_call(&over_segment_id)]);
    assert!(project_store_read_batches(&[over_segment_call]).is_err());

    let entry = json!({"name": "write_file", "arguments": {}});
    let over_bridged_calls = json!({
        "calls": vec![entry.clone(); MAX_BRIDGED_CALLS + 1],
    });
    assert!(normalize_tool_call_entries(&over_bridged_calls).is_err());
    let at_bridged_calls = json!({
        "calls": vec![entry; MAX_BRIDGED_CALLS],
    });
    let normalized = normalize_tool_call_entries(&at_bridged_calls).map_err(invalid)?;
    assert_eq!(normalized.len(), MAX_BRIDGED_CALLS);

    let empty_arguments = json!({"blob": ""});
    let empty_bytes = serde_json::to_vec(&empty_arguments)?;
    let exact_payload = "a".repeat(MAX_BRIDGE_ARGS_BYTES - empty_bytes.len());
    let exact_arguments = json!({"blob": exact_payload});
    let exact_bytes = serde_json::to_vec(&exact_arguments)?;
    assert_eq!(exact_bytes.len(), MAX_BRIDGE_ARGS_BYTES);
    let exact_bridge = json!({
        "calls": [{"name": "write_file", "arguments": exact_arguments}],
    });
    let normalized = normalize_tool_call_entries(&exact_bridge).map_err(invalid)?;
    assert_eq!(normalized.len(), 1);
    let oversized_payload = "a".repeat(MAX_BRIDGE_ARGS_BYTES - empty_bytes.len() + 1);
    let oversized_bridge = json!({
        "calls": [{"name": "write_file", "arguments": {"blob": oversized_payload}}],
    });
    assert!(normalize_tool_call_entries(&oversized_bridge).is_err());

    let bridge_call = RecoveryToolCall {
        call_id: Some("call-bridge".to_owned()),
        name: Some(TOOL_CALL_NAME.to_owned()),
        arguments: Some(over_bridged_calls),
        ..empty_call()
    };
    assert!(project_store_read_batches(&[durable_assistant(vec![bridge_call])]).is_err());
    let oversized_bridge_call = RecoveryToolCall {
        call_id: Some("call-bridge".to_owned()),
        name: Some(TOOL_CALL_NAME.to_owned()),
        arguments: Some(oversized_bridge),
        ..empty_call()
    };
    assert!(project_store_read_batches(&[durable_assistant(vec![oversized_bridge_call])]).is_err());

    let mut deep_arguments = json!({"leaf": true});
    for _ in 0..=MAX_BRIDGE_JSON_DEPTH {
        deep_arguments = json!([deep_arguments]);
    }
    let deep_bridge = json!({
        "calls": [{"name": "write_file", "arguments": deep_arguments}],
    });
    assert!(normalize_tool_call_entries(&deep_bridge).is_err());
    let deep_value_call = RecoveryToolCall {
        call_id: Some("call-deep".to_owned()),
        name: Some(TOOL_CALL_NAME.to_owned()),
        arguments: Some(deep_bridge.clone()),
        ..empty_call()
    };
    assert!(project_store_read_batches(&[durable_assistant(vec![deep_value_call])]).is_err());

    let mut dense_arguments = Map::new();
    for index in 0..MAX_BRIDGE_JSON_NODES {
        dense_arguments.insert(format!("k{index:04}"), Value::Null);
    }
    let dense_bridge = json!({
        "calls": [{"name": "write_file", "arguments": Value::Object(dense_arguments)}],
    });
    assert!(normalize_tool_call_entries(&dense_bridge).is_err());

    let oversized_value = json!({
        "calls": [{
            "name": "write_file",
            "arguments": {"blob": "a".repeat(MAX_BRIDGE_ARGS_BYTES + 1)},
        }],
    });
    assert!(normalize_tool_call_entries(&oversized_value).is_err());
    let oversized_value_call = RecoveryToolCall {
        call_id: Some("call-bytes".to_owned()),
        name: Some(TOOL_CALL_NAME.to_owned()),
        arguments: Some(oversized_value),
        ..empty_call()
    };
    assert!(project_store_read_batches(&[durable_assistant(vec![oversized_value_call])]).is_err());
    Ok(())
}
