#![forbid(unsafe_code)]

//! Golden replay tool-call identity reconciliation contracts.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::ErrorKind;
use std::path::Path;

use hermes_core::{
    MAX_REPLAY_ID_BYTES, MAX_REPLAY_ID_SEGMENTS, MAX_REPLAY_TOOL_CALLS_PER_TURN, MAX_REPLAY_TURNS,
    ReplayMessage, ReplayToolCall, coalesce_tool_call_id, is_provisional_finish_reason,
    reconcile_chat_tool_ids, tool_call_id_variants, tool_result_id_variants, unique_variant_map,
};
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "997291122501b5e6040065ddfd8f00417b9abc46";
const UPSTREAM_PATHS: [&str; 3] = [
    "session_rules/turns.py",
    "session_rules/recovery.py",
    "agent/transports/chat_completions.py",
];
const FIXTURE_FAMILY: &str = "replay_tool_call_reconciliation_contract";
const FIXTURE_DERIVATION: &str = "Ported from 997291122501: provisional finish reasons and unique variant mapping in recovery.py, call identifier variant expansion and coalescing in turns.py, and chat completion identifier reconciliation in chat_completions.py.";
const EXPECTED_CASES: usize = 44;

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
    reason: Option<String>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    response_item_id: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    pairs: Vec<VariantPair>,
    #[serde(default)]
    mistral_tool_ids: bool,
    #[serde(default)]
    messages: Vec<WireMessage>,
    expected: Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VariantPair {
    variants: Vec<String>,
    target_id: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
enum WireMessage {
    Assistant {
        orig_tool_calls: Vec<ReplayToolCall>,
        cur_tool_calls: Vec<ReplayToolCall>,
    },
    Tool {
        orig_tool_call_id: Option<String>,
        cur_tool_call_id: Option<String>,
    },
    User,
    Other,
}

impl WireMessage {
    fn to_replay(&self) -> ReplayMessage {
        match self {
            Self::Assistant {
                orig_tool_calls,
                cur_tool_calls,
            } => ReplayMessage::Assistant {
                orig_tool_calls: orig_tool_calls.clone(),
                cur_tool_calls: cur_tool_calls.clone(),
            },
            Self::Tool {
                orig_tool_call_id,
                cur_tool_call_id,
            } => ReplayMessage::Tool {
                orig_tool_call_id: orig_tool_call_id.clone(),
                cur_tool_call_id: cur_tool_call_id.clone(),
            },
            Self::User | Self::Other => ReplayMessage::Other,
        }
    }
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/replay_tool_call_reconciliation_contract.json");
    let bytes = std::fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_metadata(fixture: &Fixture) {
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    let expected_paths = vec![
        UPSTREAM_PATHS[0].to_owned(),
        UPSTREAM_PATHS[1].to_owned(),
        UPSTREAM_PATHS[2].to_owned(),
    ];
    assert_eq!(fixture.upstream_paths, expected_paths);
    assert_eq!(fixture.derivation, FIXTURE_DERIVATION);
    assert_eq!(fixture.family, FIXTURE_FAMILY);
    assert_ne!(fixture.description.trim(), "");
}

fn evaluate_case(case: &Case) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "provisional_finish_reason" => {
            Ok(json!(is_provisional_finish_reason(case.reason.as_deref())))
        }
        "coalesce_tool_call_id" => Ok(json!(coalesce_tool_call_id(
            case.call_id.as_deref(),
            case.id.as_deref(),
        )?)),
        "tool_call_id_variants" => Ok(json!(tool_call_id_variants(
            case.call_id.as_deref(),
            case.id.as_deref(),
            case.response_item_id.as_deref(),
        )?)),
        "tool_result_id_variants" => Ok(json!(tool_result_id_variants(
            case.tool_call_id.as_deref()
        )?)),
        "unique_variant_map" => {
            let pairs: Vec<(BTreeSet<String>, String)> = case
                .pairs
                .iter()
                .map(|pair| {
                    (
                        pair.variants.iter().cloned().collect(),
                        pair.target_id.clone(),
                    )
                })
                .collect();
            Ok(json!(unique_variant_map(&pairs)))
        }
        "reconcile_chat_tool_ids" => {
            let messages = case
                .messages
                .iter()
                .map(WireMessage::to_replay)
                .collect::<Vec<_>>();
            Ok(json!(reconcile_chat_tool_ids(
                &messages,
                case.mistral_tool_ids,
            )?))
        }
        other => Err(invalid(format!(
            "unknown replay identifier case kind {other:?}"
        ))),
    }
}

#[test]
fn replay_ids_match_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture);
    assert_eq!(fixture.cases.len(), EXPECTED_CASES);

    let mut names = BTreeSet::new();
    let mut kind_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate replay identifier case name {}",
            case.name
        );
        *kind_counts.entry(case.kind.as_str()).or_default() += 1;

        let first = evaluate_case(case)?;
        let second = evaluate_case(case)?;
        assert_eq!(first, case.expected, "golden mismatch in {}", case.name);
        assert_eq!(second, case.expected, "second mismatch in {}", case.name);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "replay identifier case {} is not byte-stable",
            case.name
        );
    }

    assert_eq!(names.len(), EXPECTED_CASES);
    assert_eq!(kind_counts.len(), 6);
    assert_eq!(kind_counts.get("provisional_finish_reason"), Some(&6));
    assert_eq!(kind_counts.get("coalesce_tool_call_id"), Some(&8));
    assert_eq!(kind_counts.get("unique_variant_map"), Some(&6));
    assert_eq!(kind_counts.get("reconcile_chat_tool_ids"), Some(&14));
    assert_eq!(kind_counts.get("tool_call_id_variants"), Some(&6));
    assert_eq!(kind_counts.get("tool_result_id_variants"), Some(&4));
    assert_eq!(kind_counts.values().copied().sum::<usize>(), EXPECTED_CASES);
    Ok(())
}

fn empty_tool_call() -> ReplayToolCall {
    ReplayToolCall {
        call_id: None,
        id: None,
        response_item_id: None,
    }
}

fn empty_tool_calls(count: usize) -> Vec<ReplayToolCall> {
    vec![empty_tool_call(); count]
}

fn assistant_tool_turn(count: usize) -> ReplayMessage {
    ReplayMessage::Assistant {
        orig_tool_calls: empty_tool_calls(count),
        cur_tool_calls: empty_tool_calls(count),
    }
}

#[test]
fn replay_resource_limits_fail_closed() -> Result<(), Box<dyn Error>> {
    let at_limit = "A".repeat(MAX_REPLAY_ID_BYTES);
    let variants = tool_call_id_variants(Some(&at_limit), None, None)?;
    assert_eq!(variants.len(), 1);
    assert!(variants.contains(at_limit.as_str()));
    assert_eq!(coalesce_tool_call_id(Some(&at_limit), None)?, at_limit);

    let oversized = "A".repeat(MAX_REPLAY_ID_BYTES + 1);
    assert!(tool_call_id_variants(Some(&oversized), None, None).is_err());
    assert!(tool_call_id_variants(Some("call-a"), Some(&oversized), None).is_err());
    assert!(tool_call_id_variants(None, None, Some(&oversized)).is_err());
    assert!(tool_result_id_variants(Some(&oversized)).is_err());
    assert!(coalesce_tool_call_id(Some(&oversized), None).is_err());
    assert!(coalesce_tool_call_id(None, Some(&oversized)).is_err());

    let at_segment_limit = (0..MAX_REPLAY_ID_SEGMENTS)
        .map(|index| format!("segment-{index}"))
        .collect::<Vec<_>>()
        .join("|");
    let variants = tool_call_id_variants(Some(&at_segment_limit), None, None)?;
    assert_eq!(variants.len(), MAX_REPLAY_ID_SEGMENTS + 1);
    assert!(variants.contains(at_segment_limit.as_str()));
    assert_eq!(tool_result_id_variants(Some(&at_segment_limit))?, variants);
    let at_segment_limit_assistant = ReplayMessage::Assistant {
        orig_tool_calls: vec![ReplayToolCall {
            call_id: None,
            id: None,
            response_item_id: Some(at_segment_limit.clone()),
        }],
        cur_tool_calls: vec![ReplayToolCall {
            call_id: None,
            id: Some("call-target".to_owned()),
            response_item_id: None,
        }],
    };
    assert_eq!(
        reconcile_chat_tool_ids(&[at_segment_limit_assistant], false)?,
        vec![None]
    );

    let over_segment_limit = (0..=MAX_REPLAY_ID_SEGMENTS)
        .map(|index| format!("segment-{index}"))
        .collect::<Vec<_>>()
        .join("|");
    assert!(tool_call_id_variants(Some(&over_segment_limit), None, None).is_err());
    assert!(tool_result_id_variants(Some(&over_segment_limit)).is_err());
    let over_segment_limit_assistant = ReplayMessage::Assistant {
        orig_tool_calls: vec![ReplayToolCall {
            call_id: None,
            id: None,
            response_item_id: Some(over_segment_limit),
        }],
        cur_tool_calls: vec![ReplayToolCall {
            call_id: None,
            id: Some("call-target".to_owned()),
            response_item_id: None,
        }],
    };
    assert!(reconcile_chat_tool_ids(&[over_segment_limit_assistant], false).is_err());

    let oversized_assistant = ReplayMessage::Assistant {
        orig_tool_calls: vec![ReplayToolCall {
            call_id: None,
            id: None,
            response_item_id: Some(oversized.clone()),
        }],
        cur_tool_calls: vec![empty_tool_call()],
    };
    assert!(reconcile_chat_tool_ids(&[oversized_assistant], false).is_err());
    let oversized_tool = ReplayMessage::Tool {
        orig_tool_call_id: Some(oversized.clone()),
        cur_tool_call_id: None,
    };
    assert!(reconcile_chat_tool_ids(&[oversized_tool], false).is_err());
    let oversized_current_tool = ReplayMessage::Tool {
        orig_tool_call_id: Some("call-a".to_owned()),
        cur_tool_call_id: Some(oversized),
    };
    assert!(reconcile_chat_tool_ids(&[oversized_current_tool], false).is_err());

    let at_turn_limit = vec![ReplayMessage::Other; MAX_REPLAY_TURNS];
    let reconciled = reconcile_chat_tool_ids(&at_turn_limit, false)?;
    assert_eq!(reconciled.len(), MAX_REPLAY_TURNS);
    let over_turn_limit = vec![ReplayMessage::Other; MAX_REPLAY_TURNS + 1];
    assert!(reconcile_chat_tool_ids(&over_turn_limit, false).is_err());

    let at_tool_limit = assistant_tool_turn(MAX_REPLAY_TOOL_CALLS_PER_TURN);
    let reconciled = reconcile_chat_tool_ids(&[at_tool_limit], false)?;
    assert_eq!(reconciled.len(), 1);
    let over_orig = assistant_tool_turn(MAX_REPLAY_TOOL_CALLS_PER_TURN + 1);
    assert!(reconcile_chat_tool_ids(&[over_orig], false).is_err());
    let over_cur = ReplayMessage::Assistant {
        orig_tool_calls: empty_tool_calls(MAX_REPLAY_TOOL_CALLS_PER_TURN),
        cur_tool_calls: empty_tool_calls(MAX_REPLAY_TOOL_CALLS_PER_TURN + 1),
    };
    assert!(reconcile_chat_tool_ids(&[over_cur], false).is_err());
    Ok(())
}
