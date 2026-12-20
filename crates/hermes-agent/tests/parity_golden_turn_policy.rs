#![forbid(unsafe_code)]

//! Golden failed-turn retry guidance checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_agent::{failed_turn_notice, failed_turn_slice};
use hermes_core::{Message, ToolCall};
use serde::Deserialize;
use serde_json::json;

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
    messages: Vec<MessageSpec>,
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    slice_len: usize,
    notice: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
enum MessageSpec {
    System {
        content: String,
    },
    User {
        content: String,
        #[serde(default)]
        display_kind: Option<String>,
    },
    Assistant {
        content: String,
        #[serde(default)]
        tool_call_id: Option<String>,
    },
    Tool {
        content: String,
        tool_call_id: String,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct Evaluation {
    slice_len: usize,
    notice: &'static str,
}

fn message(spec: &MessageSpec) -> Message {
    match spec {
        MessageSpec::System { content } => Message::system(content.as_str()),
        MessageSpec::User {
            content,
            display_kind,
        } => {
            let mut message = Message::user(content.as_str());
            message.display_kind.clone_from(display_kind);
            message
        }
        MessageSpec::Assistant {
            content,
            tool_call_id,
        } => {
            let tool_calls = tool_call_id.as_ref().map_or_else(Vec::new, |id| {
                vec![ToolCall {
                    id: id.clone(),
                    name: "example".to_owned(),
                    arguments: json!({}),
                }]
            });
            Message::assistant(content.as_str(), None, tool_calls)
        }
        MessageSpec::Tool {
            content,
            tool_call_id,
        } => Message::tool_result(tool_call_id.as_str(), "example", content.as_str()),
    }
}

fn evaluate(case: &ContractCase) -> Evaluation {
    let messages: Vec<Message> = case.messages.iter().map(message).collect();
    let slice = failed_turn_slice(&messages, case.current_turn_user_idx, case.storage_offset);
    let notice = failed_turn_notice(&messages, case.current_turn_user_idx, case.storage_offset);
    Evaluation {
        slice_len: slice.len(),
        notice,
    }
}

#[test]
fn turn_policy_retry_guidance_contract_matches_every_golden_case_twice()
-> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/turn_policy_retry_guidance_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "turn_policy_retry_guidance_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 12);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case);
        let second = evaluate(case);
        assert_eq!(first, second, "{name}");
        assert_eq!(
            first.slice_len, case.expected.slice_len,
            "{name} slice length"
        );
        assert_eq!(first.notice, case.expected.notice, "{name} notice");
    }
    Ok(())
}
