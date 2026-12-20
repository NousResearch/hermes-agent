#![forbid(unsafe_code)]

//! Golden per-result and aggregate tool-result pruning checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_agent::{PruneReport, prune_tool_results_to_budget};
use hermes_core::{Message, Role};
use serde::Deserialize;

const UPSTREAM_SHA: &str = "89d051cef4283d8006fb52186e751282c05f9d42";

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
    keep_recent_messages: usize,
    max_tool_result_bytes: usize,
    max_total_tool_bytes: usize,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    messages: Vec<MessageSpec>,
    pruned_count: usize,
    bytes_saved: usize,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case", deny_unknown_fields)]
enum MessageSpec {
    System {
        content: String,
    },
    User {
        content: String,
    },
    Assistant {
        content: String,
    },
    Tool {
        content: String,
        tool_call_id: String,
        name: String,
    },
}

#[derive(Debug, PartialEq, Eq)]
struct MessageValue {
    role: Role,
    content: String,
    tool_call_id: Option<String>,
    name: Option<String>,
}

fn message(spec: &MessageSpec) -> Message {
    let mut message = match spec {
        MessageSpec::System { content } => Message::system(content.as_str()),
        MessageSpec::User { content } => Message::user(content.as_str()),
        MessageSpec::Assistant { content } => {
            Message::assistant(content.as_str(), None, Vec::new())
        }
        MessageSpec::Tool {
            content,
            tool_call_id,
            name,
        } => Message::tool_result(tool_call_id.as_str(), name.as_str(), content.as_str()),
    };
    message.created_at = time::OffsetDateTime::UNIX_EPOCH;
    message
}

fn message_value(message: &Message) -> MessageValue {
    MessageValue {
        role: message.role,
        content: message.content.clone(),
        tool_call_id: message.tool_call_id.clone(),
        name: message.name.clone(),
    }
}

fn expected_messages(specs: &[MessageSpec]) -> Vec<MessageValue> {
    let messages: Vec<Message> = specs.iter().map(message).collect();
    messages.iter().map(message_value).collect()
}

fn evaluate(case: &ContractCase) -> Result<PruneReport, Box<dyn Error>> {
    let messages: Vec<Message> = case.messages.iter().map(message).collect();
    Ok(prune_tool_results_to_budget(
        &messages,
        case.keep_recent_messages,
        case.max_tool_result_bytes,
        case.max_total_tool_bytes,
        None,
    )?)
}

#[test]
fn tool_result_budget_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/tool_result_budget_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "tool_result_budget_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 8);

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
        assert_eq!(first, second, "{name}");
        assert_eq!(
            first.messages.iter().map(message_value).collect::<Vec<_>>(),
            expected_messages(&case.expected.messages),
            "{name} messages"
        );
        assert_eq!(
            first.pruned_count, case.expected.pruned_count,
            "{name} pruned count"
        );
        assert_eq!(
            first.bytes_saved, case.expected.bytes_saved,
            "{name} bytes saved"
        );
        assert!(first.archived_paths.is_empty(), "{name} archived paths");
    }
    Ok(())
}
