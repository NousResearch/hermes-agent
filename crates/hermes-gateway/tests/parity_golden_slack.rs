#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden Slack Socket Mode envelope and clicker allowlist checks.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_gateway::slack_socket::{
    SlackClickerAllowlist, SlackInteractiveEvent, SlackSocketEnvelope, parse_slack_socket_envelope,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const UPSTREAM_SHA: &str = "2c772fda02709747d85929a7cde7559b9e8b3d20";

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
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractCase {
    ParseEnvelope {
        name: String,
        input: Value,
        #[serde(default)]
        id_codepoint: Option<u32>,
        max_bytes: usize,
        #[serde(default)]
        padding_bytes: usize,
        expected: Value,
    },
    ClickerAllowlist {
        name: String,
        allowed_users: Vec<String>,
        allowed_channels: Option<Vec<String>>,
        allowed_teams: Option<Vec<String>>,
        event: ClickerEvent,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        match self {
            Self::ParseEnvelope { name, expected, .. }
            | Self::ClickerAllowlist { name, expected, .. } => (name, expected),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_field_names)]
struct ClickerEvent {
    user_id: String,
    channel_id: String,
    team_id: String,
}

#[derive(Serialize)]
struct EnvelopeOutput<'a> {
    envelope_id: &'a str,
    envelope_type: &'a str,
    accepts_response_payload: bool,
    retry_attempt: Option<u32>,
    payload: &'a Value,
}

impl<'a> From<&'a SlackSocketEnvelope> for EnvelopeOutput<'a> {
    fn from(envelope: &'a SlackSocketEnvelope) -> Self {
        Self {
            envelope_id: &envelope.envelope_id,
            envelope_type: envelope.envelope_type.as_str(),
            accepts_response_payload: envelope.accepts_response_payload,
            retry_attempt: envelope.retry_attempt,
            payload: &envelope.payload,
        }
    }
}

fn evaluate_allowlist(
    allowed_users: &[String],
    allowed_channels: Option<&[String]>,
    allowed_teams: Option<&[String]>,
    event: &ClickerEvent,
) -> Value {
    let mut allowlist = SlackClickerAllowlist::new(allowed_users);
    if let Some(channels) = allowed_channels {
        allowlist = allowlist.with_channels(channels);
    }
    if let Some(teams) = allowed_teams {
        allowlist = allowlist.with_teams(teams);
    }
    let event = SlackInteractiveEvent {
        callback_type: "block_actions".to_owned(),
        team_id: event.team_id.clone(),
        channel_id: event.channel_id.clone(),
        user_id: event.user_id.clone(),
        trigger_id: String::new(),
        message_ts: String::new(),
        actions: Vec::new(),
    };
    Value::Bool(allowlist.is_allowed(&event))
}

fn evaluate(case: &ContractCase) -> Value {
    match case {
        ContractCase::ParseEnvelope {
            input,
            id_codepoint,
            max_bytes,
            padding_bytes,
            ..
        } => {
            let mut input = input.clone();
            if let Some(codepoint) = id_codepoint {
                let replacement = char::from_u32(*codepoint).unwrap().to_string();
                let envelope_id = input["envelope_id"]
                    .as_str()
                    .unwrap()
                    .replace("{codepoint}", &replacement);
                input["envelope_id"] = Value::String(envelope_id);
            }
            let mut raw = serde_json::to_string(&input).unwrap();
            raw.push_str(&" ".repeat(*padding_bytes));
            match parse_slack_socket_envelope(&raw, *max_bytes) {
                Ok(envelope) => serde_json::to_value(EnvelopeOutput::from(&envelope)).unwrap(),
                Err(error) => Value::String(error.to_string()),
            }
        }
        ContractCase::ClickerAllowlist {
            allowed_users,
            allowed_channels,
            allowed_teams,
            event,
            ..
        } => evaluate_allowlist(
            allowed_users,
            allowed_channels.as_deref(),
            allowed_teams.as_deref(),
            event,
        ),
    }
}

#[test]
fn slack_socket_contract_matches_every_golden_case_twice() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/slack_socket_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "slack_socket_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 16);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
