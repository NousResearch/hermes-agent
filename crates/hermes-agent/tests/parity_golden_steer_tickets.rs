#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden ticketed steering queue lifecycle checks.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use hermes_agent::{AIAgent, AgentConfig, SteerOrigin, SteerTicket};
use hermes_core::{HermesConfig, HermesHome, SessionId};
use hermes_storage::StateStore;
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::TempDir;

const UPSTREAM_SHA: &str = "ed4f0e502b7bd81fc336b909868b1aa76098d07b";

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

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OriginSpec {
    User,
    QueuedCommand,
    System,
}

impl From<OriginSpec> for SteerOrigin {
    fn from(value: OriginSpec) -> Self {
        match value {
            OriginSpec::User => Self::User,
            OriginSpec::QueuedCommand => Self::QueuedCommand,
            OriginSpec::System => Self::System,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractStep {
    Enqueue {
        session: String,
        text: String,
        origin: OriginSpec,
    },
    EnqueueRepeat {
        session: String,
        text: String,
        count: usize,
        origin: OriginSpec,
    },
    EnqueueMany {
        session: String,
        text: String,
        count: usize,
        origin: OriginSpec,
    },
    Withdraw {
        session: String,
        ticket_id: u64,
    },
    Hold {
        session: String,
    },
    Pending {
        session: String,
    },
    PendingIds {
        session: String,
    },
    Drain {
        session: String,
    },
}

struct Harness {
    agent: AIAgent,
    _dir: TempDir,
}

fn scripted_agent() -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
    home.ensure_layout().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let agent = AIAgent::new_scripted(
        AgentConfig {
            config: HermesConfig::default(),
            context_window: 32_768,
            workspace_root: workspace,
            home,
        },
        Arc::new(StateStore::open_in_memory().unwrap()),
        Vec::new(),
    )
    .unwrap();
    Harness { agent, _dir: dir }
}

fn enqueue_value(agent: &AIAgent, session: &SessionId, text: &str, origin: SteerOrigin) -> Value {
    match agent.enqueue_steer_ticket(session, text, origin) {
        Ok(id) => Value::from(id),
        Err(error) => json!({"error": error.to_string()}),
    }
}

fn ticket_value(ticket: &SteerTicket) -> Value {
    let origin = match ticket.origin() {
        SteerOrigin::User => "user",
        SteerOrigin::QueuedCommand => "queued_command",
        SteerOrigin::System => "system",
    };
    json!({
        "id": ticket.id(),
        "origin": origin,
        "text": ticket.text(),
        "read": ticket.is_read(),
        "held": ticket.is_held(),
    })
}

fn tickets_value(tickets: &[SteerTicket]) -> Value {
    Value::Array(tickets.iter().map(ticket_value).collect())
}

fn execute_step(agent: &AIAgent, step: &ContractStep) -> Value {
    match step {
        ContractStep::Enqueue {
            session,
            text,
            origin,
        } => enqueue_value(
            agent,
            &SessionId(session.clone()),
            text,
            SteerOrigin::from(*origin),
        ),
        ContractStep::EnqueueRepeat {
            session,
            text,
            count,
            origin,
        } => enqueue_value(
            agent,
            &SessionId(session.clone()),
            &text.repeat(*count),
            SteerOrigin::from(*origin),
        ),
        ContractStep::EnqueueMany {
            session,
            text,
            count,
            origin,
        } => {
            let session = SessionId(session.clone());
            let origin = SteerOrigin::from(*origin);
            let mut values = Vec::with_capacity(*count);
            for _ in 0..*count {
                values.push(enqueue_value(agent, &session, text, origin));
            }
            Value::Array(values)
        }
        ContractStep::Withdraw { session, ticket_id } => agent
            .withdraw_steer_ticket(&SessionId(session.clone()), *ticket_id)
            .map_or(Value::Null, Value::String),
        ContractStep::Hold { session } => {
            Value::from(agent.hold_unread_steers(&SessionId(session.clone())))
        }
        ContractStep::Pending { session } => {
            let tickets = agent.pending_steer_tickets(&SessionId(session.clone()));
            tickets_value(&tickets)
        }
        ContractStep::PendingIds { session } => {
            let tickets = agent.pending_steer_tickets(&SessionId(session.clone()));
            Value::Array(
                tickets
                    .iter()
                    .map(SteerTicket::id)
                    .map(Value::from)
                    .collect(),
            )
        }
        ContractStep::Drain { session } => {
            let tickets = agent.drain_unheld_steers(&SessionId(session.clone()));
            tickets_value(&tickets)
        }
    }
}

fn evaluate(case: &ContractCase) -> Value {
    let harness = scripted_agent();
    Value::Array(
        case.steps
            .iter()
            .map(|step| execute_step(&harness.agent, step))
            .collect(),
    )
}

#[test]
fn steer_ticket_contract_matches_every_golden_case_twice() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/steer_ticket_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "steer_ticket_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 8);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        assert_eq!(
            case.steps.len(),
            case.expected.len(),
            "{name} step count",
            name = case.name
        );
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(&case.expected).unwrap();
        assert_eq!(first, second, "{name}", name = case.name);
        assert_eq!(first, expected, "{name}", name = case.name);
    }
}
