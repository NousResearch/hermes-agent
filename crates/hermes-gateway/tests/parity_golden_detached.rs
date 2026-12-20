#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Deterministic golden detached route-key, delivery, dedupe, boundary,
//! redaction, and pruning checks.

use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

use hermes_core::{HermesError, SecretScope, SessionId, SessionMetadata, TokenUsage};
use hermes_gateway::TurnControls;
use hermes_gateway::detached::{
    DetachedDeliveryOutcome, DetachedDeliveryRequest, DetachedDisplayKind,
    DetachedResultDispatcher, MAX_DETACHED_CONTENT_BYTES, detached_key, detached_session_id,
    is_detached_route,
};
use hermes_storage::StateStore;
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;
use tokio::sync::Semaphore;

const UPSTREAM_SHA: &str = "98bed1c3bc8191beb32c3b0373f823d86ed593e3";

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
    DetachedKey {
        name: String,
        route: String,
        session_id: String,
        expected: Value,
    },
    DetachedSessionId {
        name: String,
        key: String,
        expected: Value,
    },
    DetachedRoundTrip {
        name: String,
        route: String,
        session_id: String,
        expected: Value,
    },
    IsDetachedRoute {
        name: String,
        key: String,
        expected: Value,
    },
    DeliverySequence {
        name: String,
        #[serde(default)]
        setup_sessions: Vec<String>,
        #[serde(default)]
        secrets: Vec<SecretEntry>,
        steps: Vec<DeliveryStep>,
        expected: Value,
    },
    ContendedLease {
        name: String,
        session_id: String,
        first_result_key: String,
        deferred_result_key: String,
        display_kind: String,
        content: ContentSpec,
        recorded_at: i64,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        match self {
            Self::DetachedKey { name, expected, .. }
            | Self::DetachedSessionId { name, expected, .. }
            | Self::DetachedRoundTrip { name, expected, .. }
            | Self::IsDetachedRoute { name, expected, .. }
            | Self::DeliverySequence { name, expected, .. }
            | Self::ContendedLease { name, expected, .. } => (name, expected),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SecretEntry {
    name: String,
    value: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ContentSpec {
    Plain(String),
    Generated(GeneratedContent),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedContent {
    repeat: String,
    count: usize,
    #[serde(default)]
    suffix: String,
}

impl ContentSpec {
    fn expand(&self) -> String {
        match self {
            Self::Plain(content) => content.clone(),
            Self::Generated(generated) => {
                assert!(
                    generated.count <= MAX_DETACHED_CONTENT_BYTES.saturating_mul(2),
                    "fixture repeat count must remain bounded"
                );
                let mut content = generated.repeat.repeat(generated.count);
                content.push_str(&generated.suffix);
                content
            }
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum DeliveryStep {
    CreateSession {
        session_id: String,
    },
    Deliver {
        result_key: String,
        session_id: String,
        display_kind: String,
        content: ContentSpec,
        recorded_at: i64,
    },
    Reopen {},
    MessageCount {
        session_id: String,
    },
    MessageContent {
        session_id: String,
        index: usize,
    },
    MessageShape {
        session_id: String,
        index: usize,
    },
    MessageDisplayKind {
        session_id: String,
        index: usize,
    },
    MessageContains {
        session_id: String,
        index: usize,
        needle: String,
    },
    PruneDetachedResultsBefore {
        cutoff_unix_ts: i64,
    },
    HasDetachedResult {
        result_key: String,
    },
}

struct GoldenContext {
    _directory: TempDir,
    db_path: PathBuf,
    store: Option<Arc<StateStore>>,
    controls: Arc<TurnControls>,
    secrets: Arc<SecretScope>,
    permits: Arc<Semaphore>,
}

impl GoldenContext {
    fn new(secrets: &[SecretEntry]) -> Self {
        let directory = tempdir().unwrap();
        let db_path = directory.path().join("state.db");
        let store = Arc::new(StateStore::open(&db_path).unwrap());
        let mut scope = SecretScope::in_memory();
        for entry in secrets {
            scope.set(&entry.name, entry.value.clone()).unwrap();
        }
        Self {
            _directory: directory,
            db_path,
            store: Some(store),
            controls: Arc::new(TurnControls::default()),
            secrets: Arc::new(scope),
            permits: Arc::new(Semaphore::new(4)),
        }
    }

    fn store(&self) -> &Arc<StateStore> {
        self.store.as_ref().unwrap()
    }

    fn dispatcher(&self) -> DetachedResultDispatcher {
        DetachedResultDispatcher::new(
            Arc::clone(self.store()),
            Arc::clone(&self.permits),
            Arc::clone(&self.controls),
            Arc::clone(&self.secrets),
        )
    }

    fn clear_store(&mut self) {
        self.store = None;
    }

    fn reopen(&mut self) {
        self.clear_store();
        self.store = Some(Arc::new(StateStore::open(&self.db_path).unwrap()));
    }

    fn create_session(&self, session_id: &str) {
        let stamp = OffsetDateTime::from_unix_timestamp(0).unwrap();
        self.store()
            .create_session(&SessionMetadata {
                id: SessionId(session_id.to_owned()),
                title: format!("Fixture {session_id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: stamp,
                updated_at: stamp,
            })
            .unwrap();
    }

    fn messages(&self, session_id: &str) -> Vec<hermes_core::Message> {
        self.store()
            .load_messages(&SessionId(session_id.to_owned()))
            .unwrap()
    }
}

fn outcome_name(outcome: &DetachedDeliveryOutcome) -> &'static str {
    match outcome {
        DetachedDeliveryOutcome::Recorded { .. } => "recorded",
        DetachedDeliveryOutcome::Duplicate { .. } => "duplicate",
        DetachedDeliveryOutcome::DigestConflict { .. } => "digest_conflict",
        DetachedDeliveryOutcome::DeferredActiveTurn => "deferred_active_turn",
    }
}

fn outcome_value(outcome: &DetachedDeliveryOutcome) -> Value {
    match outcome {
        DetachedDeliveryOutcome::Recorded {
            message_id,
            payload_sha256,
            truncated,
        } => json!({
            "status": "recorded",
            "message_id": message_id,
            "payload_sha256": payload_sha256,
            "truncated": truncated
        }),
        DetachedDeliveryOutcome::Duplicate { payload_sha256 } => json!({
            "status": "duplicate",
            "payload_sha256": payload_sha256
        }),
        DetachedDeliveryOutcome::DigestConflict { payload_sha256 } => json!({
            "status": "digest_conflict",
            "payload_sha256": payload_sha256
        }),
        DetachedDeliveryOutcome::DeferredActiveTurn => {
            json!({ "status": "deferred_active_turn" })
        }
    }
}

fn delivery_error_value(error: &HermesError) -> Value {
    match error {
        HermesError::NotFound(_) => json!({ "error": "not_found" }),
        HermesError::Validation(_) => json!({ "error": "validation" }),
        _ => json!({ "error": "other" }),
    }
}

fn delivery_request(
    result_key: &str,
    session_id: &str,
    display_kind: &str,
    content: String,
    recorded_at: i64,
) -> DetachedDeliveryRequest {
    DetachedDeliveryRequest {
        result_key: result_key.to_owned(),
        session_id: SessionId(session_id.to_owned()),
        display_kind: DetachedDisplayKind::parse(display_kind).unwrap(),
        content,
        recorded_at: Some(recorded_at),
    }
}

async fn evaluate_step(context: &mut GoldenContext, step: &DeliveryStep) -> Value {
    match step {
        DeliveryStep::CreateSession { session_id } => {
            context.create_session(session_id);
            Value::Bool(true)
        }
        DeliveryStep::Deliver {
            result_key,
            session_id,
            display_kind,
            content,
            recorded_at,
        } => {
            let request = delivery_request(
                result_key,
                session_id,
                display_kind,
                content.expand(),
                *recorded_at,
            );
            match context.dispatcher().deliver(request).await {
                Ok(outcome) => outcome_value(&outcome),
                Err(error) => delivery_error_value(&error),
            }
        }
        DeliveryStep::Reopen {} => {
            context.reopen();
            Value::Bool(true)
        }
        DeliveryStep::MessageCount { session_id } => {
            Value::from(context.messages(session_id).len())
        }
        DeliveryStep::MessageContent { session_id, index } => context
            .messages(session_id)
            .get(*index)
            .map_or(Value::Null, |message| {
                Value::String(message.content.clone())
            }),
        DeliveryStep::MessageShape { session_id, index } => context
            .messages(session_id)
            .get(*index)
            .map_or(Value::Null, |message| {
                json!({
                    "bytes": message.content.len(),
                    "chars": message.content.chars().count()
                })
            }),
        DeliveryStep::MessageDisplayKind { session_id, index } => context
            .messages(session_id)
            .get(*index)
            .and_then(|message| message.display_kind.clone())
            .map_or(Value::Null, Value::String),
        DeliveryStep::MessageContains {
            session_id,
            index,
            needle,
        } => context
            .messages(session_id)
            .get(*index)
            .is_some_and(|message| message.content.contains(needle))
            .into(),
        DeliveryStep::PruneDetachedResultsBefore { cutoff_unix_ts } => Value::from(
            context
                .store()
                .prune_detached_results_before(*cutoff_unix_ts)
                .unwrap(),
        ),
        DeliveryStep::HasDetachedResult { result_key } => {
            Value::Bool(context.store().has_detached_result(result_key).unwrap())
        }
    }
}

async fn evaluate_contended_lease(
    session_id: &str,
    first_result_key: &str,
    deferred_result_key: &str,
    display_kind: &str,
    content: &ContentSpec,
    recorded_at: i64,
) -> Value {
    let harness = GoldenContext::new(&[]);
    harness.create_session(session_id);
    let session = SessionId(session_id.to_owned());
    let content = content.expand();
    let blocked_permits = Arc::new(Semaphore::new(0));
    let blocked = DetachedResultDispatcher::new(
        Arc::clone(harness.store()),
        Arc::clone(&blocked_permits),
        Arc::clone(&harness.controls),
        Arc::clone(&harness.secrets),
    );
    let first_request = delivery_request(
        first_result_key,
        session_id,
        display_kind,
        content.clone(),
        recorded_at,
    );
    let first_task = tokio::spawn(async move { blocked.deliver(first_request).await });
    for _ in 0..10_000 {
        if harness.controls.has_active_turn(&session) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        harness.controls.has_active_turn(&session),
        "detached lease was not acquired"
    );
    let deferred = harness
        .dispatcher()
        .deliver(delivery_request(
            deferred_result_key,
            session_id,
            display_kind,
            content.clone(),
            recorded_at,
        ))
        .await
        .unwrap();
    blocked_permits.add_permits(1);
    let first = first_task.await.unwrap().unwrap();
    let after_release = harness
        .dispatcher()
        .deliver(delivery_request(
            deferred_result_key,
            session_id,
            display_kind,
            content,
            recorded_at,
        ))
        .await
        .unwrap();
    json!({
        "while_held": outcome_name(&deferred),
        "first": outcome_name(&first),
        "after_release": outcome_name(&after_release),
        "message_count": harness.messages(session_id).len()
    })
}

async fn evaluate(case: &ContractCase) -> Value {
    match case {
        ContractCase::DetachedKey {
            route, session_id, ..
        } => match detached_key(route, session_id) {
            Ok(key) => json!({ "ok": key }),
            Err(HermesError::Validation(_)) => json!({ "error": "validation" }),
            Err(_) => json!({ "error": "other" }),
        },
        ContractCase::DetachedSessionId { key, .. } => {
            json!({ "ok": detached_session_id(key) })
        }
        ContractCase::DetachedRoundTrip {
            route, session_id, ..
        } => match detached_key(route, session_id) {
            Ok(key) => json!({
                "key": key,
                "session_id": detached_session_id(&key)
            }),
            Err(HermesError::Validation(_)) => json!({ "error": "validation" }),
            Err(_) => json!({ "error": "other" }),
        },
        ContractCase::IsDetachedRoute { key, .. } => Value::Bool(is_detached_route(key)),
        ContractCase::DeliverySequence {
            setup_sessions,
            secrets,
            steps,
            ..
        } => {
            let mut context = GoldenContext::new(secrets);
            for session_id in setup_sessions {
                context.create_session(session_id);
            }
            let mut outputs = Vec::with_capacity(steps.len());
            for step in steps {
                outputs.push(evaluate_step(&mut context, step).await);
            }
            Value::Array(outputs)
        }
        ContractCase::ContendedLease {
            session_id,
            first_result_key,
            deferred_result_key,
            display_kind,
            content,
            recorded_at,
            ..
        } => {
            evaluate_contended_lease(
                session_id,
                first_result_key,
                deferred_result_key,
                display_kind,
                content,
                *recorded_at,
            )
            .await
        }
    }
}

#[tokio::test]
async fn gateway_detached_dispatch_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_detached_dispatch_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "gateway_detached_dispatch_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 31);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case).await).unwrap();
        let second = serde_json::to_vec(&evaluate(case).await).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
