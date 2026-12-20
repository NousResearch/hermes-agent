#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden A2A authentication, agent-card, and JSON-RPC validation checks.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::{Body, to_bytes};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Request, StatusCode};
use hermes_core::HermesResult;
use hermes_gateway::a2a::{
    A2AAgentCard, A2AAuthConfig, A2AAuthScheme, A2AExecutionBackend, A2ASkill, build_a2a_router,
};
use serde::Deserialize;
use serde_json::Value;

const UPSTREAM_SHA: &str = "2c772fda02709747d85929a7cde7559b9e8b3d20";
const ROUTER_CREDENTIAL: &str = "valid!credential-123456";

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
    AuthConfig {
        name: String,
        input: String,
        #[serde(default)]
        append_codepoint: Option<u32>,
        expected: Value,
    },
    AgentCard {
        name: String,
        input: Value,
        expected: Value,
    },
    JsonRpc {
        name: String,
        input: Value,
        #[serde(default)]
        raw_input: Option<String>,
        #[serde(default)]
        prompt_codepoint: Option<u32>,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        match self {
            Self::AuthConfig { name, expected, .. }
            | Self::AgentCard { name, expected, .. }
            | Self::JsonRpc { name, expected, .. } => (name, expected),
        }
    }
}

struct NoExecutionBackend {
    calls: AtomicUsize,
}

#[async_trait::async_trait]
impl A2AExecutionBackend for NoExecutionBackend {
    async fn execute_task(&self, _task_id: &str, _prompt: &str) -> HermesResult<String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        panic!("backend execution is outside this deterministic fixture contract")
    }
}

fn router_card() -> A2AAgentCard {
    A2AAgentCard {
        name: "Parity Agent".to_owned(),
        description: "Non-executing JSON-RPC fixture".to_owned(),
        url: "https://agent.example.invalid/a2a".to_owned(),
        version: "1.0.0".to_owned(),
        skills: vec![A2ASkill {
            id: "validate".to_owned(),
            name: "Validate".to_owned(),
            description: "Validate requests without execution".to_owned(),
        }],
        authentication: A2AAuthScheme::bearer(),
    }
}

async fn dispatch_in_process<S>(router: &mut S, request: Request<Body>) -> axum::response::Response
where
    S: axum::ServiceExt<Request<Body>>,
    S::Response: Into<axum::response::Response>,
    S::Error: std::fmt::Debug,
{
    router.call(request).await.unwrap().into()
}

async fn evaluate_json_rpc(input: &str, backend: &Arc<NoExecutionBackend>) -> Value {
    let mut router = build_a2a_router(
        router_card(),
        A2AAuthConfig::new(ROUTER_CREDENTIAL).unwrap(),
        backend.clone(),
    );
    let request = Request::post("/a2a")
        .header(CONTENT_TYPE, "application/json")
        .header(AUTHORIZATION, format!("Bearer {ROUTER_CREDENTIAL}"))
        .body(Body::from(input.to_owned()))
        .unwrap();
    let response = dispatch_in_process(&mut router, request).await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn evaluate(case: &ContractCase, backend: &Arc<NoExecutionBackend>) -> Value {
    match case {
        ContractCase::AuthConfig {
            input,
            append_codepoint,
            ..
        } => {
            let mut credential = input.clone();
            if let Some(codepoint) = append_codepoint {
                credential.push(char::from_u32(*codepoint).unwrap());
            }
            match A2AAuthConfig::new(credential) {
                Ok(_) => Value::String("accepted".to_owned()),
                Err(error) => Value::String(error.to_string()),
            }
        }
        ContractCase::AgentCard { input, .. } => {
            match serde_json::from_value::<A2AAgentCard>(input.clone()) {
                Ok(card) => serde_json::to_value(card).unwrap(),
                Err(error) => Value::String(error.to_string()),
            }
        }
        ContractCase::JsonRpc {
            input,
            raw_input,
            prompt_codepoint,
            ..
        } => {
            let mut input = input.clone();
            if let Some(codepoint) = prompt_codepoint {
                let replacement = char::from_u32(*codepoint).unwrap().to_string();
                let prompt = input["params"]["prompt"]
                    .as_str()
                    .unwrap()
                    .replace("{codepoint}", &replacement);
                input["params"]["prompt"] = Value::String(prompt);
            }
            let raw = raw_input
                .clone()
                .unwrap_or_else(|| serde_json::to_string(&input).unwrap());
            evaluate_json_rpc(&raw, backend).await
        }
    }
}

#[tokio::test]
async fn a2a_jsonrpc_contract_matches_every_golden_case_twice() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/parity/a2a_jsonrpc_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "a2a_jsonrpc_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 16);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let backend = Arc::new(NoExecutionBackend {
        calls: AtomicUsize::new(0),
    });
    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case, &backend).await).unwrap();
        let second = serde_json::to_vec(&evaluate(case, &backend).await).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
    assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
}
