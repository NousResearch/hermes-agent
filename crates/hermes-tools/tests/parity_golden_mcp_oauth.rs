#![forbid(unsafe_code)]

//! Golden checks for the upstream MCP OAuth redirect, preflight, poll, and
//! callback classification contract.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_tools::mcp_oauth::{
    CallbackPageStatus, CallbackSelection, McpOAuthError, OAuthAttempt, OAuthFlowSnapshot,
    OAuthToolSummary, choose_redirect_uri, classify_callback_request, pinned_loopback,
    pinned_redirect_uri, validate_client_redirect_uri, validate_oauth_start_preflight,
};
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "148b9eadf2ce395c94f8542c9e43db994f4a774e";
const UPSTREAM_PATHS: &[&str] = &["tools/connectors/mcp_oauth.py"];
const DERIVATION: &str = "Upstream Python oracle extraction covering loopback redirect validation, pinned loopback resolution, start preflight checks, OAuthAttempt poll normalization, and callback receiver HTTP classification.";
const FAMILY: &str = "mcp_oauth_contract";
const CASE_COUNT: usize = 56;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    kind: Kind,
    input: Option<String>,
    ok: Option<bool>,
    expected: Option<Value>,
    error_contains: Option<String>,
    cfg: Option<Value>,
    expected_pinned: Option<bool>,
    expected_uri: Option<String>,
    client_redirect_uri: Option<String>,
    ephemeral_port: Option<u16>,
    uses_ephemeral: Option<bool>,
    server_name: Option<String>,
    expected_error: Option<String>,
    snapshot: Option<Value>,
    flow_tools: Option<Vec<OAuthToolSummary>>,
    flow_discovery_error: Option<String>,
    path: Option<String>,
    error_code: Option<String>,
    code: Option<String>,
    deliver_rejected: Option<bool>,
    expected_http_status: Option<u16>,
    expected_page_status: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
enum Kind {
    #[serde(rename = "validate_client_redirect_uri")]
    ValidateClientRedirectUri,
    #[serde(rename = "pinned_loopback")]
    PinnedLoopback,
    #[serde(rename = "choose_redirect_uri")]
    ChooseRedirectUri,
    #[serde(rename = "start_preflight")]
    StartPreflight,
    #[serde(rename = "oauth_attempt_poll")]
    OAuthAttemptPoll,
    #[serde(rename = "callback_classification")]
    CallbackClassification,
}

fn run_once(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    match case.kind {
        Kind::ValidateClientRedirectUri => {
            let result = validate_client_redirect_uri(case.input.as_deref().unwrap_or_default());
            Ok(match result {
                Ok(redirect_uri) => json!({
                    "ok": true,
                    "redirect_uri": redirect_uri,
                }),
                Err(error) => json!({
                    "ok": false,
                    "error": error.to_string(),
                }),
            })
        }
        Kind::PinnedLoopback => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let pinned = pinned_loopback(cfg);
            let redirect_uri = if pinned {
                match pinned_redirect_uri(cfg) {
                    Ok(redirect_uri) => Value::String(redirect_uri),
                    Err(error) => Value::String(error.to_string()),
                }
            } else {
                Value::Null
            };
            Ok(json!({
                "pinned": pinned,
                "redirect_uri": redirect_uri,
            }))
        }
        Kind::ChooseRedirectUri => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let result = choose_redirect_uri(
                cfg,
                case.client_redirect_uri.as_deref(),
                case.ephemeral_port.unwrap_or_default(),
            );
            Ok(match result {
                Ok(selection) => json!({
                    "ok": true,
                    "redirect_uri": selection.redirect_uri,
                    "uses_ephemeral": selection.uses_ephemeral,
                }),
                Err(error) => json!({
                    "ok": false,
                    "error": error.to_string(),
                }),
            })
        }
        Kind::StartPreflight => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let result = validate_oauth_start_preflight(
                case.server_name.as_deref().unwrap_or_default(),
                cfg,
            );
            Ok(match result {
                Ok(config) => json!({
                    "ok": true,
                    "config": Value::Object(config),
                }),
                Err(error) => json!({
                    "ok": false,
                    "error": error.to_string(),
                }),
            })
        }
        Kind::OAuthAttemptPoll => {
            let snapshot = match case.snapshot.clone() {
                Some(value) if !value.is_null() => {
                    serde_json::from_value::<OAuthFlowSnapshot>(value)?
                }
                _ => OAuthFlowSnapshot::default(),
            };
            let attempt = OAuthAttempt {
                auth_url: String::new(),
                flow: snapshot,
                tools: case.flow_tools.clone().unwrap_or_default(),
                discovery_error: case.flow_discovery_error.clone().unwrap_or_default(),
                detail: String::new(),
            };
            Ok(serde_json::to_value(attempt.poll())?)
        }
        Kind::CallbackClassification => {
            let result = classify_callback_request(
                case.path.as_deref().unwrap_or_default(),
                case.error_code.as_deref(),
                case.code.as_deref(),
                case.deliver_rejected.unwrap_or(false),
            );
            Ok(serde_json::to_value(result)?)
        }
    }
}

#[allow(clippy::too_many_lines)]
fn assert_typed_outcome(case: &ContractCase, outcome: &Value) -> Result<(), Box<dyn Error>> {
    let name = case.name.as_str();
    match case.kind {
        Kind::ValidateClientRedirectUri => {
            let input = case.input.as_deref().unwrap_or_default();
            let expected_ok = case.ok.unwrap_or(false);
            assert_eq!(outcome["ok"], json!(expected_ok), "{name} ok");
            if expected_ok {
                let result = validate_client_redirect_uri(input)?;
                assert_eq!(
                    case.expected.as_ref().and_then(Value::as_str),
                    Some(result.as_str()),
                    "{name} canonical redirect"
                );
                assert_eq!(
                    outcome["redirect_uri"].as_str(),
                    Some(result.as_str()),
                    "{name} outcome redirect"
                );
            } else {
                let result = validate_client_redirect_uri(input);
                assert!(
                    matches!(&result, Err(McpOAuthError::InvalidRedirectUri(_))),
                    "{name} error variant: {result:?}"
                );
                let message = outcome["error"].as_str().unwrap_or_default();
                assert!(
                    message.contains(case.error_contains.as_deref().unwrap_or_default()),
                    "{name} error message {message:?}"
                );
            }
        }
        Kind::PinnedLoopback => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let expected_pinned = case.expected_pinned.unwrap_or(false);
            assert_eq!(pinned_loopback(cfg), expected_pinned, "{name} pinned");
            assert_eq!(outcome["pinned"], json!(expected_pinned), "{name} outcome");
            if let Some(expected_uri) = case.expected_uri.as_deref() {
                assert!(expected_pinned, "{name} expected_uri requires pinned");
                assert_eq!(
                    pinned_redirect_uri(cfg)?,
                    expected_uri,
                    "{name} pinned redirect URI"
                );
                assert_eq!(
                    outcome["redirect_uri"].as_str(),
                    Some(expected_uri),
                    "{name} outcome"
                );
            } else {
                assert_eq!(outcome["redirect_uri"], Value::Null, "{name} no pinned URI");
            }
        }
        Kind::ChooseRedirectUri => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let result = choose_redirect_uri(
                cfg,
                case.client_redirect_uri.as_deref(),
                case.ephemeral_port.unwrap_or_default(),
            );
            let expected_ok = case.ok.unwrap_or(false);
            assert_eq!(outcome["ok"], json!(expected_ok), "{name} ok");
            if expected_ok {
                let selection = result?;
                let expected_selection = CallbackSelection {
                    redirect_uri: case.expected_uri.as_deref().unwrap_or_default().to_owned(),
                    uses_ephemeral: case.uses_ephemeral.unwrap_or(false),
                };
                assert_eq!(selection, expected_selection, "{name} selection");
                assert_eq!(
                    outcome["redirect_uri"].as_str(),
                    Some(selection.redirect_uri.as_str()),
                    "{name} outcome URI"
                );
                assert_eq!(
                    outcome["uses_ephemeral"].as_bool(),
                    Some(selection.uses_ephemeral),
                    "{name} outcome ephemeral flag"
                );
            } else {
                assert!(
                    matches!(&result, Err(McpOAuthError::InvalidRedirectUri(_))),
                    "{name} error variant: {result:?}"
                );
                assert!(
                    outcome["error"].as_str().is_some(),
                    "{name} error message present"
                );
            }
        }
        Kind::StartPreflight => {
            let cfg = case.cfg.as_ref().unwrap_or(&Value::Null);
            let server_name = case.server_name.as_deref().unwrap_or_default();
            let result = validate_oauth_start_preflight(server_name, cfg);
            let expected_ok = case.ok.unwrap_or(false);
            assert_eq!(outcome["ok"], json!(expected_ok), "{name} ok");
            if expected_ok {
                let authorized = result?;
                assert_eq!(
                    authorized.get("auth").and_then(Value::as_str),
                    Some("oauth"),
                    "{name} auth marker"
                );
                if let Some(original) = cfg.as_object() {
                    let mut expected = original.clone();
                    expected.insert("auth".to_owned(), Value::String("oauth".to_owned()));
                    assert_eq!(
                        Value::Object(authorized.clone()),
                        Value::Object(expected),
                        "{name} authorized config"
                    );
                }
                assert_eq!(
                    outcome["config"],
                    Value::Object(authorized),
                    "{name} outcome"
                );
            } else {
                let error = result.err().map(|error| error.to_string());
                assert_eq!(
                    error.as_deref(),
                    case.expected_error.as_deref(),
                    "{name} preflight error"
                );
                assert_eq!(
                    outcome["error"],
                    serde_json::to_value(error.as_deref())?,
                    "{name} outcome"
                );
            }
        }
        Kind::OAuthAttemptPoll => {
            let expected = case.expected.clone().unwrap_or(Value::Null);
            assert_eq!(outcome, &expected, "{name} poll output");
            let object = expected.as_object();
            assert!(object.is_some(), "{name} expected poll object");
        }
        Kind::CallbackClassification => {
            let result = classify_callback_request(
                case.path.as_deref().unwrap_or_default(),
                case.error_code.as_deref(),
                case.code.as_deref(),
                case.deliver_rejected.unwrap_or(false),
            );
            assert_eq!(
                Some(result.http_status),
                case.expected_http_status,
                "{name} http status"
            );
            assert_eq!(
                outcome["http_status"],
                json!(result.http_status),
                "{name} outcome http status"
            );
            let expected_page: Option<CallbackPageStatus> = serde_json::from_value(
                serde_json::to_value(case.expected_page_status.as_deref())?,
            )?;
            assert_eq!(result.page_status, expected_page, "{name} page status");
            assert_eq!(
                outcome["page_status"],
                serde_json::to_value(result.page_status)?,
                "{name} outcome page status"
            );
            if expected_page == Some(CallbackPageStatus::Canceled) {
                assert_eq!(case.error_code.as_deref(), Some("access_denied"));
            }
        }
    }
    Ok(())
}

#[test]
fn mcp_oauth_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/mcp_oauth_contract.json"
    ))?;

    assert_eq!(fixture.family, FAMILY);
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.upstream_paths,
        UPSTREAM_PATHS
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(fixture.derivation, DERIVATION);
    assert_ne!(fixture.description, "");
    assert_eq!(fixture.description.trim(), fixture.description);
    assert_eq!(fixture.cases.len(), CASE_COUNT);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let validate_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::ValidateClientRedirectUri)
        .count();
    let pinned_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::PinnedLoopback)
        .count();
    let choose_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::ChooseRedirectUri)
        .count();
    let preflight_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::StartPreflight)
        .count();
    let poll_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::OAuthAttemptPoll)
        .count();
    let callback_count = fixture
        .cases
        .iter()
        .filter(|case| case.kind == Kind::CallbackClassification)
        .count();
    assert_eq!(validate_count, 24);
    assert_eq!(pinned_count, 8);
    assert_eq!(choose_count, 4);
    assert_eq!(preflight_count, 6);
    assert_eq!(poll_count, 6);
    assert_eq!(callback_count, 8);

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = run_once(case)?;
        let second = run_once(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_typed_outcome(case, &first)?;
    }

    Ok(())
}
