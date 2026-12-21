#![forbid(unsafe_code)]

//! Golden checks for upstream connector target normalization, launch safety,
//! secret hygiene, and plain-HTTP 401 credential rejection contracts.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_tools::{
    StatusFilter, check_mcp_remote, check_mcp_url, credentials_rejection_recorded, env_var_refs,
    normalize_targets, parse_status_filter, validate_action,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const UPSTREAM_SHA: &str = "091fa308ad85efb9d317a5a9c6b26dc20689203e";
const UPSTREAM_PATHS: &[&str] = &["tools/connectors/targets.py", "tools/mcp/connection.py"];
const DERIVATION: &str = "Derived directly from upstream 091fa308ad8 connector target normalization, status filters, env reference extraction, mcp-remote launch checks, URL and secret hygiene checks, action validation, and HTTP 401 credential rejection.";
const FAMILY: &str = "connector_targets_contract";
const CASE_COUNT: usize = 48;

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
    command: Option<String>,
    args: Option<Vec<String>>,
    url: Option<String>,
    values: Option<Vec<String>>,
    input: Option<Map<String, Value>>,
    action: Option<String>,
    connectors: Option<Value>,
    auth_type: Option<String>,
    sends_header_credentials: Option<bool>,
    status: Option<u16>,
    expected_error: Option<String>,
    expected_refs: Option<Vec<String>>,
    expected: Option<StatusFilter>,
    expected_normalize_error: Option<String>,
    expected_validate_error: Option<String>,
    expected_hosted_count: Option<usize>,
    expected_mcp_count: Option<usize>,
    expected_rejected: Option<bool>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Kind {
    CheckMcpRemote,
    CheckMcpUrl,
    EnvVarRefs,
    ParseStatusFilter,
    NormalizeAndValidate,
    CredentialsRejectionRecorded,
}

fn run_once(case: &ContractCase) -> Value {
    match case.kind {
        Kind::CheckMcpRemote => json!({
            "error": check_mcp_remote(
                case.command.as_deref().unwrap_or_default(),
                case.args.as_deref().unwrap_or_default(),
            ),
        }),
        Kind::CheckMcpUrl => json!({
            "error": check_mcp_url(case.url.as_deref().unwrap_or_default()),
        }),
        Kind::EnvVarRefs => json!({
            "refs": env_var_refs(case.values.as_deref().unwrap_or_default()),
        }),
        Kind::ParseStatusFilter => {
            let empty = Map::new();
            let input = case.input.as_ref().unwrap_or(&empty);
            let (filter, error) = match parse_status_filter(input) {
                Ok(filter) => (filter, None),
                Err(error) => (StatusFilter::default(), Some(error)),
            };
            json!({ "filter": filter, "error": error })
        }
        Kind::NormalizeAndValidate => {
            let (hosted, mcp, normalize_error) = match normalize_targets(case.connectors.as_ref()) {
                Ok((hosted, mcp)) => (hosted, mcp, None),
                Err(error) => (Vec::new(), Vec::new(), Some(error)),
            };
            let validate_error = if normalize_error.is_none() {
                validate_action(case.action.as_deref().unwrap_or_default(), &hosted, &mcp)
            } else {
                None
            };
            json!({
                "normalize_error": normalize_error,
                "validate_error": validate_error,
                "hosted_count": hosted.len(),
                "mcp_count": mcp.len(),
            })
        }
        Kind::CredentialsRejectionRecorded => json!({
            "rejected": credentials_rejection_recorded(
                case.auth_type.as_deref().unwrap_or_default(),
                case.sends_header_credentials.unwrap_or(false),
                case.status,
            ),
        }),
    }
}

fn expected_outcome(case: &ContractCase) -> Value {
    match case.kind {
        Kind::CheckMcpRemote | Kind::CheckMcpUrl => json!({ "error": case.expected_error }),
        Kind::EnvVarRefs => json!({ "refs": case.expected_refs }),
        Kind::ParseStatusFilter => json!({
            "filter": case.expected,
            "error": case.expected_error,
        }),
        Kind::NormalizeAndValidate => json!({
            "normalize_error": case.expected_normalize_error,
            "validate_error": case.expected_validate_error,
            "hosted_count": case.expected_hosted_count,
            "mcp_count": case.expected_mcp_count,
        }),
        Kind::CredentialsRejectionRecorded => json!({ "rejected": case.expected_rejected }),
    }
}

fn assert_typed_outcome(case: &ContractCase, name: &str) {
    match case.kind {
        Kind::CheckMcpRemote => {
            let error = check_mcp_remote(
                case.command.as_deref().unwrap_or_default(),
                case.args.as_deref().unwrap_or_default(),
            );
            assert_eq!(error, case.expected_error, "{name} mcp-remote refusal");
        }
        Kind::CheckMcpUrl => {
            let error = check_mcp_url(case.url.as_deref().unwrap_or_default());
            assert_eq!(error, case.expected_error, "{name} URL refusal");
        }
        Kind::EnvVarRefs => {
            let refs = env_var_refs(case.values.as_deref().unwrap_or_default());
            assert_eq!(Some(refs), case.expected_refs, "{name} env var refs");
        }
        Kind::ParseStatusFilter => {
            let empty = Map::new();
            let input = case.input.as_ref().unwrap_or(&empty);
            let (filter, error) = match parse_status_filter(input) {
                Ok(filter) => (filter, None),
                Err(error) => (StatusFilter::default(), Some(error)),
            };
            assert_eq!(
                Some(&filter),
                case.expected.as_ref(),
                "{name} status filter"
            );
            assert_eq!(error, case.expected_error, "{name} status filter error");
        }
        Kind::NormalizeAndValidate => {
            let (hosted, mcp, normalize_error) = match normalize_targets(case.connectors.as_ref()) {
                Ok((hosted, mcp)) => (hosted, mcp, None),
                Err(error) => (Vec::new(), Vec::new(), Some(error)),
            };
            assert_eq!(
                normalize_error, case.expected_normalize_error,
                "{name} normalize error"
            );
            assert_eq!(
                Some(hosted.len()),
                case.expected_hosted_count,
                "{name} hosted count"
            );
            assert_eq!(Some(mcp.len()), case.expected_mcp_count, "{name} mcp count");
            let validate_error = if normalize_error.is_none() {
                validate_action(case.action.as_deref().unwrap_or_default(), &hosted, &mcp)
            } else {
                None
            };
            assert_eq!(
                validate_error, case.expected_validate_error,
                "{name} validate error"
            );
        }
        Kind::CredentialsRejectionRecorded => {
            let rejected = credentials_rejection_recorded(
                case.auth_type.as_deref().unwrap_or_default(),
                case.sends_header_credentials.unwrap_or(false),
                case.status,
            );
            assert_eq!(
                Some(rejected),
                case.expected_rejected,
                "{name} rejection flag"
            );
        }
    }
}

#[test]
fn connector_targets_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/connector_targets_contract.json"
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

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = run_once(case);
        let second = run_once(case);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&expected_outcome(case))?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_typed_outcome(case, name);
    }

    Ok(())
}
