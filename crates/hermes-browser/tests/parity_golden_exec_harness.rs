#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Pure-state golden checks plus explicitly mock-only runner contract vectors.
//! Real process behavior is covered by `exec_harness_security.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use hermes_browser::exec_harness::{
    ExecApprovalRequest, ExecGrantStore, ExecTabOwnership, MAX_EXEC_OUTPUT_BYTES, ScriptInvocation,
    ScriptOutput, ScriptRunner, TabOwnershipRegistry, derive_sidecar_name, resolve_and_read_script,
    write_harness_artifact,
};
use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    kind: String,
    input: Value,
    expected: Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SidecarInput {
    names: Vec<String>,
    #[serde(default)]
    control_hex: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkspaceInput {
    workspace: String,
    setup: String,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OwnershipInput {
    owner: String,
    created: BTreeSet<String>,
    current: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrantInput {
    workspace: String,
    session_id: String,
    script_sha256: String,
    call_id: String,
    mode: String,
    attempt: Option<GrantAttempt>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrantAttempt {
    workspace: Option<String>,
    session_id: Option<String>,
    script_sha256: Option<String>,
    call_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputInput {
    stdout_bytes: usize,
    stderr_bytes: usize,
}

struct FixtureFiles {
    _temp: TempDir,
    roots: BTreeMap<String, PathBuf>,
}

impl FixtureFiles {
    fn new() -> Result<Self, Box<dyn Error>> {
        let temp = tempfile::tempdir()?;
        let mut roots = BTreeMap::new();
        for name in ["primary", "secondary", "outside"] {
            let path = temp.path().join(name);
            std::fs::create_dir_all(&path)?;
            roots.insert(name.to_owned(), std::fs::canonicalize(path)?);
        }
        let outside = roots.get("outside").unwrap().join("script.br");
        std::fs::write(outside, b"outside")?;
        Ok(Self { _temp: temp, roots })
    }

    fn root(&self, name: &str) -> Result<&Path, Box<dyn Error>> {
        self.roots
            .get(name)
            .map(PathBuf::as_path)
            .ok_or_else(|| format!("unknown fixture root '{name}'").into())
    }

    fn policy(&self, name: &str) -> Result<PathPolicy, Box<dyn Error>> {
        Ok(PathPolicy::new(self.root(name)?)?)
    }
}

#[derive(Debug)]
enum MockResult {
    Output(ScriptOutput),
    TimedOut,
    Cancelled,
}

#[derive(Debug)]
struct DeterministicRunner {
    result: MockResult,
    calls: AtomicUsize,
}

impl DeterministicRunner {
    fn new(result: MockResult) -> Self {
        Self {
            result,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl ScriptRunner for DeterministicRunner {
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.result {
            MockResult::Output(output) => Ok(output.clone().bounded(invocation.max_output_bytes)),
            MockResult::TimedOut => Ok(ScriptOutput {
                exit_code: None,
                stdout: Vec::new(),
                stderr: Vec::new(),
                truncated: false,
                timed_out: true,
            }),
            MockResult::Cancelled => Err(HermesError::Cancelled(
                "deterministic invocation cancelled".to_owned(),
            )),
        }
    }
}

async fn evaluate(case: &ContractCase, files: &FixtureFiles) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "sidecar_names" => evaluate_sidecar(case),
        "workspace" => evaluate_workspace(case, files),
        "ownership_record" | "ownership_current" | "ownership_drain" => evaluate_ownership(case),
        "approval" => evaluate_approval(case, files),
        "bounded_output" => evaluate_bounded_output(case, files).await,
        "timeout_cancel" => evaluate_timeout_cancel(files).await,
        other => Err(format!("unknown fixture kind '{other}'").into()),
    }
}

fn evaluate_sidecar(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    let input: SidecarInput = serde_json::from_value(case.input.clone())?;
    let mut names = input.names;
    for encoded in input.control_hex {
        names.push(String::from_utf8(hex::decode(encoded)?)?);
    }
    let outcomes: Vec<Value> = names
        .iter()
        .map(|name| match derive_sidecar_name(name) {
            Ok(derived) => {
                let digest = hex::encode(Sha256::digest(name.as_bytes()));
                let expected_hashed = format!("h{}", &digest[..63]);
                let raw = derived == *name;
                json!({
                    "accepted": true,
                    "raw_name": raw.then_some(derived.clone()),
                    "hashed": !raw,
                    "byte_len": derived.len(),
                    "digest_matches": (!raw).then_some(derived == expected_hashed),
                })
            }
            Err(_) => json!({"accepted": false}),
        })
        .collect();
    if case.name == "sidecar_long_siblings_distinct" {
        let first = derive_sidecar_name(&names[0])?;
        let second = derive_sidecar_name(&names[1])?;
        assert_ne!(first, second);
    }
    if case.name == "sidecar_hash_differs_from_short_name" {
        let hashed = derive_sidecar_name(&names[0])?;
        let short = derive_sidecar_name(&names[1])?;
        assert_ne!(hashed, short);
        assert_eq!(hashed.len(), 64);
        assert_eq!(short.len(), 1);
    }
    Ok(Value::Array(outcomes))
}

fn evaluate_workspace(case: &ContractCase, files: &FixtureFiles) -> Result<Value, Box<dyn Error>> {
    let input: WorkspaceInput = serde_json::from_value(case.input.clone())?;
    let policy = files.policy(&input.workspace)?;
    let target = match input.setup.as_str() {
        "in_workspace" => {
            write_harness_artifact(&policy, Path::new("script.br"), input.content.as_bytes())?;
            PathBuf::from("script.br")
        }
        "traversal" => PathBuf::from("../outside/script.br"),
        "symlink_escape" => {
            #[cfg(unix)]
            {
                create_outside_symlink(files, &input.workspace)?;
                PathBuf::from("link.br")
            }
            #[cfg(not(unix))]
            {
                return Ok(json!({"accepted": false}));
            }
        }
        "absolute_outside" => files.root("outside")?.join("script.br"),
        other => return Err(format!("unknown fixture setup '{other}'").into()),
    };
    let outcome = match resolve_and_read_script(&policy, &target) {
        Ok(script) => {
            let file_name = script
                .path()
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
            json!({
                "accepted": true,
                "sha256": script.sha256(),
                "byte_len": script.size_bytes(),
                "file_name": file_name,
            })
        }
        Err(_) => json!({"accepted": false}),
    };
    Ok(outcome)
}

#[cfg(unix)]
fn create_outside_symlink(files: &FixtureFiles, workspace: &str) -> Result<(), Box<dyn Error>> {
    let link = files.root(workspace)?.join("link.br");
    if std::fs::symlink_metadata(&link).is_ok() {
        return Ok(());
    }
    std::os::unix::fs::symlink(files.root("outside")?.join("script.br"), link)?;
    Ok(())
}

fn evaluate_ownership(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    let input: OwnershipInput = serde_json::from_value(case.input.clone())?;
    let mut ownership =
        ExecTabOwnership::with_registry(input.owner, Arc::new(TabOwnershipRegistry::default()))?;
    for target_id in input.created {
        ownership.record_created(target_id)?;
    }
    if let Some(current) = input.current {
        ownership.set_current(current);
    }
    match case.kind.as_str() {
        "ownership_drain" => Ok(json!({
            "drained": ownership.drain_owned_for_teardown(),
            "ownership": ownership,
        })),
        _ => Ok(serde_json::to_value(ownership)?),
    }
}

fn evaluate_approval(case: &ContractCase, files: &FixtureFiles) -> Result<Value, Box<dyn Error>> {
    let input: GrantInput = serde_json::from_value(case.input.clone())?;
    let request = ExecApprovalRequest::new(
        input.session_id,
        files.root(&input.workspace)?,
        input.script_sha256,
        "22".repeat(32),
        input.call_id,
    );
    let store = ExecGrantStore::default();
    let _grant = store.issue(request.clone())?;
    match input.mode.as_str() {
        "repeat" => {
            let first = store.consume(&request).is_ok();
            let second = store.consume(&request).is_ok();
            Ok(json!({
                "first_consumed": first,
                "second_consumed": second,
            }))
        }
        "changed" => {
            let attempt = input
                .attempt
                .ok_or("changed approval case requires an attempt")?;
            let changed = ExecApprovalRequest::new(
                attempt.session_id.unwrap_or(request.session_id),
                match attempt.workspace {
                    Some(workspace) => files.root(&workspace)?,
                    None => &request.canonical_workspace_root,
                },
                attempt.script_sha256.unwrap_or(request.script_sha256),
                request.invocation_sha256,
                attempt.call_id.unwrap_or(request.call_id),
            );
            Ok(json!({
                "first_consumed": store.consume(&changed).is_ok(),
                "second_consumed": Value::Null,
            }))
        }
        other => Err(format!("unknown approval fixture mode '{other}'").into()),
    }
}

async fn evaluate_bounded_output(
    case: &ContractCase,
    files: &FixtureFiles,
) -> Result<Value, Box<dyn Error>> {
    let input: OutputInput = serde_json::from_value(case.input.clone())?;
    let runner = DeterministicRunner::new(MockResult::Output(ScriptOutput::completed(
        Some(0),
        vec![b'o'; input.stdout_bytes],
        vec![b'e'; input.stderr_bytes],
    )));
    let invocation = ScriptInvocation::new(
        vec![OsString::from("fixture-program")],
        files.root("primary")?.to_path_buf(),
    );
    let output = runner.run(invocation).await?;
    Ok(json!({
        "outcome": "completed",
        "calls": runner.calls(),
        "retries": runner.calls().saturating_sub(1),
        "stdout_bytes": output.stdout.len(),
        "stderr_bytes": output.stderr.len(),
        "combined_output_bytes": output.stdout.len() + output.stderr.len(),
        "truncated": output.truncated,
        "timed_out": output.timed_out,
    }))
}

async fn evaluate_timeout_cancel(files: &FixtureFiles) -> Result<Value, Box<dyn Error>> {
    let mut outcomes = Vec::new();
    for result in [MockResult::TimedOut, MockResult::Cancelled] {
        let runner = Arc::new(DeterministicRunner::new(result));
        let invocation = ScriptInvocation::new(
            vec![OsString::from("fixture-program")],
            files.root("primary")?.to_path_buf(),
        );
        let result = runner.run(invocation).await;
        let outcome = match result {
            Ok(output) if output.timed_out => "timeout",
            Err(HermesError::Cancelled(_)) => "cancelled",
            _ => return Err("unexpected deterministic runner outcome".into()),
        };
        outcomes.push(json!({
            "outcome": outcome,
            "calls": runner.calls(),
            "retries": runner.calls().saturating_sub(1),
        }));
    }
    Ok(Value::Array(outcomes))
}

#[tokio::test]
async fn browser_exec_harness_contract_matches_every_golden_case_twice()
-> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/browser_exec_harness_contract.json"
    ))?;
    assert_eq!(fixture.family, "browser_exec_harness_contract");
    assert_eq!(
        fixture.upstream_sha,
        "1a58f0916756f0d91688f363e3fba24e8f45ae8e"
    );
    assert_ne!(fixture.description.trim(), "");
    assert!(fixture.description.contains("mock-only"));
    assert_eq!(fixture.cases.len(), 25);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let files = FixtureFiles::new()?;
    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case, &files).await?;
        let second = evaluate(case, &files).await?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected outcome");
    }
    assert_eq!(MAX_EXEC_OUTPUT_BYTES, 64 * 1024);
    Ok(())
}

#[test]
fn concurrent_owners_cannot_claim_or_double_close_the_same_target() {
    let registry = Arc::new(TabOwnershipRegistry::default());
    let mut owner_a = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
    let mut owner_b = ExecTabOwnership::with_registry("owner-b", Arc::clone(&registry)).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let after_claim = Arc::new(std::sync::Barrier::new(2));
    let (a_result, b_result) = std::thread::scope(|scope| {
        let a_task = {
            let barrier = Arc::clone(&barrier);
            let after_claim = Arc::clone(&after_claim);
            scope.spawn(move || {
                barrier.wait();
                let claimed = owner_a.record_created("shared-target").is_ok();
                after_claim.wait();
                let manual_close = owner_a.remove_created("shared-target");
                let double_close = owner_a.remove_created("shared-target");
                (claimed, manual_close, double_close)
            })
        };
        let b_task = {
            let barrier = Arc::clone(&barrier);
            let after_claim = Arc::clone(&after_claim);
            scope.spawn(move || {
                barrier.wait();
                let claimed = owner_b.record_created("shared-target").is_ok();
                after_claim.wait();
                let foreign_close = owner_b.remove_created("shared-target");
                (claimed, foreign_close, owner_b.drain_owned_for_teardown())
            })
        };
        (a_task.join().unwrap(), b_task.join().unwrap())
    });
    assert_ne!(a_result.0, b_result.0, "exactly one owner may claim");
    assert_eq!(a_result.0, a_result.1, "A closes only if it owns");
    assert_eq!(b_result.0, b_result.1, "B closes only if it owns");
    assert!(!a_result.2, "manual close cannot be repeated");
    assert!(b_result.2.is_empty(), "manual close leaves no teardown");
    assert_eq!(usize::from(a_result.1) + usize::from(b_result.1), 1);
}
