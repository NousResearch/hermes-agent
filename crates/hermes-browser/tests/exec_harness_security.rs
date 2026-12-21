//! Real-process and production-registry coverage for the browser exec harness.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::ffi::OsString;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(target_os = "linux")]
use std::time::Duration;

use async_trait::async_trait;
use hermes_browser::exec_harness::{
    BrowserExecTool, ExecApprovalGate, MAX_EXEC_OUTPUT_BYTES, ScriptInvocation, ScriptOutput,
    ScriptRunner, TokioScriptRunner, pin_working_dir, write_harness_artifact,
};
#[cfg(target_os = "linux")]
use hermes_browser::exec_harness::{materialize_approved_script, resolve_and_read_script};
use hermes_core::{
    ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope, SessionId,
};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
#[cfg(target_os = "linux")]
use hermes_tools::ToolRegistry;
use hermes_tools::{Tool, ToolContext};
use serde_json::{Map, Value, json};
use tempfile::TempDir;

fn context(root: &Path, call_id: Option<&str>) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        workspace_root: root.to_path_buf(),
        hermes_home: home.clone(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Yolo,
            ..ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: SessionId::generate(),
        call_id: call_id.map(str::to_owned),
        secrets: Arc::new(SecretScope::in_memory()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
    }
}

#[derive(Debug, Default)]
struct UnboundedRunner {
    invocations: Mutex<Vec<ScriptInvocation>>,
}

#[async_trait]
impl ScriptRunner for UnboundedRunner {
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        self.invocations.lock().unwrap().push(invocation);
        Ok(ScriptOutput::completed(
            Some(0),
            vec![b'o'; MAX_EXEC_OUTPUT_BYTES.saturating_mul(2)],
            vec![b'e'; 128],
        ))
    }
}

#[cfg(target_os = "linux")]
fn registry_with(tool: Arc<BrowserExecTool>) -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry.register(tool as Arc<dyn Tool>);
    registry
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn registry_executes_only_prepared_authoritative_call_once() {
    let directory = TempDir::new().unwrap();
    std::fs::write(directory.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    let runner = Arc::new(UnboundedRunner::default());
    let tool = Arc::new(BrowserExecTool::new(
        Arc::clone(&runner) as Arc<dyn ScriptRunner>,
        Arc::new(ExecApprovalGate::default()),
    ));
    let registry = registry_with(Arc::clone(&tool));
    let args = json!({"script": "run.sh", "max_output_bytes": 128});
    let mut ctx = context(directory.path(), Some("call-one"));

    let error = registry
        .execute("browser_exec", args.clone(), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    let prepared = tool
        .prepare_approval(&args, &ctx)
        .unwrap()
        .expect("browser exec must prepare a grant");
    assert_eq!(
        prepared.summary_fields["script_sha256"]
            .as_str()
            .map(str::len),
        Some(64)
    );
    assert_eq!(prepared.summary_fields["env_keys"], json!([]));
    prepared.grant.issue().unwrap();

    ctx.call_id = Some("call-two".to_owned());
    let error = registry
        .execute("browser_exec", args.clone(), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    ctx.call_id = None;
    let error = registry
        .execute("browser_exec", args.clone(), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    ctx.call_id = Some("call-one".to_owned());
    let result = registry
        .execute("browser_exec", args.clone(), &ctx)
        .await
        .unwrap();
    assert_eq!(result.metadata["combined_output_bytes"], 128);
    assert_eq!(result.metadata["truncated"], true);
    let materialized_path = {
        let mut invocations = runner.invocations.lock().unwrap();
        assert_eq!(invocations.len(), 1);
        assert!(
            invocations[0].argv[0]
                .to_string_lossy()
                .starts_with("/proc/self/fd/")
        );
        assert!(invocations[0].cwd.starts_with("/proc/self/fd"));
        let path = PathBuf::from(invocations[0].argv[0].clone());
        invocations.clear();
        path
    };
    assert!(!materialized_path.exists());
    drop(prepared);

    let error = registry
        .execute("browser_exec", args, &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn swapped_and_unlinked_workspace_file_still_executes_sealed_bytes() {
    let directory = TempDir::new().unwrap();
    let script = directory.path().join("run.sh");
    std::fs::write(&script, "#!/bin/sh\nprintf approved").unwrap();
    let tool = Arc::new(BrowserExecTool::with_tokio_runner(Arc::new(
        ExecApprovalGate::default(),
    )));
    let registry = registry_with(Arc::clone(&tool));
    let args = json!({"script": "run.sh"});
    let ctx = context(directory.path(), Some("snapshot-call"));
    let prepared = tool.prepare_approval(&args, &ctx).unwrap().unwrap();
    let expected_hash = prepared.summary_fields["script_sha256"].clone();
    prepared.grant.issue().unwrap();
    std::fs::remove_file(&script).unwrap();
    std::fs::write(&script, "#!/bin/sh\nprintf swapped").unwrap();

    let result = registry.execute("browser_exec", args, &ctx).await.unwrap();
    assert!(!result.is_error);
    assert_eq!(result.metadata["stdout"], "approved");
    assert_eq!(result.metadata["script_sha256"], expected_hash);
    drop(prepared);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn resolved_snapshot_is_redacted_and_memfd_is_sealed() {
    use std::os::unix::fs::MetadataExt as _;

    let directory = TempDir::new().unwrap();
    let policy = hermes_security::PathPolicy::new(directory.path()).unwrap();
    let path = directory.path().join("run.sh");
    std::fs::write(&path, b"original-secret").unwrap();
    let script = resolve_and_read_script(&policy, Path::new("run.sh")).unwrap();
    assert_eq!(script.path(), path);
    assert_eq!(script.bytes(), b"original-secret");
    assert_eq!(script.size_bytes(), 15);
    assert_eq!(script.sha256().len(), 64);
    let debug = format!("{script:?}");
    assert!(debug.contains("byte_len"));
    assert!(!debug.contains("original-secret"));
    assert!(!debug.contains("source_file"));

    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"swapped").unwrap();
    let materialized = materialize_approved_script(&script).unwrap();
    let materialized_path = materialized.path().to_path_buf();
    assert!(materialized_path.starts_with("/proc/self/fd/"));
    assert_eq!(
        std::fs::read(&materialized_path).unwrap(),
        b"original-secret"
    );
    match std::fs::OpenOptions::new()
        .write(true)
        .open(&materialized_path)
    {
        Err(error) => {
            assert!(
                matches!(error.raw_os_error(), Some(1 | 13 | 26)),
                "sealed memfd write open returned {error}"
            );
        }
        Ok(mut file) => {
            use std::io::Write as _;

            let write_err = file.write_all(b"tampered").unwrap_err();
            assert_eq!(
                write_err.raw_os_error(),
                Some(1),
                "sealed memfd write must fail with EPERM, got {write_err}"
            );
            let trunc_err = file.set_len(0).unwrap_err();
            assert_eq!(
                trunc_err.raw_os_error(),
                Some(1),
                "sealed memfd truncate must fail with EPERM, got {trunc_err}"
            );
        }
    }
    assert_eq!(
        std::fs::read(&materialized_path).unwrap(),
        b"original-secret"
    );

    let before_meta = std::fs::metadata(&materialized_path).unwrap();
    let before_identity = (before_meta.dev(), before_meta.ino());
    drop(materialized);
    match std::fs::metadata(&materialized_path) {
        Err(_) => {}
        Ok(after_meta) => assert_ne!(
            (after_meta.dev(), after_meta.ino()),
            before_identity,
            "closed sealed memfd path still refers to the original kernel object"
        ),
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn changed_argv_cwd_environment_timeout_or_cap_is_rejected() {
    let directory = TempDir::new().unwrap();
    std::fs::create_dir(directory.path().join("sub")).unwrap();
    std::fs::write(directory.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    let runner = Arc::new(UnboundedRunner::default());
    let tool = Arc::new(BrowserExecTool::new(
        Arc::clone(&runner) as Arc<dyn ScriptRunner>,
        Arc::new(ExecApprovalGate::default()),
    ));
    let registry = registry_with(Arc::clone(&tool));
    let approved = json!({
        "script": "run.sh",
        "script_args": ["approved"],
        "cwd": ".",
        "env": {"APPROVED": "one"},
        "timeout_secs": 30,
        "max_output_bytes": 1024
    });
    let changed = [
        json!({"script_args": ["changed"]}),
        json!({"cwd": "sub"}),
        json!({"env": {"APPROVED": "changed"}}),
        json!({"timeout_secs": 31}),
        json!({"max_output_bytes": 2048}),
    ];
    for (index, change) in changed.into_iter().enumerate() {
        let mut args = approved.clone();
        args.as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        let call_id = format!("changed-invocation-{index}");
        let ctx = context(directory.path(), Some(&call_id));
        let prepared = tool.prepare_approval(&approved, &ctx).unwrap().unwrap();
        prepared.grant.issue().unwrap();

        let error = registry
            .execute("browser_exec", args.clone(), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message)
                if message.contains("approved argument digest")),
            "{args}: {error}"
        );
        drop(prepared);
    }
    assert!(runner.invocations.lock().unwrap().is_empty());
}

#[tokio::test]
async fn validation_rejects_spoofed_id_nulls_and_oversized_environment() {
    let directory = TempDir::new().unwrap();
    let tool = BrowserExecTool::new(
        Arc::new(UnboundedRunner::default()),
        ExecApprovalGate::default(),
    );
    let ctx = context(directory.path(), Some("validation-call"));
    let invalid = vec![
        json!({"script": "run.sh", "call_id": "model-chosen"}),
        json!({"script": null}),
        json!({"script": "run.sh", "cwd": null}),
        json!({"script": "run.sh", "timeout_secs": null}),
        json!({"script": "run.sh", "max_output_bytes": null}),
        json!({"script": "run.sh", "env": {"LARGE": "x".repeat(4097)}}),
    ];
    let oversized: Map<String, Value> = (0..40)
        .map(|index| (format!("KEY_{index}"), Value::String("x".repeat(1000))))
        .collect();
    let mut invalid = invalid;
    invalid.push(json!({"script": "run.sh", "env": oversized}));
    for args in invalid {
        let error = tool.prepare_approval(&args, &ctx).unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    let schema = tool.parameters_schema();
    assert!(schema["properties"].get("call_id").is_none());
    assert_eq!(schema["properties"]["script"]["minLength"], 1);
    let error = tool
        .prepare_approval(
            &json!({"script": "run.sh", "code": "print('legacy')"}),
            &ctx,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "unknown browser_exec argument 'code' (Rust harness accepts 'script' paths, not inline Python code)"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn pinned_directory_and_artifact_negative_paths_fail_closed() {
    let directory = TempDir::new().unwrap();
    let policy = hermes_security::PathPolicy::new(directory.path()).unwrap();
    std::fs::write(directory.path().join("file"), b"x").unwrap();
    assert!(pin_working_dir(&policy, Path::new("file")).is_err());
    assert!(write_harness_artifact(&policy, Path::new("../escape"), b"x").is_err());
    #[cfg(target_os = "linux")]
    {
        let pinned = pin_working_dir(&policy, Path::new(".")).unwrap();
        let command_path = pinned.command_path().unwrap();
        assert!(command_path.starts_with("/proc/self/fd"));
        assert_eq!(std::fs::read_link(command_path).unwrap(), policy.root());
    }
    #[cfg(unix)]
    {
        let outside = TempDir::new().unwrap();
        std::fs::write(outside.path().join("artifact"), b"outside").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("artifact"),
            directory.path().join("link"),
        )
        .unwrap();
        assert!(write_harness_artifact(&policy, Path::new("link"), b"x").is_err());
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug, Default)]
struct CountingRunner {
    calls: AtomicUsize,
}

#[cfg(target_os = "linux")]
#[async_trait]
impl ScriptRunner for CountingRunner {
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        TokioScriptRunner::new().run(invocation).await
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn real_output_cap_and_clean_environment_are_enforced() {
    let directory = TempDir::new().unwrap();
    let runner = TokioScriptRunner::new();
    let output_script =
        "i=0; while [ $i -lt 9000 ]; do printf 12345678; printf 12345678 >&2; i=$((i+1)); done";
    let invocation = ScriptInvocation::new(
        vec![
            OsString::from("/bin/sh"),
            OsString::from("-c"),
            OsString::from(output_script),
        ],
        directory.path().to_path_buf(),
    );
    let output = runner.run(invocation).await.unwrap();
    assert_eq!(output.exit_code, Some(0));
    assert_eq!(
        output.stdout.len() + output.stderr.len(),
        MAX_EXEC_OUTPUT_BYTES
    );
    assert!(output.truncated);
    assert!(!output.timed_out);

    let mut environment = ScriptInvocation::new(
        vec![OsString::from("/usr/bin/env")],
        directory.path().to_path_buf(),
    );
    environment.env_allowlist = vec![(OsString::from("ROW48_VISIBLE"), OsString::from("approved"))];
    let output = runner.run(environment).await.unwrap();
    assert_eq!(output.stdout, b"ROW48_VISIBLE=approved\n");
    assert_eq!(output.exit_code, Some(0));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn relative_tmpdir_does_not_affect_sealed_execution() {
    const CHILD: &str = "HERMES_ROW48_RELATIVE_TMPDIR_CHILD";
    const ROOT: &str = "HERMES_ROW48_RELATIVE_TMPDIR_ROOT";

    let owned_directory;
    let root = if let Some(root) = std::env::var_os(ROOT) {
        PathBuf::from(root)
    } else {
        owned_directory = TempDir::new().unwrap();
        owned_directory.path().to_path_buf()
    };
    if std::env::var_os(CHILD).is_none() {
        std::fs::write(
            root.join("run.sh"),
            "#!/bin/sh\nprintf approved\nprintf child > relative-tmpdir.out\n",
        )
        .unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("relative_tmpdir_does_not_affect_sealed_execution")
            .arg("--exact")
            .arg("--nocapture")
            .current_dir(&root)
            .env(CHILD, "1")
            .env(ROOT, &root)
            .env("TMPDIR", "relative-tmp")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "relative-TMPDIR child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(root.join("relative-tmpdir.out")).unwrap(),
            "child"
        );
        return;
    }

    let tool = Arc::new(BrowserExecTool::with_tokio_runner(Arc::new(
        ExecApprovalGate::default(),
    )));
    let registry = registry_with(Arc::clone(&tool));
    let args = json!({"script": "run.sh"});
    let ctx = context(&root, Some("relative-tmpdir-call"));
    let prepared = tool.prepare_approval(&args, &ctx).unwrap().unwrap();
    prepared.grant.issue().unwrap();
    let result = registry.execute("browser_exec", args, &ctx).await.unwrap();
    assert!(!result.is_error);
    assert_eq!(result.metadata["stdout"], "approved");
    assert_eq!(
        std::fs::read_to_string(root.join("relative-tmpdir.out")).unwrap(),
        "child"
    );
    drop(prepared);
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn real_spawn_failure_and_timeout_do_not_retry() {
    let directory = TempDir::new().unwrap();
    let runner = CountingRunner::default();
    let missing = ScriptInvocation::new(
        vec![directory.path().join("missing").into_os_string()],
        directory.path().to_path_buf(),
    );
    assert!(runner.run(missing).await.is_err());
    assert_eq!(runner.calls.load(Ordering::SeqCst), 1);

    let pid_file = directory.path().join("child.pid");
    let mut timed = ScriptInvocation::new(
        vec![
            OsString::from("/bin/sh"),
            OsString::from("-c"),
            OsString::from("sleep 30 & child=$!; printf '%s' \"$child\" > \"$1\"; wait"),
            OsString::from("sh"),
            pid_file.clone().into_os_string(),
        ],
        directory.path().to_path_buf(),
    );
    timed.timeout = Duration::from_millis(500);
    let output = runner.run(timed).await.unwrap();
    assert!(output.timed_out);
    assert_eq!(runner.calls.load(Ordering::SeqCst), 2);
    let pid = read_pid_file(&pid_file).await;
    wait_for_process_exit(&pid).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn normal_exit_kills_background_process_group_descendants() {
    let directory = TempDir::new().unwrap();
    let pid_file = directory.path().join("child.pid");
    let invocation = ScriptInvocation::new(
        vec![
            OsString::from("/bin/sh"),
            OsString::from("-c"),
            OsString::from("sleep 30 & child=$!; printf '%s' \"$child\" > \"$1\"; exit 0"),
            OsString::from("sh"),
            pid_file.clone().into_os_string(),
        ],
        directory.path().to_path_buf(),
    );
    let output = TokioScriptRunner::new().run(invocation).await.unwrap();
    assert_eq!(output.exit_code, Some(0));
    assert!(!output.timed_out);
    let pid = read_pid_file(&pid_file).await;
    wait_for_process_exit(&pid).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn dropping_real_runner_future_kills_process_group() {
    let directory = TempDir::new().unwrap();
    let pid_file = directory.path().join("child.pid");
    let mut invocation = ScriptInvocation::new(
        vec![
            OsString::from("/bin/sh"),
            OsString::from("-c"),
            OsString::from("sleep 30 & child=$!; printf '%s' \"$child\" > \"$1\"; wait"),
            OsString::from("sh"),
            pid_file.clone().into_os_string(),
        ],
        directory.path().to_path_buf(),
    );
    invocation.timeout = Duration::from_secs(30);
    let task = tokio::spawn(async move { TokioScriptRunner::new().run(invocation).await });
    let pid = read_pid_file(&pid_file).await;
    task.abort();
    let _ = task.await;
    wait_for_process_exit(&pid).await;
}

#[cfg(target_os = "linux")]
async fn read_pid_file(path: &Path) -> String {
    for _ in 0..250 {
        if let Ok(pid) = std::fs::read_to_string(path)
            && !pid.trim().is_empty()
        {
            return pid;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("child pid file {} was not created", path.display());
}

#[cfg(target_os = "linux")]
fn process_is_live(pid: &str) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    !stat
        .rsplit_once(") ")
        .is_some_and(|(_, tail)| tail.starts_with('Z'))
}

#[cfg(target_os = "linux")]
async fn wait_for_process_exit(pid: &str) {
    for _ in 0..100 {
        if !process_is_live(pid) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("process {pid} survived process-group teardown");
}

#[cfg(not(target_os = "linux"))]
#[tokio::test]
async fn unsupported_platform_fails_closed() {
    let directory = TempDir::new().unwrap();
    let invocation = ScriptInvocation::new(
        vec![OsString::from("unused")],
        directory.path().to_path_buf(),
    );
    let error = TokioScriptRunner::new().run(invocation).await.unwrap_err();
    assert!(matches!(error, HermesError::Security(_)));
    let policy = hermes_security::PathPolicy::new(directory.path()).unwrap();
    assert!(pin_working_dir(&policy, Path::new(".")).is_err());
}
