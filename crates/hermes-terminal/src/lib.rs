//! `hermes-terminal`: safe, bounded foreground and background command execution.
//!
//! The crate provides a local `sh -c` backend, hardened Docker/SSH/Kubernetes
//! adapters, bounded head-and-tail output capture, and a background process
//! registry that broadcasts completion events.

#![forbid(unsafe_code)]

use hermes_security::boundary::Knowledge;

pub mod adapters;
pub mod background;
pub mod bounded;
pub mod local;
pub mod machines;
mod process_group;
pub mod types;
pub mod verify;

pub use adapters::{
    DEFAULT_DOCKER_MEMORY_MB, DEFAULT_DOCKER_MOUNT_TARGET, DEFAULT_DOCKER_PIDS_LIMIT,
    DEFAULT_KUBERNETES_NAMESPACE, DEFAULT_KUBERNETES_POD, DockerTerminal, KubernetesTerminal,
    MAX_DOCKER_MEMORY_MB, MAX_DOCKER_PIDS_LIMIT, MIN_DOCKER_MEMORY_MB, MIN_DOCKER_PIDS_LIMIT,
    SshTerminal, backend_from_config,
};
pub use background::{BackgroundProcessRegistry, DEFAULT_BG_TIMEOUT_SECS};
pub use bounded::{TRUNCATION_MARKER, build_clean_env, capture_bounded, try_build_clean_env};
pub use local::{DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, LocalTerminal, MAX_TIMEOUT_SECS};
pub use machines::{MAX_REGISTERED_MACHINES, MachineBinding, MachineRegistry, MachineSpec};
pub use process_group::{kill_optional_process_group, wait_and_cleanup_group};
pub use types::{
    BackgroundProcessInfo, ExecOutput, ExecRequest, PinnedCwd, ProcessCompletionEvent,
    ProcessState, TerminalBackend,
};
pub use verify::{
    ComposeServiceStatus, MAX_COMPOSE_PS_INPUT_BYTES, MAX_COMPOSE_SERVICES, MAX_READINESS_ATTEMPTS,
    MAX_READINESS_INTERVAL, MAX_READINESS_REQUEST_TIMEOUT, MAX_READINESS_URL_BYTES,
    MAX_VERIFY_ARG_BYTES, MAX_VERIFY_ARGS, MAX_VERIFY_NAME_BYTES, MAX_VERIFY_OUTPUT_BYTES,
    MAX_VERIFY_TIMEOUT, MIN_READINESS_ATTEMPTS, MIN_READINESS_INTERVAL,
    MIN_READINESS_REQUEST_TIMEOUT, MIN_VERIFY_TIMEOUT, ReadinessConfig, ReadinessProbe,
    VerifyError, VerifyPhase, VerifyPhaseResult, VerifyRecipe, compose_ps_recipe,
    parse_compose_ps_output, poll_readiness_with, run_verify_phase, validate_readiness_url,
};

/// Converts a caller's optional live availability probe into boundary knowledge.
///
/// `None` means the backend was not probed, so the backend's own default applies.
/// `Some(true)` marks availability verified for this call and `Some(false)` marks
/// the backend unavailable without any fallback.
#[must_use]
pub fn availability_from_probe(available: Option<bool>) -> Option<Knowledge> {
    match available {
        Some(true) => Some(Knowledge::Verified),
        Some(false) => Some(Knowledge::Unavailable),
        None => None,
    }
}

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Duration;

    use hermes_core::{HermesError, TerminalBackendKind, TerminalConfig};
    use tempfile::{TempDir, tempdir};
    use time::OffsetDateTime;
    use tokio::sync::broadcast;

    use super::*;

    fn request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    fn local_terminal(directory: &TempDir) -> LocalTerminal {
        LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 8192)
    }

    async fn next_completion(
        receiver: &mut broadcast::Receiver<ProcessCompletionEvent>,
    ) -> ProcessCompletionEvent {
        tokio::time::timeout(Duration::from_secs(6), receiver.recv())
            .await
            .expect("timed out waiting for completion event")
            .expect("completion broadcast channel closed")
    }

    #[cfg(unix)]
    async fn read_spawned_pid(path: &std::path::Path) -> u32 {
        for _ in 0..50 {
            if let Ok(raw) = std::fs::read_to_string(path)
                && let Ok(pid) = raw.trim().parse::<u32>()
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "child did not publish its background PID at {}",
            path.display()
        );
    }

    #[cfg(unix)]
    fn process_is_not_running(pid: u32) -> bool {
        let pid = pid.to_string();
        let alive = std::process::Command::new("kill")
            .arg("-0")
            .arg(&pid)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !alive {
            return true;
        }
        std::process::Command::new("ps")
            .args(["-o", "stat=", "-p"])
            .arg(&pid)
            .output()
            .is_ok_and(|output| {
                !output.status.success()
                    || String::from_utf8_lossy(&output.stdout)
                        .trim()
                        .starts_with('Z')
            })
    }

    #[cfg(unix)]
    async fn assert_process_terminated(pid: u32) {
        for _ in 0..50 {
            if process_is_not_running(pid) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("process {pid} remained alive after its group was terminated");
    }

    #[test]
    fn crate_defaults_are_sane() {
        assert_ne!(CRATE_VERSION, "");
        assert_eq!(DEFAULT_TIMEOUT_SECS, 120);
        assert_eq!(DEFAULT_MAX_OUTPUT_BYTES, 256 * 1024);
        let req = ExecRequest::default();
        assert_eq!(req.command, "");
        assert!(req.cwd.is_none());
        assert_eq!(req.env.len(), 0);
    }

    #[test]
    fn capture_bounded_short_input_is_unchanged() {
        let (captured, truncated) = capture_bounded(b"hello", 32);
        assert_eq!(captured, "hello");
        assert!(!truncated);
    }

    #[test]
    fn capture_bounded_keeps_head_and_tail() {
        let input = b"HEAD-abcdefghijklmnopqrstuvwxyz-TAIL";
        let (captured, truncated) = capture_bounded(input, 16);
        assert!(truncated);
        assert!(captured.starts_with("HEAD"));
        assert!(captured.ends_with("TAIL"));
        assert!(captured.contains(TRUNCATION_MARKER));
        assert!(!captured.contains("mnop"));
    }

    #[test]
    fn capture_bounded_preserves_utf8_boundaries() {
        let input = "é".repeat(20);
        let (captured, truncated) = capture_bounded(input.as_bytes(), 11);
        assert!(truncated);
        assert!(captured.contains(TRUNCATION_MARKER));
        assert!(!captured.contains('\u{fffd}'));
        assert!(std::str::from_utf8(captured.as_bytes()).is_ok());
    }

    #[test]
    fn capture_bounded_zero_limit_returns_marker_only() {
        let (captured, truncated) = capture_bounded(b"abc", 0);
        assert!(truncated);
        assert_eq!(captured, TRUNCATION_MARKER);
    }

    #[test]
    fn bounded_buffer_keeps_tail_across_chunks() {
        let mut buffer = bounded::BoundedBuffer::new(10);
        buffer.push(b"0123456789");
        buffer.push(b"abcdefghij");
        assert!(buffer.is_truncated());
        let captured = buffer.finish();
        assert!(captured.starts_with("01234"));
        assert!(captured.ends_with("fghij"));
        assert!(captured.contains(TRUNCATION_MARKER));
    }

    #[test]
    fn build_clean_env_honors_safe_values_without_normalizing_invalid_entries() {
        let mut extra = BTreeMap::new();
        extra.insert("PATH".to_owned(), "/custom/bin".to_owned());
        extra.insert("PA\0TH".to_owned(), "/smuggled/bin".to_owned());
        extra.insert("SUDO_\0ASKPASS".to_owned(), "/smuggled.sh".to_owned());
        extra.insert("HERMES_EXPLICIT_TOKEN".to_owned(), "secret".to_owned());
        extra.insert("RUST_LOG".to_owned(), "debug".to_owned());
        extra.insert("NO_COLOR".to_owned(), "1".to_owned());
        let env = build_clean_env(&extra);
        assert!(
            !env.iter()
                .any(|(key, value)| key == "PATH" && value == "/custom/bin")
        );
        assert!(!env.iter().any(|(key, _)| key.contains('\0')));
        assert!(!env.iter().any(|(key, _)| key == "HERMES_EXPLICIT_TOKEN"));
        assert!(
            env.iter()
                .any(|(key, value)| key == "RUST_LOG" && value == "debug")
        );
        assert!(
            env.iter()
                .any(|(key, value)| key == "NO_COLOR" && value == "1")
        );
    }

    #[test]
    fn checked_clean_env_rejects_nul_smuggling_and_nul_values() {
        for (key, value) in [
            ("PA\0TH", "/smuggled/bin"),
            ("SUDO_\0ASKPASS", "/smuggled.sh"),
            ("SAFE_KEY", "before\0after"),
        ] {
            let mut extra = BTreeMap::new();
            extra.insert(key.to_owned(), value.to_owned());
            assert!(try_build_clean_env(&extra).is_err(), "accepted {key:?}");
        }
    }

    #[test]
    fn build_clean_env_strips_loader_hooks_from_explicit_overrides() {
        let mut extra = BTreeMap::new();
        extra.insert("LD_PRELOAD".to_owned(), "/tmp/plugin.so".to_owned());
        extra.insert("ld_library_path".to_owned(), "/tmp/loader-path".to_owned());
        extra.insert(
            "DYLD_INSERT_LIBRARIES".to_owned(),
            "/tmp/injected.dylib".to_owned(),
        );
        extra.insert(
            "dyld_framework_path".to_owned(),
            "/tmp/frameworks".to_owned(),
        );
        extra.insert("BASH_ENV".to_owned(), "/tmp/bash-env".to_owned());
        extra.insert(
            "NODE_OPTIONS".to_owned(),
            "--require /tmp/hook.js".to_owned(),
        );
        extra.insert("SAFE_APP_SETTING".to_owned(), "enabled".to_owned());

        let env = build_clean_env(&extra);
        for (key, _) in &env {
            for blocked in ["LD_PRELOAD", "LD_LIBRARY_PATH", "BASH_ENV", "NODE_OPTIONS"] {
                assert!(!key.eq_ignore_ascii_case(blocked), "leaked {key}");
            }
            let has_dyld_prefix = key
                .get(..5)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("DYLD_"));
            assert!(!has_dyld_prefix, "leaked {key}");
        }
        assert!(
            env.iter()
                .any(|(key, value)| key == "SAFE_APP_SETTING" && value == "enabled")
        );
    }

    #[test]
    fn build_clean_env_skips_invalid_explicit_keys() {
        let mut extra = BTreeMap::new();
        extra.insert(String::new(), "empty".to_owned());
        extra.insert("A=B".to_owned(), "invalid".to_owned());
        extra.insert("BAD KEY".to_owned(), "invalid".to_owned());
        extra.insert("BAD\nKEY".to_owned(), "invalid".to_owned());
        extra.insert("NUL_VALUE".to_owned(), "bad\0value".to_owned());
        extra.insert("VALID_KEY".to_owned(), "ok".to_owned());
        let env = build_clean_env(&extra);
        assert!(env.iter().any(|(key, _)| key == "VALID_KEY"));
        assert!(
            env.iter()
                .all(|(key, value)| !key.is_empty() && key != "A=B" && !value.contains('\0'))
        );
        assert!(!env.iter().any(|(key, _)| key.contains(char::is_whitespace)));
    }

    #[test]
    fn build_clean_env_does_not_inherit_secret_like_names() {
        let env = build_clean_env(&BTreeMap::new());
        for (key, _) in env {
            let upper = key.to_ascii_uppercase();
            for fragment in ["TOKEN", "SECRET", "PASSWORD", "API_KEY", "AUTH"] {
                assert!(!upper.contains(fragment), "unexpected inherited key {key}");
            }
        }
    }

    #[tokio::test]
    async fn local_success_captures_stdout() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let output = terminal.execute(&request("printf 'hello'")).await.unwrap();
        assert_eq!(terminal.kind(), TerminalBackendKind::Local);
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "hello");
        assert_eq!(output.stderr, "");
        assert!(!output.truncated);
        assert!(!output.timed_out);
    }

    #[tokio::test]
    async fn local_exit_code_and_stderr_are_preserved() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let output = terminal
            .execute(&request("printf 'oops' >&2; exit 7"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 7);
        assert_eq!(output.stderr, "oops");
    }

    #[tokio::test]
    async fn local_uses_requested_working_directory() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let output = terminal.execute(&request("pwd")).await.unwrap();
        let expected = std::fs::canonicalize(directory.path()).unwrap();
        let actual = std::fs::canonicalize(PathBuf::from(output.stdout.trim())).unwrap();
        assert_eq!(actual, expected);
    }

    #[tokio::test]
    async fn local_passes_explicit_environment() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let mut req = request("printf '%s' \"$SAFE_TEST_VALUE\"");
        req.env
            .insert("SAFE_TEST_VALUE".to_owned(), "env-ok".to_owned());
        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.stdout, "env-ok");
    }

    #[tokio::test]
    async fn local_rejects_invalid_or_dangerous_explicit_environment() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        for (key, value) in [
            ("PA\0TH", "/smuggled/bin"),
            ("SUDO_\0ASKPASS", "/smuggled.sh"),
            ("path", "/smuggled/bin"),
            ("GIT_CONFIG_COUNT", "1"),
            ("SAFE_VALUE", "bad\0value"),
        ] {
            let mut req = request("printf should-not-run");
            req.env.insert(key.to_owned(), value.to_owned());
            assert!(terminal.execute(&req).await.is_err(), "accepted {key:?}");
        }
    }

    #[tokio::test]
    async fn local_timeout_kills_child() {
        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 1, 4096);
        let output = tokio::time::timeout(
            Duration::from_secs(6),
            terminal.execute(&request("sleep 20")),
        )
        .await
        .expect("local timeout test hung")
        .unwrap();
        assert!(output.timed_out);
        assert_eq!(output.exit_code, -1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_timeout_kills_background_grandchildren_and_closes_readers() {
        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 1, 4096);
        let output = tokio::time::timeout(
            Duration::from_secs(6),
            terminal.execute(&request("sleep 60 & echo $!; wait")),
        )
        .await
        .expect("grandchild timeout test hung")
        .unwrap();
        assert!(output.timed_out);
        let pid = output.stdout.trim().parse::<u32>().unwrap();
        assert_process_terminated(pid).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancelling_local_execution_kills_background_grandchildren() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let pid_path = directory.path().join("grandchild.pid");
        let mut req = request("sleep 60 & echo $! > grandchild.pid; wait");
        req.cwd = Some(directory.path().to_path_buf());
        let execution = tokio::spawn(async move { terminal.execute(&req).await });
        let pid = read_spawned_pid(&pid_path).await;

        execution.abort();
        let join_result = execution.await;
        assert!(join_result.is_err_and(|error| error.is_cancelled()));
        assert_process_terminated(pid).await;
    }

    #[tokio::test]
    async fn local_output_truncation_keeps_head_and_tail() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let mut req = request("printf 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'");
        req.max_output_bytes = Some(20);
        let output = terminal.execute(&req).await.unwrap();
        assert!(output.truncated);
        assert!(output.stdout.starts_with("ABCDEFGHIJ"));
        assert!(output.stdout.ends_with("0123456789"));
        assert!(output.stdout.contains(TRUNCATION_MARKER));
        assert!(!output.stdout.contains("KLMNOP"));
    }

    #[tokio::test]
    async fn local_missing_command_returns_shell_exit_code() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let output = terminal
            .execute(&request(
                "definitely-missing-hermes-command-987654 2>/dev/null",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 127);
        assert!(!output.timed_out);
    }

    #[tokio::test]
    async fn background_spawn_list_get_and_completion_preview() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry.spawn(request("printf 'bg-ok'")).unwrap();
        assert_ne!(id, "");
        assert_eq!(registry.list().len(), 1);
        let info = registry.get(&id).expect("process snapshot missing");
        assert_eq!(info.id, id);
        assert_eq!(info.command, "printf 'bg-ok'");
        assert_eq!(info.cwd, directory.path());

        let event = next_completion(&mut receiver).await;
        assert_eq!(event.id, id);
        let completed = registry.get(&id).expect("completed process missing");
        assert_eq!(completed.state, ProcessState::Exited { exit_code: 0 });
        assert!(completed.output_preview.contains("bg-ok"));
        assert!(completed.finished_at.is_some());
    }

    #[tokio::test]
    async fn background_completion_event_reports_exit_and_tail() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry
            .spawn(request("printf 'tail-marker'; exit 3"))
            .unwrap();
        let event = next_completion(&mut receiver).await;
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::Exited { exit_code: 3 });
        assert_eq!(event.command, "printf 'tail-marker'; exit 3");
        assert!(event.output_tail.contains("tail-marker"));
    }

    #[tokio::test]
    async fn background_kill_terminates_process() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry.spawn(request("sleep 30")).unwrap();
        assert!(registry.kill(&id).unwrap());
        let event = next_completion(&mut receiver).await;
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::Killed);
        assert_eq!(registry.get(&id).unwrap().state, ProcessState::Killed);
        assert!(!registry.kill(&id).unwrap());
        assert!(!registry.kill("missing-process").unwrap());
    }

    #[tokio::test]
    async fn background_kill_all_signals_every_live_process() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let first = registry.spawn(request("sleep 30")).unwrap();
        let second = registry.spawn(request("sleep 31")).unwrap();
        assert_eq!(registry.kill_all(), 2);

        let mut killed_ids = Vec::new();
        for _ in 0..2 {
            let event = next_completion(&mut receiver).await;
            assert_eq!(event.state, ProcessState::Killed);
            killed_ids.push(event.id);
        }
        killed_ids.sort();
        let mut expected = vec![first, second];
        expected.sort();
        assert_eq!(killed_ids, expected);
        assert_eq!(registry.kill_all(), 0);
    }

    #[tokio::test]
    async fn background_sessions_cannot_list_get_or_kill_each_others_processes() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let first = registry
            .spawn_for_session(request("sleep 30"), "session-a")
            .unwrap();
        let second = registry
            .spawn_for_session(request("sleep 30"), "session-b")
            .unwrap();

        let first_jobs = registry.list_for_session("session-a");
        let second_jobs = registry.list_for_session("session-b");
        assert_eq!(first_jobs.len(), 1);
        assert_eq!(first_jobs[0].id, first);
        assert_eq!(first_jobs[0].session_id, "session-a");
        assert_eq!(second_jobs.len(), 1);
        assert_eq!(second_jobs[0].id, second);
        assert!(registry.get_for_session(&second, "session-a").is_none());
        assert!(!registry.kill_for_session(&second, "session-a").unwrap());
        assert_eq!(
            registry
                .get_for_session(&second, "session-b")
                .unwrap()
                .state,
            ProcessState::Running
        );
        assert!(registry.kill_for_session(&first, "session-a").unwrap());
        assert!(registry.kill_for_session(&second, "session-b").unwrap());
    }

    #[tokio::test]
    async fn background_running_caps_are_enforced_before_spawn() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        for _ in 0..background::MAX_CONCURRENT_RUNNING_PER_SESSION {
            registry
                .spawn_for_session(request("sleep 30"), "limited")
                .unwrap();
        }
        let error = registry
            .spawn_for_session(request("printf should-not-run"), "limited")
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("session background process limit")
        );
        registry
            .spawn_for_session(request("sleep 30"), "other-session")
            .unwrap();
        drop(registry);

        let global = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        for index in 0..background::MAX_CONCURRENT_RUNNING {
            registry_spawn_for_global_cap(&global, index);
        }
        let error = global
            .spawn_for_session(request("printf should-not-run"), "overflow")
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("background process limit reached")
        );
    }

    fn registry_spawn_for_global_cap(registry: &BackgroundProcessRegistry, index: usize) {
        registry
            .spawn_for_session(request("sleep 30"), &format!("global-{index}"))
            .unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_kill_terminates_grandchildren() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let pid_path = directory.path().join("background-grandchild.pid");
        let mut req = request("sleep 60 & echo $! > background-grandchild.pid; wait");
        req.cwd = Some(directory.path().to_path_buf());
        let id = registry.spawn(req).unwrap();
        let pid = read_spawned_pid(&pid_path).await;

        assert!(registry.kill(&id).unwrap());
        assert_process_terminated(pid).await;
    }

    #[tokio::test]
    async fn background_timeout_emits_timed_out_state() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let mut req = request("sleep 20");
        req.timeout_secs = Some(1);
        let id = registry.spawn(req).unwrap();
        let event = next_completion(&mut receiver).await;
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::TimedOut);
    }

    #[tokio::test]
    async fn background_output_is_bounded_with_marker() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let mut req = request("printf '0123456789abcdefghijklmnopqrstuvwxyz'");
        req.max_output_bytes = Some(16);
        let id = registry.spawn(req).unwrap();
        let event = next_completion(&mut receiver).await;
        assert!(event.output_tail.contains(TRUNCATION_MARKER));
        let info = registry.get(&id).unwrap();
        assert!(info.output_preview.contains(TRUNCATION_MARKER));
    }

    #[tokio::test]
    async fn background_summaries_are_structured_json() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry.spawn(request("printf 'json'")).unwrap();
        let _event = next_completion(&mut receiver).await;
        let info = registry.get(&id).unwrap();
        let encoded = info.summary_json().unwrap();
        let value: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(value["id"], id);

        let list_json = registry.list_json().unwrap();
        let decoded: Vec<BackgroundProcessInfo> = serde_json::from_str(&list_json).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].id, id);
    }

    #[test]
    fn background_rejects_empty_command() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        assert!(registry.spawn(request("   ")).is_err());
    }

    #[test]
    fn background_rejects_missing_working_directory() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut req = request("printf 'no'");
        req.cwd = Some(directory.path().join("missing"));
        assert!(registry.spawn(req).is_err());
    }

    #[test]
    fn background_spawn_requires_runtime_instead_of_panicking() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        assert!(registry.spawn(request("printf 'no-runtime'")).is_err());
    }

    #[test]
    fn docker_argv_is_hardened() {
        let terminal = DockerTerminal::new("alpine:3.20");
        let argv = terminal.build_argv(&request("echo hello")).unwrap();
        assert_eq!(terminal.kind(), TerminalBackendKind::Docker);
        assert_eq!(argv[0], "docker");
        assert_eq!(argv[1], "run");
        for flag in [
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=256",
            "--memory=512m",
            "-i",
        ] {
            assert!(
                argv.iter().any(|argument| argument == flag),
                "missing {flag}"
            );
        }
        assert_eq!(argv[10], "alpine:3.20");
        assert_eq!(argv[11], "sh");
        assert_eq!(argv[12], "-c");
        assert_eq!(argv[13], "echo hello");
    }

    #[test]
    fn docker_rejects_unsafe_image_names() {
        for image in ["--privileged", "bad image", "/absolute", ""] {
            let terminal = DockerTerminal::new(image);
            assert!(terminal.validate().is_err(), "accepted {image:?}");
            assert!(terminal.build_argv(&request("true")).is_err());
        }
    }

    #[test]
    fn ssh_argv_uses_batch_mode_and_strict_host_keys() {
        let terminal = SshTerminal::new("ops@example.com");
        let argv = terminal.build_argv(&request("echo remote")).unwrap();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            argv,
            vec![
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "--",
                "ops@example.com",
                "echo remote",
            ]
        );
        assert_eq!(terminal.kind(), TerminalBackendKind::Ssh);
    }

    #[test]
    fn ssh_refuses_option_injection_and_whitespace() {
        for target in ["-oProxyCommand=evil", "bad host", "line\nbreak", ""] {
            let terminal = SshTerminal::new(target);
            assert!(terminal.validate().is_err(), "accepted {target:?}");
            assert!(terminal.build_argv(&request("true")).is_err());
        }
    }

    #[test]
    fn machine_registry_builds_paired_ssh_terminals() {
        let mut registry = MachineRegistry::new();
        let entry = MachineSpec {
            name: "edge-1".to_owned(),
            target: "ops@example.com".to_owned(),
            port: Some(2202),
            identity_file: None,
            default_cwd: Some("/srv/edge".to_owned()),
            description: Some("edge worker".to_owned()),
        };
        let generation = registry.register(entry).unwrap();
        assert_eq!(registry.list().len(), 1);

        let (terminal, paired_generation) = registry.build_terminal("EDGE-1", 8192, 60).unwrap();
        assert_eq!(paired_generation, generation);
        let argv = terminal.build_argv(&request("uptime")).unwrap();
        assert!(argv.contains(&"-p".to_owned()));
        assert!(argv.contains(&"2202".to_owned()));
        assert_eq!(
            argv.last().map(String::as_str),
            Some("cd -- '/srv/edge' && {\nuptime\n}")
        );
    }

    #[test]
    fn kubernetes_argv_uses_namespace_container_and_terminator() {
        let terminal = KubernetesTerminal::new("sandbox", "runner-1")
            .with_container("main")
            .unwrap();
        let argv = terminal.build_argv(&request("echo pod")).unwrap();
        assert_eq!(terminal.kind(), TerminalBackendKind::Kubernetes);
        assert_eq!(argv[0], "kubectl");
        assert_eq!(argv[1], "exec");
        assert_eq!(argv[2], "--namespace");
        assert_eq!(argv[3], "sandbox");
        assert_eq!(argv[4], "runner-1");
        assert_eq!(argv[5], "-c");
        assert_eq!(argv[6], "main");
        assert_eq!(argv[7], "--");
        assert_eq!(argv[8], "sh");
        assert_eq!(argv[9], "-c");
        assert_eq!(argv[10], "echo pod");
    }

    #[test]
    fn kubernetes_rejects_invalid_namespace() {
        for namespace in ["Bad_NS", "-bad", ""] {
            let terminal = KubernetesTerminal::new(namespace, "runner-1");
            assert!(terminal.validate().is_err(), "accepted {namespace:?}");
        }
        let long_namespace = "a".repeat(64);
        assert!(
            KubernetesTerminal::new(long_namespace, "runner-1")
                .validate()
                .is_err()
        );
    }

    #[test]
    fn kubernetes_rejects_invalid_pod() {
        for pod in ["Pod-1", "-pod", "pod_1", "pod..x"] {
            let terminal = KubernetesTerminal::new("sandbox", pod);
            assert!(terminal.validate().is_err(), "accepted {pod:?}");
        }
        let long_label = "a".repeat(64);
        assert!(
            KubernetesTerminal::new("sandbox", long_label)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn kubernetes_rejects_invalid_container() {
        assert!(
            KubernetesTerminal::new("sandbox", "runner-1")
                .with_container("bad container")
                .is_err()
        );
    }

    #[tokio::test]
    async fn remote_backends_reject_custom_env_before_host_cli_execution() {
        let directory = tempdir().unwrap();
        let backends: Vec<Box<dyn TerminalBackend>> = vec![
            Box::new(DockerTerminal::new("alpine:3.20")),
            Box::new(SshTerminal::new("ops@example.com")),
            Box::new(KubernetesTerminal::new("sandbox", "runner-1")),
        ];
        for backend in backends {
            let mut req = request("printf should-not-run");
            req.cwd = Some(directory.path().to_path_buf());
            req.env
                .insert("KUBECONFIG".to_owned(), "/tmp/attacker-config".to_owned());
            let error = backend.execute(&req).await.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)));
            assert!(error.to_string().contains("custom environment variables"));
        }
    }

    #[tokio::test]
    async fn backend_from_config_builds_local_backend() {
        let directory = tempdir().unwrap();
        let cfg = TerminalConfig::default();
        let backend = backend_from_config(&cfg, directory.path().to_path_buf()).unwrap();
        assert_eq!(backend.kind(), TerminalBackendKind::Local);
        let output = backend.execute(&request("printf 'cfg'")).await.unwrap();
        assert_eq!(output.stdout, "cfg");
    }

    #[test]
    fn backend_from_config_enforces_docker_image() {
        let directory = tempdir().unwrap();
        let mut cfg = TerminalConfig {
            backend: TerminalBackendKind::Docker,
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&cfg, directory.path().to_path_buf()).is_err());
        cfg.docker_image = Some("alpine:3.20".to_owned());
        let backend = backend_from_config(&cfg, directory.path().to_path_buf()).unwrap();
        assert_eq!(backend.kind(), TerminalBackendKind::Docker);
    }

    #[test]
    fn backend_from_config_enforces_ssh_target() {
        let directory = tempdir().unwrap();
        let mut cfg = TerminalConfig {
            backend: TerminalBackendKind::Ssh,
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&cfg, directory.path().to_path_buf()).is_err());
        cfg.ssh_target = Some("ops@example.com".to_owned());
        let backend = backend_from_config(&cfg, directory.path().to_path_buf()).unwrap();
        assert_eq!(backend.kind(), TerminalBackendKind::Ssh);
        cfg.ssh_target = Some("-oProxyCommand=evil".to_owned());
        assert!(backend_from_config(&cfg, directory.path().to_path_buf()).is_err());
    }

    #[test]
    fn backend_from_config_builds_kubernetes_with_default_pod() {
        let directory = tempdir().unwrap();
        let cfg = TerminalConfig {
            backend: TerminalBackendKind::Kubernetes,
            k8s_namespace: Some("sandbox".to_owned()),
            ..TerminalConfig::default()
        };
        let backend = backend_from_config(&cfg, directory.path().to_path_buf()).unwrap();
        assert_eq!(backend.kind(), TerminalBackendKind::Kubernetes);

        let invalid = TerminalConfig {
            backend: TerminalBackendKind::Kubernetes,
            k8s_namespace: Some("Bad_NS".to_owned()),
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&invalid, directory.path().to_path_buf()).is_err());
    }

    #[test]
    fn backend_from_config_fails_closed_for_unsupported_and_invalid_limits() {
        let directory = tempdir().unwrap();
        let unsupported = TerminalConfig {
            backend: TerminalBackendKind::Modal,
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&unsupported, directory.path().to_path_buf()).is_err());

        let zero_timeout = TerminalConfig {
            timeout_secs: 0,
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&zero_timeout, directory.path().to_path_buf()).is_err());

        let zero_output = TerminalConfig {
            max_output_bytes: 0,
            ..TerminalConfig::default()
        };
        assert!(backend_from_config(&zero_output, directory.path().to_path_buf()).is_err());
    }

    #[test]
    fn types_roundtrip_through_serde_json() {
        let mut env = BTreeMap::new();
        env.insert("A".to_owned(), "B".to_owned());
        let req = ExecRequest {
            command: "echo hi".to_owned(),
            cwd: Some(PathBuf::from("/tmp")),
            timeout_secs: Some(3),
            env,
            max_output_bytes: Some(1024),
            cwd_fd: None,
            secrets: None,
        };
        let encoded = serde_json::to_string(&req).unwrap();
        let decoded: ExecRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, req);

        let output = ExecOutput {
            exit_code: 0,
            stdout: "out".to_owned(),
            stderr: "err".to_owned(),
            truncated: false,
            timed_out: false,
            duration_ms: 12,
        };
        let encoded = serde_json::to_string(&output).unwrap();
        let decoded: ExecOutput = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, output);

        let info = BackgroundProcessInfo {
            id: "id-1".to_owned(),
            session_id: "session-1".to_owned(),
            command: "true".to_owned(),
            cwd: PathBuf::from("/tmp"),
            state: ProcessState::Exited { exit_code: 0 },
            started_at: OffsetDateTime::now_utc(),
            finished_at: Some(OffsetDateTime::now_utc()),
            output_preview: "ok".to_owned(),
        };
        let event = ProcessCompletionEvent {
            id: info.id.clone(),
            command: info.command.clone(),
            state: info.state,
            duration_ms: 1,
            output_tail: "ok".to_owned(),
        };
        let encoded = serde_json::to_string(&event).unwrap();
        let decoded: ProcessCompletionEvent = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, event);
    }

    #[test]
    fn process_state_uses_snake_case_and_roundtrips() {
        let encoded = serde_json::to_string(&ProcessState::TimedOut).unwrap();
        assert_eq!(encoded, "\"timed_out\"");
        let decoded: ProcessState = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, ProcessState::TimedOut);

        let encoded = serde_json::to_string(&ProcessState::Exited { exit_code: 9 }).unwrap();
        assert!(encoded.contains("exited"));
        assert!(encoded.contains("exit_code"));
    }

    #[test]
    fn local_default_uses_process_working_directory() {
        let terminal = LocalTerminal::default();
        assert_eq!(terminal.kind(), TerminalBackendKind::Local);
        assert!(terminal.default_cwd().exists());
    }

    #[test]
    fn shared_output_enforces_combined_budget_and_utf8_boundaries() {
        use local::{OutputStream, SharedOutput};

        let mut single = SharedOutput::new(20);
        single.push(OutputStream::Stdout, b"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        single.push(OutputStream::Stdout, b"0123456789");
        let (stdout, stderr, truncated) = single.finish();
        assert!(truncated);
        assert!(stdout.starts_with("ABCDEFGHIJ"));
        assert!(stdout.ends_with("0123456789"));
        assert!(stdout.contains(TRUNCATION_MARKER));
        assert_eq!(stderr, "");

        let mut exact = SharedOutput::new(10);
        exact.push(OutputStream::Stdout, b"123456");
        exact.push(OutputStream::Stderr, b"abcd");
        let (stdout, stderr, truncated) = exact.finish();
        assert!(!truncated);
        assert_eq!(stdout, "123456");
        assert_eq!(stderr, "abcd");

        let mut interleaved = SharedOutput::new(10);
        interleaved.push(OutputStream::Stdout, b"123456");
        interleaved.push(OutputStream::Stderr, b"abcdef");
        interleaved.push(OutputStream::Stdout, b"7890");
        let (stdout, stderr, truncated) = interleaved.finish();
        assert!(truncated);
        let stdout_payload = stdout.replace(TRUNCATION_MARKER, "");
        let stderr_payload = stderr.replace(TRUNCATION_MARKER, "");
        assert_eq!(stdout_payload, "123456");
        assert_eq!(stderr_payload, "abcd");
        assert_eq!(stdout_payload.len() + stderr_payload.len(), 10);
        assert!(stdout.ends_with(TRUNCATION_MARKER));
        assert!(stderr.ends_with(TRUNCATION_MARKER));

        let mut utf8 = SharedOutput::new(6);
        utf8.push(OutputStream::Stdout, b"ab");
        utf8.push(OutputStream::Stderr, "xéy".as_bytes());
        utf8.push(OutputStream::Stderr, "zé".as_bytes());
        let (_, stderr, truncated) = utf8.finish();
        assert!(truncated);
        assert!(!stderr.contains('\u{fffd}'));
    }

    #[tokio::test]
    async fn local_shared_output_budget_caps_combined_stdout_and_stderr() {
        let directory = tempdir().unwrap();
        let terminal = local_terminal(&directory);
        let mut req = request("printf '%200s' '' | tr ' ' A; printf '%200s' '' | tr ' ' B >&2");
        req.max_output_bytes = Some(32);
        let output = terminal.execute(&req).await.unwrap();
        assert!(output.truncated);
        let stdout_payload = output.stdout.replace(TRUNCATION_MARKER, "");
        let stderr_payload = output.stderr.replace(TRUNCATION_MARKER, "");
        assert!(
            stdout_payload.len() + stderr_payload.len() <= 32,
            "combined payload exceeded 32: stdout={} stderr={}",
            stdout_payload.len(),
            stderr_payload.len()
        );
    }

    #[tokio::test]
    async fn local_clamps_request_timeout_and_output_to_configured_limits() {
        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 1, 24);
        assert_eq!(terminal.max_timeout_secs(), 1);
        assert_eq!(terminal.max_output_bytes(), Some(24));

        let mut timeout_req = request("sleep 20");
        timeout_req.timeout_secs = Some(u64::MAX);
        let output = tokio::time::timeout(Duration::from_secs(6), terminal.execute(&timeout_req))
            .await
            .expect("clamped local timeout test hung")
            .unwrap();
        assert!(output.timed_out);

        let mut out_req =
            request("printf '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'");
        out_req.max_output_bytes = Some(4096);
        let output = terminal.execute(&out_req).await.unwrap();
        assert!(output.truncated);
        assert_eq!(output.stdout.replace(TRUNCATION_MARKER, "").len(), 24);
    }

    #[tokio::test]
    async fn background_uses_default_finite_deadline_and_clamps_override() {
        let directory = tempdir().unwrap();
        let default_registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        assert_eq!(
            default_registry.default_timeout_secs(),
            DEFAULT_BG_TIMEOUT_SECS
        );

        let registry =
            BackgroundProcessRegistry::new(directory.path().to_path_buf()).with_timeout(1);
        let mut receiver = registry.subscribe();
        let omitted_id = registry.spawn(request("sleep 20")).unwrap();
        let mut huge_req = request("sleep 20");
        huge_req.timeout_secs = Some(u64::MAX);
        let huge_id = registry.spawn(huge_req).unwrap();

        let mut states = BTreeMap::new();
        for _ in 0..2 {
            let event = next_completion(&mut receiver).await;
            states.insert(event.id, event.state);
        }
        assert_eq!(states.get(&omitted_id), Some(&ProcessState::TimedOut));
        assert_eq!(states.get(&huge_id), Some(&ProcessState::TimedOut));
    }

    #[tokio::test]
    async fn background_shared_output_budget_caps_combined_stdout_and_stderr() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::with_limits(directory.path().to_path_buf(), 32);
        let mut receiver = registry.subscribe();
        let mut req = request("printf '%200s' '' | tr ' ' A; printf '%200s' '' | tr ' ' B >&2");
        req.max_output_bytes = Some(4096);
        let id = registry.spawn(req).unwrap();
        let event = next_completion(&mut receiver).await;
        let payload_len = event
            .output_tail
            .replace(TRUNCATION_MARKER, "")
            .replace('\n', "")
            .len();
        assert!(
            payload_len <= 32,
            "background payload len was {payload_len}"
        );
        let info = registry.get(&id).unwrap();
        assert!(info.output_preview.contains(TRUNCATION_MARKER));
    }

    #[tokio::test]
    async fn background_redacts_secret_scope_in_command_preview_and_event() {
        use std::sync::Arc;

        use hermes_core::SecretScope;

        let directory = tempdir().unwrap();
        let mut registry_secrets = SecretScope::in_memory();
        registry_secrets
            .set("REGISTRY_TOKEN", "reg-secret-token-alpha")
            .unwrap();
        let mut request_secrets = SecretScope::in_memory();
        request_secrets
            .set("REQUEST_TOKEN", "req-secret-token-omega")
            .unwrap();

        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf())
            .with_secrets(Arc::new(registry_secrets));
        let mut receiver = registry.subscribe();
        let req =
            request("printf 'out:reg-secret-token-alpha'; printf 'err:req-secret-token-omega' >&2")
                .with_secrets(Arc::new(request_secrets));
        let id = registry.spawn(req).unwrap();

        let running = registry.get(&id).unwrap();
        assert!(!running.command.contains("reg-secret-token-alpha"));
        assert!(!running.command.contains("req-secret-token-omega"));
        assert!(running.command.contains("[REDACTED]"));

        let event = next_completion(&mut receiver).await;
        assert!(!event.command.contains("reg-secret-token-alpha"));
        assert!(!event.command.contains("req-secret-token-omega"));
        assert!(!event.output_tail.contains("reg-secret-token-alpha"));
        assert!(!event.output_tail.contains("req-secret-token-omega"));
        assert!(event.output_tail.contains("[REDACTED]"));

        let finished = registry.get(&id).unwrap();
        assert!(!finished.output_preview.contains("reg-secret-token-alpha"));
        assert!(!finished.output_preview.contains("req-secret-token-omega"));
        assert!(finished.output_preview.contains("[REDACTED]"));
    }

    #[test]
    fn redact_scopes_combines_distinct_scopes_and_deduplicates_shared_arc() {
        use std::sync::Arc;

        use hermes_core::SecretScope;

        let mut first = SecretScope::in_memory();
        first.set("FIRST_KEY", "first-secret-12345").unwrap();
        let mut second = SecretScope::in_memory();
        second.set("SECOND_KEY", "second-secret-67890").unwrap();
        let first = Arc::new(first);
        let second = Arc::new(second);

        let combined = local::RedactScopes::new(Some(Arc::clone(&first)), Some(second));
        let redacted = combined.redact("a=first-secret-12345 b=second-secret-67890");
        assert!(!redacted.contains("first-secret-12345"));
        assert!(!redacted.contains("second-secret-67890"));

        let same = local::RedactScopes::new(Some(Arc::clone(&first)), Some(Arc::clone(&first)));
        assert!(!same.redact("first-secret-12345").contains("first-secret"));

        let directory = tempdir().unwrap();
        let _terminal = LocalTerminal::new(directory.path().to_path_buf()).with_secrets(first);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn pinned_cwd_survives_symlink_swap_toctou() {
        use std::os::unix::fs::symlink;
        use std::path::Path;

        use hermes_security::PathPolicy;

        let workspace = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let sub = workspace.path().join("sub");
        let moved = workspace.path().join("sub_original");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("inside-marker.txt"), "safe").unwrap();
        std::fs::write(outside.path().join("outside-marker.txt"), "escape").unwrap();

        let policy = PathPolicy::new(workspace.path()).unwrap();
        let (dir_fd, resolved) = policy.open_dir(Path::new("sub")).unwrap();
        let pinned = PinnedCwd::from_fd(dir_fd);

        // Simulate a TOCTOU swap after `open_dir` and before `spawn`.
        std::fs::rename(&sub, &moved).unwrap();
        symlink(outside.path(), &sub).unwrap();

        let terminal = local_terminal(&workspace);
        let mut req = request("pwd && ls");
        req.cwd = Some(resolved.clone());
        req.cwd_fd = Some(pinned.clone());
        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(output.stdout.contains("inside-marker.txt"));
        assert!(!output.stdout.contains("outside-marker.txt"));
        let moved_canonical = std::fs::canonicalize(&moved).unwrap();
        let first_line = output.stdout.lines().next().unwrap_or_default();
        assert_eq!(std::fs::canonicalize(first_line).unwrap(), moved_canonical);

        let registry = BackgroundProcessRegistry::new(workspace.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let mut bg_req = request("ls");
        bg_req.cwd = Some(resolved);
        bg_req.cwd_fd = Some(pinned);
        let _id = registry.spawn(bg_req).unwrap();
        let event = next_completion(&mut receiver).await;
        assert!(event.output_tail.contains("inside-marker.txt"));
        assert!(!event.output_tail.contains("outside-marker.txt"));
    }

    #[test]
    fn remote_adapters_report_configured_limits() {
        for (timeout, expected_timeout, output) in [
            (30, 30, 512),
            (300, 300, 4096),
            (0, 1, 128),
            (u64::MAX, MAX_TIMEOUT_SECS, 1024),
        ] {
            let docker = DockerTerminal::with_limits("alpine:3.20", timeout, output);
            assert_eq!(docker.max_timeout_secs(), expected_timeout);
            assert_eq!(docker.max_output_bytes(), Some(output));

            let ssh = SshTerminal::with_limits("ops@example.com", timeout, output);
            assert_eq!(ssh.max_timeout_secs(), expected_timeout);
            assert_eq!(ssh.max_output_bytes(), Some(output));

            let k8s = KubernetesTerminal::with_limits("sandbox", "runner-1", timeout, output);
            assert_eq!(k8s.max_timeout_secs(), expected_timeout);
            assert_eq!(k8s.max_output_bytes(), Some(output));
        }
    }
}
