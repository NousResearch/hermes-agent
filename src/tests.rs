//! Isolated parser and live-dispatch tests for the unified CLI.

#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod cli_tests {
    use std::path::Path;

    use chrono::Utc;
    use clap::Parser;
    use hermes_core::{HermesConfig, Message, SecretScope, SessionId, SessionMetadata, TokenUsage};
    use hermes_storage::StateStore;
    use serde_json::Value;
    use tempfile::{TempDir, tempdir};

    use crate::{Cli, Command, CronCommand, commands};

    async fn invoke_result(home: &TempDir, args: &[&str]) -> hermes_core::HermesResult<String> {
        let path = home.path().to_str().unwrap();
        let mut command_line = vec!["hermes", "--home", path, "--json"];
        command_line.extend_from_slice(args);
        let cli = Cli::try_parse_from(command_line).unwrap();
        let mut output = Vec::new();
        commands::execute(&cli, &mut output).await?;
        Ok(String::from_utf8(output).unwrap())
    }

    async fn invoke(home: &TempDir, args: &[&str]) -> String {
        invoke_result(home, args).await.unwrap()
    }

    fn decoded(output: &str) -> Value {
        serde_json::from_str(output).unwrap()
    }

    fn seed_session(home: &Path, id: &str, title: &str, body: &str) {
        let store = StateStore::open(&home.join("state.db")).unwrap();
        let now = Utc::now();
        let session = SessionMetadata {
            id: SessionId(id.to_owned()),
            title: title.to_owned(),
            platform: "test".to_owned(),
            provider: "openai".to_owned(),
            model: "gpt-4o".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user(body))
            .unwrap();
    }

    #[test]
    fn parses_global_flags_and_nested_chat_arguments() {
        let cli = Cli::try_parse_from([
            "hermes",
            "chat",
            "--session",
            "session-1",
            "--title",
            "Demo",
            "--prompt",
            "hello",
            "--home",
            "/tmp/hermes-test",
            "--profile",
            "work",
            "--model",
            "gpt-5",
            "--provider",
            "openai",
            "--theme",
            "hc-dark",
            "--approval",
            "safe",
            "--no-color",
            "--json",
        ])
        .unwrap();
        assert_eq!(cli.profile, "work");
        assert_eq!(cli.prompt.as_deref(), Some("hello"));
        assert_eq!(cli.model.as_deref(), Some("gpt-5"));
        assert!(cli.no_color);
        assert!(cli.json);
        assert!(matches!(
            cli.command,
            Some(Command::Chat(ref arguments))
                if arguments.session.as_deref() == Some("session-1")
                    && arguments.title.as_deref() == Some("Demo")
        ));
    }

    #[test]
    fn parses_short_prompt_and_all_management_subcommands() {
        for args in [
            vec!["hermes", "-p", "hello"],
            vec!["hermes", "model", "list"],
            vec!["hermes", "tools", "list"],
            vec!["hermes", "config", "show"],
            vec!["hermes", "sessions", "list"],
            vec!["hermes", "skills", "list"],
            vec!["hermes", "memory", "list"],
            vec!["hermes", "cron", "list"],
            vec!["hermes", "gateway", "health"],
            vec!["hermes", "acp"],
            vec!["hermes", "mcp", "list"],
            vec!["hermes", "doctor"],
            vec!["hermes", "setup"],
            vec!["hermes", "theme", "list"],
            vec!["hermes", "version"],
        ] {
            assert!(
                Cli::try_parse_from(args.clone()).is_ok(),
                "failed: {args:?}"
            );
        }
        let cli = Cli::try_parse_from(["hermes", "-p", "hello"]).unwrap();
        assert_eq!(cli.prompt.as_deref(), Some("hello"));
    }

    #[test]
    fn rejects_invalid_theme_approval_and_empty_cron_prompt_dispatch() {
        assert!(Cli::try_parse_from(["hermes", "--theme", "neon", "theme", "list"]).is_err());
        assert!(Cli::try_parse_from(["hermes", "--approval", "unsafe", "tools", "list"]).is_err());
        let cli =
            Cli::try_parse_from(["hermes", "cron", "add", "job", "--schedule", "@daily"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Cron(CronCommand::Add { ref name, .. })) if name == "job"
        ));
    }

    #[tokio::test]
    async fn setup_is_live_idempotent_and_reports_paths() {
        let home = tempdir().unwrap();
        let first = decoded(&invoke(&home, &["setup"]).await);
        assert_eq!(first["config_created"], true);
        assert_eq!(first["database_verified"], true);
        assert!(home.path().join("config.yaml").is_file());
        assert!(home.path().join("state.db").is_file());
        let second = decoded(&invoke(&home, &["setup"]).await);
        assert_eq!(second["config_created"], false);
    }

    #[tokio::test]
    async fn doctor_executes_against_an_initialized_home() {
        let home = tempdir().unwrap();
        invoke(&home, &["setup"]).await;
        let report = decoded(&invoke(&home, &["doctor"]).await);
        assert!(report["checks"].as_array().unwrap().len() >= 6);
        assert!(
            report["checks"]
                .as_array()
                .unwrap()
                .iter()
                .any(|check| { check["name"] == "state.db" && check["status"] == "PASS" })
        );
        assert!(report["warnings"].as_u64().unwrap() <= 4);
    }

    #[tokio::test]
    async fn config_path_get_set_and_show_are_live() {
        let home = tempdir().unwrap();
        let path = decoded(&invoke(&home, &["config", "path"]).await);
        assert_eq!(
            path["path"],
            home.path().join("config.yaml").display().to_string()
        );
        invoke(&home, &["config", "set", "max_iterations", "42"]).await;
        let value = decoded(&invoke(&home, &["config", "get", "max_iterations"]).await);
        assert_eq!(value, 42);
        let show = decoded(&invoke(&home, &["config", "show"]).await);
        assert_eq!(show["max_iterations"], 42);
        let reloaded = HermesConfig::load(&home.path().join("config.yaml")).unwrap();
        assert_eq!(reloaded.max_iterations, 42);
    }

    #[tokio::test]
    async fn config_display_redacts_url_and_scoped_secrets() {
        let home = tempdir().unwrap();
        let secret = "super-secret-value-42";
        let mut scope = SecretScope::load(&home.path().join(".env"), false).unwrap();
        scope.set("OPENAI_API_KEY", secret).unwrap();
        scope.save_atomic().unwrap();
        let config = HermesConfig {
            base_url: Some(format!(
                "https://user:password@example.com/v1?api_key={secret}"
            )),
            ..HermesConfig::default()
        };
        config
            .save_atomic(&home.path().join("config.yaml"))
            .unwrap();
        let output = invoke(&home, &["config", "show"]).await;
        assert!(!output.contains(secret));
        assert!(!output.contains("user:password"));
        assert!(output.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn model_list_filter_and_info_are_live() {
        let home = tempdir().unwrap();
        let list = decoded(&invoke(&home, &["model", "list"]).await);
        assert!(list["count"].as_u64().unwrap() >= 10);
        let filtered = decoded(&invoke(&home, &["model", "list", "--provider", "openai"]).await);
        assert!(filtered["models"].as_array().unwrap().len() >= 3);
        assert!(
            filtered["models"]
                .as_array()
                .unwrap()
                .iter()
                .all(|model| model["provider"] == "openai")
        );
        let info = decoded(&invoke(&home, &["model", "info", "gpt-4o"]).await);
        assert_eq!(info["context_window"], 128_000);
        assert_eq!(info["supports_tools"], true);
    }

    #[tokio::test]
    async fn model_set_updates_the_default_and_infers_provider() {
        let home = tempdir().unwrap();
        let result = decoded(&invoke(&home, &["model", "set", "claude-sonnet-4-5"]).await);
        assert_eq!(result["updated"], true);
        assert_eq!(result["provider"], "anthropic");
        let config = HermesConfig::load(&home.path().join("config.yaml")).unwrap();
        assert_eq!(config.model, "claude-sonnet-4-5");
        assert_eq!(config.provider, "anthropic");
    }

    #[tokio::test]
    async fn tools_list_exposes_native_tools_and_toolsets() {
        let home = tempdir().unwrap();
        let result = decoded(&invoke(&home, &["tools", "list"]).await);
        assert_eq!(result["count"], 14);
        assert!(
            result["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| { tool["name"] == "read_file" && tool["toolset"] == "filesystem" })
        );
        assert!(result["toolsets"].as_array().unwrap().len() >= 8);
    }

    #[tokio::test]
    async fn sessions_list_and_full_text_search_are_live() {
        let home = tempdir().unwrap();
        seed_session(
            home.path(),
            "session-search",
            "Rust architecture",
            "Borrowing and ownership have an extraordinary needle.",
        );
        let listed = decoded(&invoke(&home, &["sessions", "list", "--limit", "1"]).await);
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["sessions"][0]["id"], "session-search");
        let hits = decoded(&invoke(&home, &["sessions", "search", "extraordinary"]).await);
        assert_eq!(hits["count"], 1);
        assert_eq!(hits["hits"][0]["session_id"], "session-search");
    }

    #[tokio::test]
    async fn sessions_show_rename_delete_and_backup_are_live() {
        let home = tempdir().unwrap();
        seed_session(
            home.path(),
            "session-crud",
            "Before",
            "persist this message",
        );
        invoke(&home, &["sessions", "rename", "session-crud", "After"]).await;
        let shown = decoded(&invoke(&home, &["sessions", "show", "session-crud"]).await);
        assert_eq!(shown["session"]["title"], "After");
        assert_eq!(shown["messages"][0]["content"], "persist this message");
        let destination = home.path().join("snapshot.db");
        invoke(
            &home,
            &["sessions", "backup", destination.to_str().unwrap()],
        )
        .await;
        assert!(destination.is_file());
        let restored = StateStore::open(&destination).unwrap();
        assert_eq!(
            restored
                .load_messages(&SessionId("session-crud".to_owned()))
                .unwrap()
                .len(),
            1
        );
        invoke(&home, &["sessions", "delete", "session-crud"]).await;
        let store = StateStore::open(&home.path().join("state.db")).unwrap();
        assert!(
            store
                .get_session(&SessionId("session-crud".to_owned()))
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn skills_create_list_search_show_and_remove_are_live() {
        let home = tempdir().unwrap();
        let created = decoded(
            &invoke(
                &home,
                &[
                    "skills",
                    "create",
                    "release-helper",
                    "--description",
                    "Prepare a release",
                    "--body",
                    "Run the release checklist.",
                ],
            )
            .await,
        );
        assert_eq!(created["created"], true);
        assert_eq!(created["skill"]["name"], "release-helper");
        let listed = decoded(&invoke(&home, &["skills", "list"]).await);
        assert_eq!(listed["count"], 1);
        let searched = decoded(&invoke(&home, &["skills", "search", "release"]).await);
        assert_eq!(searched["count"], 1);
        let shown = decoded(&invoke(&home, &["skills", "show", "release-helper"]).await);
        assert_eq!(shown["body"], "Run the release checklist.");
        invoke(&home, &["skills", "remove", "release-helper"]).await;
        let empty = decoded(&invoke(&home, &["skills", "list"]).await);
        assert_eq!(empty["count"], 0);
    }

    #[tokio::test]
    async fn memory_set_list_search_scope_and_delete_are_live() {
        let home = tempdir().unwrap();
        invoke(
            &home,
            &["memory", "set", "user", "editor", "Use four spaces"],
        )
        .await;
        invoke(
            &home,
            &["memory", "set", "agent", "style", "Prefer explicit types"],
        )
        .await;
        let all = decoded(&invoke(&home, &["memory", "list"]).await);
        assert_eq!(all["count"], 2);
        let user = decoded(&invoke(&home, &["memory", "list", "--scope", "user"]).await);
        assert_eq!(user["count"], 1);
        assert_eq!(user["memories"][0]["key"], "editor");
        let found = decoded(&invoke(&home, &["memory", "search", "explicit"]).await);
        assert_eq!(found["count"], 1);
        invoke(&home, &["memory", "delete", "agent", "style"]).await;
        let remaining = decoded(&invoke(&home, &["memory", "list"]).await);
        assert_eq!(remaining["count"], 1);
    }

    #[tokio::test]
    async fn cron_add_list_pause_resume_runs_preview_and_delete_are_live() {
        let home = tempdir().unwrap();
        let created = decoded(
            &invoke(
                &home,
                &[
                    "cron",
                    "add",
                    "Morning brief",
                    "--schedule",
                    "daily at 09:30",
                    "--prompt",
                    "Summarize overnight events",
                ],
            )
            .await,
        );
        assert_eq!(created["created"], true);
        assert_eq!(created["job"]["schedule"], "30 9 * * *");
        let id = created["job"]["id"].as_str().unwrap().to_owned();
        let listed = decoded(&invoke(&home, &["cron", "list"]).await);
        assert_eq!(listed["count"], 1);
        let paused = decoded(&invoke(&home, &["cron", "pause", &id]).await);
        assert_eq!(paused["enabled"], false);
        assert!(paused["next_run_at"].is_null());
        let resumed = decoded(&invoke(&home, &["cron", "resume", &id]).await);
        assert_eq!(resumed["enabled"], true);
        assert!(resumed["next_run_at"].is_string());
        let runs = decoded(&invoke(&home, &["cron", "runs", &id]).await);
        assert_eq!(runs["count"], 0);
        let preview = decoded(&invoke(&home, &["cron", "preview", "@daily", "--count", "2"]).await);
        assert_eq!(preview["occurrences"].as_array().unwrap().len(), 2);
        invoke(&home, &["cron", "delete", &id]).await;
        let empty = decoded(&invoke(&home, &["cron", "list"]).await);
        assert_eq!(empty["count"], 0);
    }

    #[tokio::test]
    async fn cron_add_requires_a_prompt() {
        let home = tempdir().unwrap();
        let error = invoke_result(&home, &["cron", "add", "job", "--schedule", "@daily"])
            .await
            .unwrap_err();
        assert!(error.to_string().contains("--prompt"));
    }

    #[tokio::test]
    async fn theme_list_set_and_preview_are_live() {
        let home = tempdir().unwrap();
        let list = decoded(&invoke(&home, &["theme", "list"]).await);
        assert_eq!(list["themes"].as_array().unwrap().len(), 4);
        let set = decoded(&invoke(&home, &["theme", "set", "hc-light"]).await);
        assert_eq!(set["theme"], "high-contrast-light");
        let config = HermesConfig::load(&home.path().join("config.yaml")).unwrap();
        assert_eq!(config.display.theme.as_str(), "high-contrast-light");
        let preview = decoded(&invoke(&home, &["theme", "preview"]).await);
        assert_eq!(preview["theme"], "high-contrast-light");
        assert_eq!(preview["roles"].as_array().unwrap().len(), 14);
    }

    #[tokio::test]
    async fn mcp_list_is_empty_then_lists_server_metadata_without_arguments() {
        let home = tempdir().unwrap();
        let empty = decoded(&invoke(&home, &["mcp", "list"]).await);
        assert_eq!(empty["count"], 0);

        let mut config = HermesConfig::default();
        let server = hermes_core::McpServerConfig {
            command: Some("mcp-server".to_owned()),
            args: vec!["--secret=never-print-this".to_owned()],
            ..hermes_core::McpServerConfig::default()
        };
        config.mcp_servers.insert("local".to_owned(), server);
        config
            .save_atomic(&home.path().join("config.yaml"))
            .unwrap();
        let output = invoke(&home, &["mcp", "list"]).await;
        let result = decoded(&output);
        assert_eq!(result["count"], 1);
        assert_eq!(result["servers"][0]["name"], "local");
        assert_eq!(result["servers"][0]["argument_count"], 1);
        assert!(!output.contains("never-print-this"));
    }

    #[tokio::test]
    async fn version_reports_every_workspace_crate_and_toolchain() {
        let home = tempdir().unwrap();
        let version = decoded(&invoke(&home, &["version"]).await);
        assert_eq!(version["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(version["edition"], "2024");
        assert_eq!(version["minimum_rust"], "1.100");
        assert_eq!(version["workspace_crates"].as_array().unwrap().len(), 11);
        assert!(
            version["workspace_crates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["name"] == "hermes-tui")
        );
    }

    #[tokio::test]
    async fn non_default_profiles_are_isolated() {
        let home = tempdir().unwrap();
        let path = home.path().to_str().unwrap();
        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            path,
            "--profile",
            "work",
            "--json",
            "model",
            "set",
            "gpt-4.1",
        ])
        .unwrap();
        let mut output = Vec::new();
        commands::execute(&cli, &mut output).await.unwrap();
        let profile_config = home.path().join("profiles/work/config.yaml");
        assert!(profile_config.is_file());
        assert_eq!(
            HermesConfig::load(&profile_config).unwrap().model,
            "gpt-4.1"
        );
        assert!(!home.path().join("config.yaml").exists());
    }
}
