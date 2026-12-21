//! `hermes-core`: profile-scoped paths, typed config, secret scopes, i18n, context loading,
//! and canonical wire types for the Hermes Agent Rust workspace.

#![forbid(unsafe_code)]

pub mod config;
pub mod context;
pub mod display_kinds;
pub mod error;
pub mod i18n;
pub mod paths;
pub mod replay_ids;
pub mod replay_recovery;
pub mod safe_continuation;
pub mod secrets;
mod subagent_schema;
pub mod systemd_env;
pub mod tool_outcomes;
pub mod types;
pub mod voice_transcripts;
pub mod yaml;

pub use config::{
    A2AConfig, ApprovalConfig, ApprovalMode, AuxiliaryRouteConfig, CompressionConfig,
    ConfigKeyClassification, DisplayConfig, GatewayConfig, GroupSessionsConfig, HermesConfig,
    McpServerConfig, MemoryConfig, PrivacyConfig, RecallScope, SecurityConfig, TerminalBackendKind,
    TerminalConfig, ToolsetsConfig, UPSTREAM_CONFIG_KEYS, is_known_upstream_config_key,
    parse_and_classify_config_keys,
};
pub use context::{
    DEFAULT_CONTEXT_MAX_CHARS, LoadedContext, load_startup_context, load_subdirectory_hint,
    truncate_head_tail,
};
pub use display_kinds::{
    INTERNAL_NOTIFICATION_DISPLAY_KIND, MACHINERY_DISPLAY_KINDS, PRODUCER_NOTICE_DISPLAY_KINDS,
    is_machinery_display_kind,
};
pub use error::{HermesError, HermesResult};
pub use i18n::{I18nCatalog, normalize_language};
pub use paths::{
    DEFAULT_PROFILE, HermesHome, ensure_private_dir, open_regular_nofollow, validate_profile_name,
};
pub use replay_ids::{
    MAX_REPLAY_ID_BYTES, MAX_REPLAY_ID_SEGMENTS, MAX_REPLAY_TOOL_CALLS_PER_TURN, MAX_REPLAY_TURNS,
    PROVISIONAL_FINISH_REASONS, ReplayMessage, ReplayToolCall, coalesce_tool_call_id,
    is_provisional_finish_reason, reconcile_chat_tool_ids, tool_call_id_variants,
    tool_result_id_variants, unique_variant_map,
};
pub use replay_recovery::{
    BRIDGE_TOOL_NAMES, DANGLING_NOTICES, LEGACY_TOOL_ALIASES, MAX_BRIDGE_ARGS_BYTES,
    MAX_BRIDGE_JSON_DEPTH, MAX_BRIDGE_JSON_NODES, MAX_BRIDGED_CALLS, NO_EFFECT_TOOL_NAMES,
    NormalizedToolCallEntry, RecoveryMessage, RecoveryToolCall, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME,
    TOOL_SEARCH_NAME, is_projected_orphan, normalize_tool_call_entries, project_partial_batches,
    project_store_read_batches, tool_may_have_side_effect, trailing_tool_run_has_receipt,
    trailing_tool_run_start, without_projected_orphans,
};
pub use safe_continuation::{
    ContinuationFences, ContinuationReason, SafeContinuationVerdict, StoredTurnRow,
    evaluate_safe_continuation, is_unfinished_stored_turn_result,
};
pub use secrets::{
    FILE_BACKED_ENV_KEYS, LocalSecretStore, LocalSecretStoreProvider, ScopeBoundSecretStore,
    SecretLevel, SecretScope, SecretStore, SecretStoreProvider, is_known_env_secret_key,
    read_file_backed_secret,
};
pub use subagent_schema::{
    MAX_OUTPUT_SCHEMA_BYTES, MAX_OUTPUT_SCHEMA_DEPTH, MAX_OUTPUT_SCHEMA_KEY_BYTES,
    MAX_OUTPUT_SCHEMA_NODES, MAX_OUTPUT_SCHEMA_PROPERTIES, MAX_OUTPUT_SCHEMA_STRING_BYTES,
    validate_subagent_schema_definition,
};
pub use systemd_env::{
    MAX_SYSTEMD_ENV_BYTES, MAX_SYSTEMD_ENV_ENTRIES, apply_systemd_unset_environment,
    parse_systemd_manager_environment,
};
pub use tool_outcomes::{
    is_interrupted_tool_result, is_unfinished_message_result, is_unfinished_tool_result,
};
pub use types::{
    AgentEvent, ApprovalAudience, ApprovalChoice, ImageInput, MAX_IMAGE_BASE64_BYTES,
    MAX_IMAGE_BYTES, MAX_VIDEO_BASE64_BYTES, MAX_VIDEO_BYTES, Message, Role, STEER_DISPLAY_KIND,
    SessionId, SessionMetadata, ThemeName, TokenUsage, ToolCall, VideoInput,
};
pub use voice_transcripts::{
    MAX_VOICE_ENVELOPES, MAX_VOICE_LINES, MAX_VOICE_METADATA_BYTES, MAX_VOICE_METADATA_DEPTH,
    MAX_VOICE_METADATA_NODES, MAX_VOICE_WINDOW_BYTES, MAX_VOICE_WINDOWS, VOICE_CONTEXT_LIMIT,
    VOICE_TRANSCRIPT_HEADER, VOICE_TRANSCRIPT_METADATA_KEY, merge_voice_windows,
    merged_batch_display_metadata, user_row_content, without_voice_transcript,
};
pub use yaml::reject_yaml_aliases;

/// Crate semantic version.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    const MPEG_PS_BYTES: &[u8] = b"\x00\x00\x01\xba\x44\x00\x04\x00";
    const MPEG_ES_BYTES: &[u8] = b"\x00\x00\x01\xb3\x44\x00\x04\x00";

    #[test]
    fn profile_paths_isolate_non_default_profiles() {
        let base = tempdir().unwrap();
        let def = HermesHome::resolve(Some(base.path()), None).unwrap();
        let prod = HermesHome::resolve(Some(base.path()), Some("work_1")).unwrap();
        assert_eq!(def.root(), base.path());
        assert_eq!(prod.root(), base.path().join("profiles/work_1"));
        assert_eq!(prod.profile(), "work_1");
        prod.ensure_layout().unwrap();
        assert!(prod.skills_dir().is_dir());
        assert!(prod.logs_dir().is_dir());
        assert!(prod.backups_dir().is_dir());
    }

    #[test]
    fn profile_name_rejects_traversal() {
        assert!(validate_profile_name("../escape").is_err());
        assert!(validate_profile_name("a/b").is_err());
        assert!(validate_profile_name("").is_err());
        assert_eq!(validate_profile_name("ops-2").unwrap(), "ops-2");
    }

    #[test]
    fn config_roundtrip_and_dot_path_mutations() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("display.theme", "light").unwrap();
        cfg.set_dot_path("max_iterations", "128").unwrap();
        cfg.set_dot_path("compression.enabled", "false").unwrap();
        cfg.save_atomic(&path).unwrap();

        let reloaded = HermesConfig::load(&path).unwrap();
        assert_eq!(reloaded.display.theme, ThemeName::Light);
        assert_eq!(reloaded.max_iterations, 128);
        assert!(!reloaded.compression.enabled);
        assert_eq!(
            reloaded.get_dot_path("display.theme").unwrap(),
            serde_json::json!("light")
        );
    }

    #[test]
    fn config_validation_rejects_out_of_bounds_values() {
        let mut cfg = HermesConfig::default();
        assert!(cfg.set_dot_path("max_iterations", "0").is_err());
        assert!(cfg.set_dot_path("compression.threshold_pct", "99").is_err());
        assert!(cfg.set_dot_path("gateway.port", "0").is_err());
        assert!(cfg.set_dot_path("does.not.exist", "1").is_err());
    }

    #[test]
    fn https_download_policy_is_enabled_by_default_and_roundtrips() {
        let mut cfg = HermesConfig::default();
        assert!(cfg.security.require_https_downloads);
        cfg.set_dot_path("security.require_https_downloads", "false")
            .unwrap();
        assert!(!cfg.security.require_https_downloads);
        let serialized = serde_yaml_ng::to_string(&cfg).unwrap();
        let restored: HermesConfig = serde_yaml_ng::from_str(&serialized).unwrap();
        assert!(!restored.security.require_https_downloads);
        let legacy: HermesConfig = serde_yaml_ng::from_str("model: gpt-4o\n").unwrap();
        assert!(legacy.security.require_https_downloads);
        let empty_section: HermesConfig = serde_yaml_ng::from_str("security: {}\n").unwrap();
        assert!(empty_section.security.require_https_downloads);
    }

    #[test]
    fn mcp_server_pin_policy_and_allowlist_serde_roundtrip() {
        let defaults = McpServerConfig::default();
        assert!(!defaults.require_pinned_tools);
        assert_eq!(defaults.allowed_tools, Vec::<String>::new());
        let encoded = serde_json::to_value(&defaults).unwrap();
        assert!(encoded.get("require_pinned_tools").is_none());
        assert!(encoded.get("allowed_tools").is_none());
        let restored: McpServerConfig = serde_json::from_value(encoded).unwrap();
        assert_eq!(restored, defaults);

        let explicit = McpServerConfig {
            command: Some("mcp-server".to_owned()),
            require_pinned_tools: true,
            allowed_tools: vec!["a".to_owned()],
            ..McpServerConfig::default()
        };
        let encoded = serde_json::to_value(&explicit).unwrap();
        assert_eq!(encoded["require_pinned_tools"], true);
        assert_eq!(encoded["allowed_tools"], serde_json::json!(["a"]));
        let restored: McpServerConfig = serde_json::from_value(encoded).unwrap();
        assert_eq!(restored, explicit);

        let mut config = HermesConfig::default();
        config.mcp_servers.insert("strict".to_owned(), explicit);
        config.validate().unwrap();

        for invalid in [
            vec![String::new()],
            vec!["   ".to_owned()],
            vec![" fleet_health ".to_owned()],
            vec!["bad\x1bname".to_owned()],
            vec!["a".repeat(257)],
            vec!["a".to_owned(), "a".to_owned()],
        ] {
            let mut bad_config = HermesConfig::default();
            bad_config.mcp_servers.insert(
                "strict".to_owned(),
                McpServerConfig {
                    command: Some("mcp-server".to_owned()),
                    allowed_tools: invalid.clone(),
                    ..McpServerConfig::default()
                },
            );
            assert!(
                bad_config.validate().is_err(),
                "expected error for {invalid:?}"
            );
        }
    }

    #[test]
    fn mcp_server_pins_require_lowercase_digests_and_valid_tool_keys() {
        let valid_digest = "0123456789abcdef".repeat(4);
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "strict".to_owned(),
            McpServerConfig {
                command: Some("mcp-server".to_owned()),
                ..McpServerConfig::default()
            },
        );
        let server = config.mcp_servers.get_mut("strict").unwrap();
        server
            .pinned_tool_hashes
            .insert("fleet_health".to_owned(), valid_digest.clone());
        config.validate().unwrap();

        for invalid_digest in [
            valid_digest.to_uppercase(),
            "g".repeat(64),
            valid_digest[..valid_digest.len() - 1].to_owned(),
        ] {
            config
                .mcp_servers
                .get_mut("strict")
                .unwrap()
                .pinned_tool_hashes
                .insert("fleet_health".to_owned(), invalid_digest);
            let error = config.validate().unwrap_err().to_string();
            assert!(
                error.contains("lowercase 64-character SHA-256 hex digest"),
                "{error}"
            );
            config
                .mcp_servers
                .get_mut("strict")
                .unwrap()
                .pinned_tool_hashes
                .insert("fleet_health".to_owned(), valid_digest.clone());
        }

        for invalid_tool in [
            String::new(),
            "bad tool".to_owned(),
            "bad\u{009b}\x1btool".to_owned(),
            "a".repeat(257),
        ] {
            let server = config.mcp_servers.get_mut("strict").unwrap();
            server.pinned_tool_hashes.clear();
            server
                .pinned_tool_hashes
                .insert(invalid_tool, valid_digest.clone());
            let error = config.validate().unwrap_err().to_string();
            assert!(
                error.contains("invalid pinned_tool_hashes tool key"),
                "{error}"
            );
            assert!(!error.chars().any(char::is_control), "{error:?}");
        }
    }

    #[test]
    fn secret_scope_persists_quotes_and_redacts() {
        let dir = tempdir().unwrap();
        let env_path = dir.path().join(".env");
        let mut scope = SecretScope::load(&env_path, false).unwrap();
        scope
            .set("OPENAI_API_KEY", "sk-test-secret-998877")
            .unwrap();
        scope.set("COMPLEX_VAL", "hello # world").unwrap();
        scope.save_atomic().unwrap();

        let loaded = SecretScope::load(&env_path, false).unwrap();
        assert_eq!(
            loaded.get("OPENAI_API_KEY").unwrap().as_str(),
            "sk-test-secret-998877"
        );
        assert_eq!(loaded.get("COMPLEX_VAL").unwrap().as_str(), "hello # world");
        assert_eq!(
            loaded.redact("leaked key=sk-test-secret-998877 in logs"),
            "leaked key=[REDACTED] in logs"
        );
        assert!(scope.set("1BAD_KEY", "x").is_err());
    }

    #[test]
    fn context_loader_truncates_and_confines_symlinks() {
        let home_dir = tempdir().unwrap();
        let work_dir = tempdir().unwrap();
        let outside_dir = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        std::fs::write(home.soul_file(), "Be sharp and truthful.").unwrap();
        std::fs::write(work_dir.path().join("AGENTS.md"), "A".repeat(200)).unwrap();

        let ctx = load_startup_context(&home, work_dir.path(), 100).unwrap();
        assert!(ctx.soul.as_deref().unwrap().contains("sharp"));
        assert_eq!(ctx.project_files.len(), 1);
        assert!(ctx.project_files[0].1.contains("chars truncated"));

        // Subdirectory symlink escaping workspace root must fail closed.
        #[cfg(unix)]
        {
            let secret = outside_dir.path().join("AGENTS.md");
            std::fs::write(&secret, "SECRET").unwrap();
            let sub = work_dir.path().join("sub");
            std::fs::create_dir(&sub).unwrap();
            std::os::unix::fs::symlink(&secret, sub.join("AGENTS.md")).unwrap();
            assert!(load_subdirectory_hint(work_dir.path(), &sub, 1000).is_err());
        }
    }

    #[test]
    fn i18n_catalog_merges_layers_and_formats() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        home.ensure_layout().unwrap();
        std::fs::write(
            bundled.path().join("en.yaml"),
            "greeting:\n  hello: \"Hello {name}\"\n  bye: \"Bye\"\n",
        )
        .unwrap();
        std::fs::write(
            bundled.path().join("fr.yaml"),
            "greeting:\n  hello: \"Bonjour {name}\"\n",
        )
        .unwrap();
        std::fs::write(
            home.locales_dir().join("fr.yaml"),
            "greeting:\n  bye: \"Salut\"\n",
        )
        .unwrap();

        let cat = I18nCatalog::load(&home, Some(bundled.path()), "fr_FR.UTF-8").unwrap();
        assert_eq!(cat.language(), "fr");
        assert_eq!(
            cat.format("greeting.hello", &[("name", "Hermes")]),
            "Bonjour Hermes"
        );
        assert_eq!(cat.translate("greeting.bye"), "Salut");
        assert_eq!(cat.translate("missing.key"), "missing.key");
    }

    #[test]
    fn token_usage_and_theme_cycle_work() {
        let mut a = TokenUsage {
            input_tokens: 10,
            output_tokens: 5,
            cache_read_tokens: 3,
            ..Default::default()
        };
        a.add_assign(TokenUsage {
            input_tokens: 20,
            output_tokens: 7,
            reasoning_tokens: 4,
            ..Default::default()
        });
        assert_eq!(a.total(), 42);
        assert_eq!(a.cache_read_tokens, 3);
        assert_eq!(a.reasoning_tokens, 4);

        assert_eq!(
            ThemeName::parse("hc-dark"),
            Some(ThemeName::HighContrastDark)
        );
        assert_eq!(ThemeName::Dark.next().next().next().next(), ThemeName::Dark);
    }

    #[test]
    fn profile_name_edge_cases() {
        assert_eq!(validate_profile_name("default").unwrap(), "default");
        assert!(validate_profile_name(".hidden").is_err());
        assert!(validate_profile_name("a".repeat(65).as_str()).is_err());
        assert!(validate_profile_name("bad space").is_err());
        assert_eq!(validate_profile_name("ok_name-1").unwrap(), "ok_name-1");
    }

    #[test]
    fn hermes_home_layout_and_derived_paths() {
        let base = tempdir().unwrap();
        let home = HermesHome::resolve(Some(base.path()), Some("default")).unwrap();
        home.ensure_layout().unwrap();
        assert_eq!(home.db_file(), base.path().join("state.db"));
        assert_eq!(home.config_file(), base.path().join("config.yaml"));
        assert_eq!(home.env_file(), base.path().join(".env"));
        assert_eq!(home.soul_file(), base.path().join("SOUL.md"));
        assert_eq!(home.cache_dir(), base.path().join("cache"));
        assert_eq!(home.trajectories_dir(), base.path().join("trajectories"));
        assert_eq!(home.locales_dir(), base.path().join("locales"));
    }

    #[test]
    fn config_missing_file_returns_default() {
        let dir = tempdir().unwrap();
        let cfg = HermesConfig::load(&dir.path().join("does-not-exist.yaml")).unwrap();
        assert_eq!(cfg, HermesConfig::default());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn config_dot_path_types_and_unknown_fields() {
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("display.language", "fr").unwrap();
        cfg.set_dot_path("terminal.timeout_secs", "300").unwrap();
        cfg.set_dot_path("memory.enabled", "false").unwrap();
        assert_eq!(
            cfg.get_dot_path("display.language").unwrap(),
            serde_json::json!("fr")
        );
        assert_eq!(
            cfg.get_dot_path("terminal.timeout_secs").unwrap(),
            serde_json::json!(300)
        );
        assert_eq!(
            cfg.get_dot_path("memory.enabled").unwrap(),
            serde_json::json!(false)
        );
        assert!(cfg.get_dot_path("no.such.path").is_err());
    }

    #[test]
    fn config_validation_bounds_comprehensive() {
        let cfg = HermesConfig {
            max_iterations: 2001,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = HermesConfig::default();
        cfg.compression.threshold_pct = 5;
        assert!(cfg.validate().is_err());

        let mut cfg = HermesConfig::default();
        cfg.terminal.timeout_secs = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = HermesConfig::default();
        cfg.memory.max_entries = 0;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn secret_scope_remove_and_comments_parsing() {
        let dir = tempdir().unwrap();
        let path = dir.path().join(".env");
        crate::paths::write_private_new(
            &path,
            b"# comment line\nexport FOO=\"bar\\nbaz\"\nSINGLE='x y'\nPLAIN=hello\n",
        )
        .unwrap();
        let mut scope = SecretScope::load(&path, false).unwrap();
        assert_eq!(scope.get("FOO").unwrap().as_str(), "bar\nbaz");
        assert_eq!(scope.get("SINGLE").unwrap().as_str(), "x y");
        assert_eq!(scope.get("PLAIN").unwrap().as_str(), "hello");
        assert!(scope.remove("PLAIN"));
        assert!(!scope.remove("PLAIN"));
        assert!(scope.get("PLAIN").is_none());
        assert_eq!(scope.keys().len(), 2);
    }

    #[test]
    fn secret_scope_redacts_longest_first_and_skips_short_values() {
        let dir = tempdir().unwrap();
        let mut scope = SecretScope::load(&dir.path().join(".env"), false).unwrap();
        scope.set("SHORT", "abc").unwrap();
        scope.set("PREFIX", "tok_123456").unwrap();
        scope.set("LONGER", "tok_123456_extended").unwrap();
        let out = scope.redact("abc tok_123456_extended tok_123456");
        assert_eq!(out, "abc [REDACTED] [REDACTED]");
    }

    #[test]
    fn secret_scope_rejects_control_chars_in_value() {
        let dir = tempdir().unwrap();
        let mut scope = SecretScope::load(&dir.path().join(".env"), false).unwrap();
        assert!(scope.set("VALID_KEY", "bad\0nul").is_err());
        assert!(scope.set("has-hyphen", "val").is_err());
    }

    #[test]
    fn secret_scope_unescape_runs_left_to_right() {
        let dir = tempdir().unwrap();
        let path = dir.path().join(".env");
        crate::paths::write_private_new(
            &path,
            b"DOUBLE=\"a\\\\nb\"\nTAB=\"x\\ty\"\nCR=\"r\\rc\"\nQUOTE=\"q\\\"z\"\n",
        )
        .unwrap();
        let scope = SecretScope::load(&path, false).unwrap();
        // A literal `\\n` unescapes to backslash + `n`, not backslash + newline.
        assert_eq!(scope.get("DOUBLE").unwrap().as_str(), "a\\nb");
        assert_eq!(scope.get("TAB").unwrap().as_str(), "x\ty");
        assert_eq!(scope.get("CR").unwrap().as_str(), "r\rc");
        assert_eq!(scope.get("QUOTE").unwrap().as_str(), "q\"z");
    }

    #[test]
    fn secret_scope_debug_never_prints_values() {
        let dir = tempdir().unwrap();
        let mut scope = SecretScope::load(&dir.path().join(".env"), false).unwrap();
        scope
            .set("OPENAI_API_KEY", "sk-super-secret-value-000")
            .unwrap();
        let rendered = format!("{scope:?}");
        assert!(!rendered.contains("sk-super-secret-value-000"));
        assert!(rendered.contains("OPENAI_API_KEY"));
        assert!(rendered.contains("fallback_process_env"));
    }

    #[test]
    fn toolsets_defaults_match_registry_and_support_overrides() {
        let cfg = HermesConfig::default();
        for name in [
            "filesystem",
            "terminal",
            "web",
            "planning",
            "memory",
            "skills",
            "cron",
            "core",
            "delegation",
            "mcp",
            "browser",
            "computer_use",
            "speech",
            "media",
            "vision",
            "code_execution",
            "kanban",
        ] {
            assert!(cfg.toolsets.is_enabled(name), "{name} should default on");
        }
        for stale in [
            "file",
            "search",
            "session_search",
            "todo",
            "cronjob",
            "clarify",
        ] {
            assert!(!cfg.toolsets.is_enabled(stale), "{stale} is not a toolset");
        }

        let mut toggled = cfg;
        toggled.toolsets.disabled.push("terminal".to_owned());
        assert!(!toggled.toolsets.is_enabled("terminal"));
        assert!(toggled.toolsets.is_enabled("web"));
    }

    #[test]
    fn truncate_head_tail_preserves_utf8_boundaries() {
        let text = "é".repeat(200);
        let out = truncate_head_tail(&text, 100);
        assert!(out.contains("chars truncated"));
        assert!(out.starts_with("éé"));
        assert!(out.ends_with("éé"));
        assert_eq!(truncate_head_tail(&"é".repeat(50), 20).chars().count(), 20);
        assert_eq!(truncate_head_tail("short", 100), "short");
    }

    #[test]
    fn context_render_is_deterministic_for_prompt_caching() {
        let ctx = LoadedContext {
            soul: Some("Soul text".to_owned()),
            project_files: vec![("AGENTS.md".to_owned(), "Rule 1".to_owned())],
        };
        let a = ctx.render_system_prefix("helpful");
        let b = ctx.render_system_prefix("helpful");
        assert_eq!(a, b);
        assert!(a.contains("Soul text"));
        assert!(a.contains("AGENTS.md"));
    }

    #[test]
    fn i18n_normalize_language_variants() {
        assert_eq!(normalize_language("fr_FR.UTF-8"), "fr");
        assert_eq!(normalize_language("en-US"), "en");
        assert_eq!(normalize_language("zh_CN"), "zh-CN");
        assert_eq!(normalize_language("pt-BR"), "pt");
        assert_eq!(normalize_language("  "), "en");
        assert_eq!(normalize_language("../../../etc"), "en");
    }

    #[test]
    fn message_constructors_and_serialization_roundtrip() {
        let sys = Message::system("sys");
        let usr = Message::user("hello");
        let call = ToolCall {
            id: "call_1".to_owned(),
            name: "read_file".to_owned(),
            arguments: serde_json::json!({"path": "Cargo.toml"}),
        };
        let ast = Message::assistant("thinking", Some("plan".to_owned()), vec![call.clone()]);
        let tool = Message::tool_result("call_1", "read_file", "ok");
        assert_eq!(sys.role, Role::System);
        assert_eq!(usr.role, Role::User);
        assert_eq!(ast.tool_calls, vec![call]);
        assert_eq!(tool.tool_call_id.as_deref(), Some("call_1"));

        let json = serde_json::to_string(&ast).unwrap();
        let back: Message = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ast);
    }

    #[test]
    fn legacy_message_json_defaults_to_no_images_and_omits_empty_images() {
        let legacy = r#"{"role":"user","content":"hello","created_at":"1970-01-01T00:00:00Z"}"#;
        let message: Message = serde_json::from_str(legacy).unwrap();
        assert_eq!(message.images.len(), 0);
        let encoded = serde_json::to_value(&message).unwrap();
        assert!(encoded.get("images").is_none());
        assert_eq!(encoded["role"], "user");
        assert_eq!(encoded["content"], "hello");

        for message in [
            Message::system("system"),
            Message::user("user"),
            Message::assistant("assistant", None, Vec::new()),
            Message::tool_result("call", "tool", "result"),
        ] {
            assert_eq!(message.images.len(), 0);
            assert_eq!(message.videos.len(), 0);
            let encoded = serde_json::to_value(message).unwrap();
            assert!(encoded.get("images").is_none());
            assert!(encoded.get("videos").is_none());
        }
    }

    /// A 376-byte payload carrying two consecutive 188-byte MPEG-TS packets,
    /// so the packet rhythm — not a lone sync byte — proves the container.
    fn mpeg_ts_bytes() -> Vec<u8> {
        let mut bytes = vec![0_u8; 376];
        bytes[0] = 0x47;
        bytes[188] = 0x47;
        bytes
    }

    #[test]
    fn video_mpeg_detection_requires_stream_structure_not_a_lone_sync_byte() {
        assert!(VideoInput::from_bytes("video/mpeg", MPEG_PS_BYTES).is_ok());
        assert_eq!(
            VideoInput::from_bytes("video/mpeg", MPEG_ES_BYTES)
                .unwrap()
                .media_type,
            "video/mpeg"
        );
        assert!(VideoInput::from_bytes("video/mpeg", &mpeg_ts_bytes()).is_ok());
        let mut m2ts = vec![0_u8; 384];
        m2ts[4] = 0x47;
        m2ts[196] = 0x47;
        assert!(VideoInput::from_bytes("video/mpeg", &m2ts).is_ok());

        assert!(VideoInput::from_bytes("video/mpeg", b"G").is_err());
        assert!(VideoInput::from_bytes("video/mpeg", b"\x47\x00\x00\x00").is_err());
        let short_ts = vec![0x47_u8; 375];
        assert!(VideoInput::from_bytes("video/mpeg", &short_ts).is_err());
        let unsynced = {
            let mut bytes = vec![0_u8; 376];
            bytes[0] = 0x47;
            bytes
        };
        assert!(VideoInput::from_bytes("video/mpeg", &unsynced).is_err());
        let short_m2ts = {
            let mut bytes = vec![0_u8; 384];
            bytes[4] = 0x47;
            bytes
        };
        assert!(VideoInput::from_bytes("video/mpeg", &short_m2ts).is_err());
    }

    #[test]
    fn video_input_validation_roundtrip_and_size_bounds() {
        for (media_type, bytes) in [
            (
                "video/mp4",
                b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00".as_slice(),
            ),
            ("video/webm", b"\x1a\x45\xdf\xa3\x01\x00\x00\x00".as_slice()),
            (
                "video/mov",
                b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00".as_slice(),
            ),
            ("video/mpeg", b"\x00\x00\x01\xba\x44\x00\x04\x00".as_slice()),
        ] {
            let video = VideoInput::from_bytes(media_type, bytes).unwrap();
            video.validate().unwrap();
            assert_eq!(video.media_type, media_type);
            assert_eq!(video.decoded_len(), bytes.len());
            let decoded = VideoInput::new(media_type, &video.data_base64).unwrap();
            assert_eq!(decoded, video);
        }
        // AVI and MKV containers fall back to the MP4 declaration.
        assert_eq!(
            VideoInput::from_bytes("video/mp4", b"RIFF\x00\x00\x00\x00AVI LIST")
                .unwrap()
                .media_type,
            "video/mp4"
        );
        assert_eq!(
            VideoInput::from_bytes("video/mp4", b"\x1a\x45\xdf\xa3\x00\x00\x00\x00")
                .unwrap()
                .media_type,
            "video/mp4"
        );
        assert_eq!(
            VideoInput::from_bytes("video/mpeg", &mpeg_ts_bytes())
                .unwrap()
                .media_type,
            "video/mpeg"
        );
        // The QuickTime alias canonicalizes to video/mov.
        assert_eq!(
            VideoInput::from_bytes("video/quicktime", b"\x00\x00\x00\x14ftypqt  ")
                .unwrap()
                .media_type,
            "video/mov"
        );

        assert!(VideoInput::from_bytes("video/x-flv", b"\x00\x00\x00\x18ftypflv").is_err());
        assert!(VideoInput::from_bytes("video/mp4", b"not-a-video-file").is_err());
        assert!(VideoInput::from_bytes("video/webm", b"\x00\x00\x00\x18ftypmp42").is_err());
        assert!(VideoInput::from_bytes("video/mp4", b"").is_err());
        assert!(VideoInput::new("video/mp4", "not*base64").is_err());
        assert!(VideoInput::new("video/mp4", "AAAA").is_err());
        let non_canonical = VideoInput {
            media_type: "video/quicktime".to_owned(),
            data_base64: VideoInput::from_bytes("video/mov", b"\x00\x00\x00\x14ftypqt  ")
                .unwrap()
                .data_base64,
        };
        assert!(non_canonical.validate().is_err());
        let oversized = vec![0_u8; MAX_VIDEO_BYTES + 1];
        assert!(VideoInput::from_bytes("video/mp4", &oversized).is_err());
        let oversized_base64 = "A".repeat(MAX_VIDEO_BASE64_BYTES + 4);
        assert!(VideoInput::new("video/mp4", oversized_base64).is_err());
    }

    #[test]
    fn multimodal_video_message_roundtrip_and_debug_never_dump_base64() {
        let video = VideoInput::from_bytes("video/mp4", b"\x00\x00\x00\x18ftypmp42").unwrap();
        let mut message = Message::with_videos("describe", vec![video]);
        message.created_at = time::OffsetDateTime::UNIX_EPOCH;
        let encoded = serde_json::to_string(&message).unwrap();
        let decoded: Message = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, message);
        assert_eq!(decoded.videos.len(), 1);
        assert_eq!(decoded.videos[0].media_type, "video/mp4");

        let sensitive = "A".repeat(64 * 1024);
        let video = VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: sensitive.clone(),
        };
        let rendered = format!("{video:?}");
        assert!(rendered.len() < 256, "{rendered}");
        assert!(!rendered.contains(&sensitive));
        assert!(rendered.contains("redacted"));
        assert!(rendered.contains("65536"));
    }

    #[test]
    fn image_input_validation_roundtrip_and_size_bounds() {
        for (media_type, bytes) in [
            ("image/png", b"\x89PNG\r\n\x1a\n".as_slice()),
            ("image/jpeg", b"\xff\xd8\xff".as_slice()),
            ("image/gif", b"GIF89a".as_slice()),
            ("image/webp", b"RIFF\0\0\0\0WEBP".as_slice()),
        ] {
            let image = ImageInput::from_bytes(media_type, bytes, None).unwrap();
            image.validate().unwrap();
            assert_eq!(image.media_type, media_type);
            assert_eq!(image.decoded_len(), bytes.len());
            let decoded = ImageInput::new(media_type, &image.data_base64, None).unwrap();
            assert_eq!(decoded, image);
        }
        assert_eq!(
            ImageInput::from_bytes("image/jpg", b"\xff\xd8\xff", None)
                .unwrap()
                .media_type,
            "image/jpeg"
        );

        assert!(ImageInput::from_bytes("image/svg+xml", b"<svg>", None).is_err());
        assert!(ImageInput::from_bytes("image/png", b"\xff\xd8\xff", None).is_err());
        assert!(ImageInput::new("image/png", "not*base64", None).is_err());
        assert!(ImageInput::new("image/png", "/9j/", None).is_err());
        assert!(
            ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", Some("huge".to_owned()))
                .is_err()
        );
        let oversized = vec![0_u8; MAX_IMAGE_BYTES + 1];
        assert!(ImageInput::from_bytes("image/png", &oversized, None).is_err());
        let oversized_base64 = "A".repeat(MAX_IMAGE_BASE64_BYTES + 4);
        assert!(ImageInput::new("image/png", oversized_base64, None).is_err());
    }

    #[test]
    fn multimodal_message_roundtrip_and_debug_never_dump_base64() {
        let image = ImageInput::from_bytes("image/png", b"\x89PNG\r\n\x1a\n", None).unwrap();
        let mut message = Message::with_images("describe", vec![image]);
        message.created_at = time::OffsetDateTime::UNIX_EPOCH;
        let encoded = serde_json::to_string(&message).unwrap();
        assert!(encoded.contains("iVBORw0KGgo="));
        let decoded: Message = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, message);

        let sensitive = "A".repeat(2 * 1024 * 1024);
        let image = ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: sensitive.clone(),
            detail: Some("high".to_owned()),
        };
        let rendered = format!("{image:?}");
        assert!(rendered.len() < 256, "{rendered}");
        assert!(!rendered.contains(&sensitive));
        assert!(rendered.contains("redacted"));
        assert!(rendered.contains("2097152"));
    }

    #[test]
    fn session_id_uniqueness_and_display() {
        let a = SessionId::generate();
        let b = SessionId::generate();
        assert_ne!(a, b);
        assert_ne!(a.as_str(), "");
        assert_eq!(a.to_string(), a.as_str());
    }

    #[test]
    fn error_variants_preserve_diagnostics() {
        let e1 = HermesError::Config("bad yaml".into());
        let e2 = HermesError::Security("blocked".into());
        let e3 = HermesError::Timeout("max iterations".into());
        assert!(e1.to_string().contains("bad yaml"));
        assert!(e2.to_string().contains("blocked"));
        assert!(e3.to_string().contains("max iterations"));
    }
}
