//! Tests for upstream configuration shapes and ignored top-level sections.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use std::path::Path;

use hermes_core::{GatewayConfig, HermesConfig, HermesError, HermesResult};

fn load_yaml(raw: &str) -> HermesResult<HermesConfig> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.yaml");
    std::fs::write(&path, raw).unwrap();
    HermesConfig::load(&path)
}

fn assert_base_url_rejected(base_url: &str) {
    for template in [
        "model:\n  default: test-model\n  base_url: {base_url:?}\n",
        "base_url: {base_url:?}\n",
        "fallbacks:\n  - provider: openai\n    base_url: {base_url:?}\n",
        "auxiliary:\n  summary:\n    base_url: {base_url:?}\n",
    ] {
        let raw = template.replace("{base_url:?}", &format!("{base_url:?}"));
        let message = match load_yaml(&raw) {
            Err(HermesError::Config(message)) => message,
            Err(error) => panic!("expected a configuration error, got {error}"),
            Ok(_) => panic!("expected base_url in {raw:?} to be rejected"),
        };
        assert!(message.contains("base_url"), "{message}");
    }
}

#[test]
fn upstream_example_config_loads() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.ancestors().nth(2).unwrap();
    let example = repo_root.join("cli-config.yaml.example");
    assert!(example.is_file(), "missing {}", example.display());
    HermesConfig::load(&example).unwrap();
}

#[test]
fn gateway_section_without_values_uses_defaults() {
    // A key followed only by comments is YAML null, not an empty mapping.
    let config = load_yaml("gateway:\n  # no settings\n").unwrap();
    assert_eq!(config.gateway, GatewayConfig::default());
}

#[test]
fn model_mapping_with_default_key_sets_model() {
    let config = load_yaml("model:\n  default: test-default\n").unwrap();
    assert_eq!(config.model, "test-default");
}

#[test]
fn model_mapping_with_model_key_sets_model() {
    let config = load_yaml("model:\n  model: test-model\n").unwrap();
    assert_eq!(config.model, "test-model");
}

#[test]
fn model_mapping_provider_auto_keeps_default_provider() {
    let config = load_yaml("model:\n  default: test-model\n  provider: \"  aUtO  \"\n").unwrap();
    assert_eq!(config.provider, HermesConfig::default().provider);
}

#[test]
fn model_mapping_base_url_sets_base_url() {
    let config = load_yaml(
        "model:\n  default: test-model\n  base_url: https://endpoint.example.invalid/v1\n",
    )
    .unwrap();
    assert_eq!(
        config.base_url.as_deref(),
        Some("https://endpoint.example.invalid/v1")
    );
}

#[test]
fn model_mapping_conflicting_provider_is_rejected() {
    let message = match load_yaml(
        "provider: top-provider\nmodel:\n  default: test-model\n  provider: mapped-provider\n",
    ) {
        Err(HermesError::Config(message)) => message,
        Err(error) => panic!("expected a configuration error, got {error}"),
        Ok(_) => panic!("expected a configuration error"),
    };
    assert!(message.contains("provider"), "{message}");
    assert!(message.contains("model.provider"), "{message}");
}

#[test]
fn model_string_still_loads() {
    let config = load_yaml("model: test-string\n").unwrap();
    assert_eq!(config.model, "test-string");
}

#[test]
fn ignored_top_level_keys_lists_unknown_sections() {
    let ignored =
        hermes_core::config::ignored_top_level_keys("cron:\n  enabled: true\nmodel: test-model\n")
            .unwrap();
    assert_eq!(ignored, vec!["cron".to_owned()]);
}

#[test]
fn display_language_accepts_encoding_suffixes() {
    for language in ["fr_FR.UTF-8", "zh-tw.UTF-8"] {
        let config = load_yaml(&format!(
            "display:\n  language: {}\n",
            serde_json::to_string(language).unwrap()
        ))
        .unwrap();
        assert_eq!(config.display.language, language);
    }
}

#[test]
fn display_language_rejects_traversal_and_unsafe_characters() {
    for language in [
        "",
        "   ",
        "../en",
        "en/fr",
        "en\x1b[31m",
        "../../etc/passwd",
        "en/../../etc",
        "en\\n",
        "en..US",
        ".en",
        "en.",
        "pt BR",
        "en\n",
        ".",
        "..",
    ] {
        let message = match load_yaml(&format!(
            "display:\n  language: {}\n",
            serde_json::to_string(language).unwrap()
        )) {
            Err(HermesError::Config(message)) => message,
            Err(error) => panic!("expected a configuration error for {language:?}, got {error}"),
            Ok(_) => panic!("expected display.language {language:?} to be rejected"),
        };
        assert!(message.contains("display.language"), "{message}");
    }

    // Length bound: 64 characters are accepted and 65 are rejected.
    assert!(
        load_yaml(&format!("display:\n  language: {}\n", "a".repeat(64))).is_ok(),
        "a 64-character display.language must be accepted"
    );
    assert!(
        load_yaml(&format!("display:\n  language: {}\n", "a".repeat(65))).is_err(),
        "a 65-character display.language must be rejected"
    );
}

#[test]
fn base_url_rejects_unsafe_authorities_paths_and_values() {
    for base_url in [
        "file:///etc/passwd",
        "ftp://endpoint.example.invalid/v1",
        "https://endpoint.example.invalid/\ty",
        "https://endpoint.example.invalid/v1 bad",
        "   ",
        "https://user:pass@example.com/v1",
        "https://example.com/v1/../admin",
        "https:///v1",
        "https://:8080/v1",
    ] {
        assert_base_url_rejected(base_url);
    }

    for raw in [
        "base_url: http://127.0.0.1:8080/v1\n",
        "base_url: https://[::1]:8443/v1\n",
        "base_url: https://endpoint.example.invalid/v1?a=1&b=2\n",
        "fallbacks:\n  - provider: openai\n    base_url: https://fallback.example.invalid/v1\n",
        "auxiliary:\n  summary:\n    base_url: https://summary.example.invalid/v1\n",
    ] {
        assert!(load_yaml(raw).is_ok(), "expected valid config {raw:?}");
    }

    // Length bound: a 2048-byte https URL is accepted.
    let prefix = "https://endpoint.example.invalid/";
    let maximal = format!("base_url: {}{}\n", prefix, "a".repeat(2_048 - prefix.len()));
    assert!(
        load_yaml(&maximal).is_ok(),
        "a 2048-byte base_url must be accepted"
    );

    let oversized = format!("base_url: {}{}\n", prefix, "a".repeat(2_049 - prefix.len()));
    assert!(
        load_yaml(&oversized).is_err(),
        "a 2049-byte base_url must be rejected"
    );
}

#[test]
fn base_url_rejects_backslash_and_encoded_parent_traversal_on_all_routes() {
    for base_url in [
        "https://endpoint.example.invalid/v1/%2e%2e/admin",
        "https://endpoint.example.invalid/v1/%2E./admin",
        "https://endpoint.example.invalid/v1/.%2e/admin",
        "https://endpoint.example.invalid/v1\\..\\admin",
    ] {
        assert_base_url_rejected(base_url);
    }
}
