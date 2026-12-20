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
