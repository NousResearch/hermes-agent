//! Safe profile diagnostics that report key presence without exposing credentials.

use hermes_core::{HermesConfig, HermesError, SecretScope};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use serde::Serialize;

use crate::Cli;
use crate::app::{apply_runtime_overrides, provider_secret_name, resolve_home};
use crate::output::{Printer, redact_display_text};

/// One PASS/WARN diagnostic result.
#[derive(Debug, Serialize)]
struct DoctorCheck {
    name: &'static str,
    status: &'static str,
    detail: String,
}

/// Complete, secret-free doctor report.
#[derive(Debug, Serialize)]
struct DoctorReport {
    profile: String,
    home: String,
    status: &'static str,
    passed: usize,
    warnings: usize,
    checks: Vec<DoctorCheck>,
}

/// Inspect layout, configuration, secrets permissions, database, skills, and provider keys.
#[allow(clippy::too_many_lines)]
pub(crate) fn execute(cli: &Cli, printer: &mut Printer<'_>) -> hermes_core::HermesResult<()> {
    let home = resolve_home(cli)?;
    let mut checks = Vec::new();

    if home.root().is_dir() {
        pass(
            &mut checks,
            "home",
            format!("profile home is {}", home.display_path()),
        );
    } else {
        warn(
            &mut checks,
            "home",
            format!(
                "profile home {} is missing; run `hermes setup`",
                home.display_path()
            ),
        );
    }

    let loaded_secrets = SecretScope::load(
        &home.env_file(),
        home.profile() == hermes_core::DEFAULT_PROFILE,
    );
    let fallback_secrets = SecretScope::in_memory();

    let config_path = home.config_file();
    let mut config = match HermesConfig::load(&config_path) {
        Ok(config) if config_path.is_file() => {
            pass(&mut checks, "config", "config.yaml is valid".to_owned());
            config
        }
        Ok(config) => {
            warn(
                &mut checks,
                "config",
                "config.yaml is absent; defaults are available".to_owned(),
            );
            config
        }
        Err(error) => {
            let secrets = loaded_secrets.as_ref().unwrap_or(&fallback_secrets);
            warn(
                &mut checks,
                "config",
                format!(
                    "config.yaml is invalid: {}",
                    redact_display_text(&error.to_string(), secrets)
                ),
            );
            HermesConfig::default()
        }
    };

    let ignored_config_sections =
        HermesConfig::ignored_top_level_keys_from_path(&config_path).unwrap_or_default();
    if !ignored_config_sections.is_empty() {
        warn(
            &mut checks,
            "config sections this build ignores",
            ignored_config_sections.join(", "),
        );
    }

    let loaded_secrets = match loaded_secrets {
        Ok(mut secrets) => {
            check_env_permissions(&home, &mut checks);
            if let Err(error) = apply_effective_overrides(cli, &mut config, &mut secrets) {
                warn(
                    &mut checks,
                    "overrides",
                    format!(
                        "effective runtime overrides could not be applied: {}",
                        redact_display_text(&error.to_string(), &secrets)
                    ),
                );
            }
            check_provider_key(&config, &secrets, &mut checks);
            Some(secrets)
        }
        Err(error) => {
            warn(
                &mut checks,
                "secrets",
                format!(
                    ".env could not be loaded safely: {}",
                    redact_display_text(&error.to_string(), &SecretScope::in_memory())
                ),
            );
            None
        }
    };
    let secrets = loaded_secrets.as_ref().unwrap_or(&fallback_secrets);

    if home.db_file().is_file() {
        match StateStore::open(&home.db_file()).and_then(|store| store.list_sessions(1, 0)) {
            Ok(_) => pass(
                &mut checks,
                "state.db",
                "state.db opens and its schema is readable".to_owned(),
            ),
            Err(error) => warn(
                &mut checks,
                "state.db",
                format!(
                    "state.db failed its integrity read: {}",
                    redact_display_text(&error.to_string(), secrets)
                ),
            ),
        }
    } else {
        warn(
            &mut checks,
            "state.db",
            "state.db is absent; run `hermes setup`".to_owned(),
        );
    }

    match SkillManager::new(&home, Vec::new()).discover() {
        Ok(skills) => pass(
            &mut checks,
            "skills",
            format!("{} skill(s) discovered", skills.len()),
        ),
        Err(error) => warn(
            &mut checks,
            "skills",
            format!(
                "skill discovery failed: {}",
                redact_display_text(&error.to_string(), secrets)
            ),
        ),
    }

    let passed = checks.iter().filter(|check| check.status == "PASS").count();
    let warnings = checks.len().saturating_sub(passed);
    let status = if warnings == 0 { "PASS" } else { "WARN" };
    let report = DoctorReport {
        profile: home.profile().to_owned(),
        home: home.display_path(),
        status,
        passed,
        warnings,
        checks,
    };

    if printer.json {
        return printer.value(&report);
    }

    printer.line(&format!("Hermes doctor — {}", report.status))?;
    printer.line(&format!("Profile: {}", report.profile))?;
    printer.line(&format!("Home: {}", report.home))?;
    for check in &report.checks {
        printer.line(&format!(
            "{} {:<10} {}",
            check.status, check.name, check.detail
        ))?;
    }
    printer.line(&format!(
        "Summary: {} passed, {} warning(s)",
        report.passed, report.warnings
    ))
}

fn check_env_permissions(home: &hermes_core::HermesHome, checks: &mut Vec<DoctorCheck>) {
    if !home.env_file().exists() {
        return warn(
            checks,
            ".env",
            ".env is absent; provider credentials are not configured in the profile".to_owned(),
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(home.env_file()).map(|metadata| metadata.permissions().mode()) {
            Ok(mode) if mode.trailing_zeros() >= 6 => {
                pass(checks, ".env", ".env permissions are owner-only".to_owned());
            }
            Ok(mode) => warn(
                checks,
                ".env",
                format!(
                    ".env permissions are too open (mode {:o}); use 0600",
                    mode & 0o777
                ),
            ),
            Err(error) => warn(
                checks,
                ".env",
                format!(".env permissions could not be inspected: {error}"),
            ),
        }
    }

    #[cfg(not(unix))]
    {
        pass(checks, ".env", ".env is present and parseable".to_owned());
    }
}

/// Resolve the effective runtime provider for the key check: the config-driven
/// `provider: local` endpoint uses its scoped `LOCAL_API_KEY`, followed by the
/// CLI `--provider` override applied by `effective_config`. Checking anything
/// else would report the raw `config.yaml` provider, which is not the provider
/// that serves requests.
fn apply_effective_overrides(
    cli: &Cli,
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
) -> hermes_core::HermesResult<()> {
    apply_runtime_overrides(config, secrets)?;
    if let Some(provider) = &cli.provider {
        let provider = provider.trim();
        if provider.is_empty() {
            return Err(HermesError::Validation(
                "--provider must not be empty".to_owned(),
            ));
        }
        provider.clone_into(&mut config.provider);
    }
    Ok(())
}

fn check_provider_key(config: &HermesConfig, secrets: &SecretScope, checks: &mut Vec<DoctorCheck>) {
    // Only the provider's own scoped key confirms readiness: the runtime resolver
    // never sends an ambient vendor key such as OPENAI_API_KEY to a `local` or
    // `compatible` custom endpoint (those key LOCAL_API_KEY/COMPATIBLE_API_KEY),
    // so its presence must not report a confirmed credential here either.
    let key_name = provider_secret_name(&config.provider);
    if secrets.get(key_name).is_some() {
        pass(
            checks,
            "provider key",
            format!("credential presence confirmed for {}", config.provider),
        );
    } else {
        warn(
            checks,
            "provider key",
            format!("{key_name} is not present in the profile or process environment"),
        );
    }
}

fn pass(checks: &mut Vec<DoctorCheck>, name: &'static str, detail: String) {
    checks.push(DoctorCheck {
        name,
        status: "PASS",
        detail,
    });
}

fn warn(checks: &mut Vec<DoctorCheck>, name: &'static str, detail: String) {
    checks.push(DoctorCheck {
        name,
        status: "WARN",
        detail,
    });
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use clap::Parser;

    use super::*;

    #[test]
    fn doctor_does_not_confirm_custom_endpoints_with_the_ambient_openai_key() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        for (provider, key_name) in [
            ("compatible", "COMPATIBLE_API_KEY"),
            ("local", "LOCAL_API_KEY"),
        ] {
            let cfg = HermesConfig {
                provider: provider.to_owned(),
                ..HermesConfig::default()
            };
            let mut checks = Vec::new();
            check_provider_key(&cfg, &secrets, &mut checks);
            assert_eq!(checks.len(), 1);
            assert_eq!(checks[0].status, "WARN");
            assert!(checks[0].detail.contains(key_name));

            secrets.set(key_name, "sk-own-endpoint").unwrap();
            checks.clear();
            check_provider_key(&cfg, &secrets, &mut checks);
            assert_eq!(checks.len(), 1);
            assert_eq!(checks[0].status, "PASS");

            assert!(secrets.remove(key_name));
        }
    }

    #[test]
    fn doctor_checks_the_configured_local_provider_and_scoped_key() {
        // A config-driven `local` provider requires its scoped key, so an
        // ambient OpenAI key must not confirm readiness.
        let cli = Cli::try_parse_from(["hermes", "doctor"]).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let mut config = HermesConfig {
            provider: "local".to_owned(),
            base_url: Some("http://127.0.0.1:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        assert_eq!(config.base_url.as_deref(), Some("http://127.0.0.1:8080/v1"));
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("LOCAL_API_KEY"));

        // `LOCAL_API_KEY` confirms the effective credential without any
        // ambient OpenAI key.
        let mut secrets = SecretScope::in_memory();
        secrets.set("LOCAL_API_KEY", "sk-local").unwrap();
        let mut config = HermesConfig {
            provider: "local".to_owned(),
            base_url: Some("http://127.0.0.1:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
        assert!(checks[0].detail.contains("local"));

        // The CLI `--provider` override redirects the check away from the
        // configured provider.
        let cli = Cli::try_parse_from(["hermes", "--provider", "local", "doctor"]).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let mut config = HermesConfig {
            provider: "openai".to_owned(),
            ..HermesConfig::default()
        };
        apply_effective_overrides(&cli, &mut config, &mut secrets).unwrap();
        assert_eq!(config.provider, "local");
        let mut checks = Vec::new();
        check_provider_key(&config, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("LOCAL_API_KEY"));
    }

    #[test]
    fn doctor_resolves_preset_secret_names_without_borrowing_openai_key() {
        assert_eq!(provider_secret_name("groq"), "GROQ_API_KEY");
        assert_eq!(provider_secret_name("grok"), "XAI_API_KEY");
        assert_eq!(provider_secret_name("HF"), "HF_TOKEN");
        assert_eq!(provider_secret_name("lmstudio"), "LMSTUDIO_API_KEY");
        assert_eq!(provider_secret_name("lm-studio"), "LMSTUDIO_API_KEY");
        assert_eq!(provider_secret_name("local"), "LOCAL_API_KEY");
        assert_eq!(provider_secret_name("unknown"), "OPENAI_API_KEY");

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-openai-only").unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let mut checks = Vec::new();
        check_provider_key(&cfg, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "WARN");
        assert!(checks[0].detail.contains("GROQ_API_KEY"));

        secrets.set("XAI_API_KEY", "sk-xai").unwrap();
        let alias_cfg = HermesConfig {
            provider: "grok".to_owned(),
            ..HermesConfig::default()
        };
        checks.clear();
        check_provider_key(&alias_cfg, &secrets, &mut checks);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, "PASS");
    }
}
