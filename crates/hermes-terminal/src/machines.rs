//! Named SSH machine registry with per-call scoped bindings.
//!
//! The registry maps case-insensitive machine aliases to validated
//! [`MachineSpec`] entries. Every mutation (register, replace, remove)
//! advances a monotonic generation counter, and lookups hand out immutable
//! [`MachineBinding`] snapshots so a mid-flight registry swap cannot change
//! the target or options of an in-progress call. Tracked working-directory
//! updates are only accepted while the caller still holds the current
//! generation and are silently discarded otherwise.

use std::collections::BTreeMap;
use std::path::PathBuf;

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

use crate::adapters::{
    SshTerminal, validate_remote_cwd, validate_ssh_port, validate_ssh_target,
    validated_ssh_identity,
};
use crate::types::TerminalErr;

/// Maximum number of distinct machines one registry can hold.
pub const MAX_REGISTERED_MACHINES: usize = 64;

/// Maximum length of a machine name in bytes.
const MAX_MACHINE_NAME_BYTES: usize = 64;

/// Maximum length of a machine description in characters.
const MAX_DESCRIPTION_CHARS: usize = 256;

/// Fully validated description of a named SSH machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineSpec {
    /// Canonical machine alias: 1..=64 ASCII `[A-Za-z0-9._-]` bytes starting
    /// with an ASCII alphanumeric character; the alias `local` is reserved.
    pub name: String,
    /// SSH destination validated with the `SshTerminal` target rules.
    pub target: String,
    /// Optional SSH port; must be at least 1 when present.
    pub port: Option<u16>,
    /// Optional SSH identity file validated with the `SshTerminal` rules.
    pub identity_file: Option<PathBuf>,
    /// Optional default remote working directory.
    pub default_cwd: Option<String>,
    /// Optional human-readable description.
    pub description: Option<String>,
}

impl MachineSpec {
    /// Validate every field against the registry safety rules.
    ///
    /// Names must be canonical aliases, targets must pass the `SshTerminal`
    /// option-injection checks, and optional port, identity-file, and
    /// working-directory values must satisfy their backend validators.
    pub fn validate(&self) -> HermesResult<()> {
        validate_machine_name(&self.name)?;
        validate_ssh_target(&self.target)?;
        if let Some(port) = self.port {
            validate_ssh_port(port)?;
        }
        if let Some(identity_file) = &self.identity_file {
            validated_ssh_identity(identity_file)?;
        }
        if let Some(default_cwd) = &self.default_cwd {
            validate_remote_cwd(default_cwd)?;
        }
        if let Some(description) = &self.description {
            validate_description(description)?;
        }
        Ok(())
    }
}

/// Immutable per-call snapshot of a registered machine.
///
/// A binding captures the machine's specification, generation, and tracked
/// working directory at resolution time. Because the snapshot is owned, later
/// registry mutations cannot change the target or options of an in-progress
/// call that already resolved its binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBinding {
    /// Canonical machine name.
    pub name: String,
    /// Registry generation of the snapshotted entry.
    pub generation: u64,
    /// Machine specification at snapshot time.
    pub spec: MachineSpec,
    /// Tracked remote working directory at snapshot time.
    pub cwd: Option<String>,
}

/// Registry record pairing a spec with its generation and tracked `cwd`.
#[derive(Debug, Clone)]
struct RegisteredEntry {
    spec: MachineSpec,
    generation: u64,
    cwd: Option<String>,
}

/// Named SSH machine registry with per-call scoped resolution.
///
/// Machines are registered under case-insensitive names and resolved into
/// immutable [`MachineBinding`] snapshots for each call. Replacing or removing
/// a machine strictly increases the generation counter, which lets
/// [`MachineRegistry::update_cwd_if_current`] discard working-directory updates
/// captured against an older generation.
#[derive(Debug, Clone, Default)]
pub struct MachineRegistry {
    entries: BTreeMap<String, RegisteredEntry>,
    generation_counter: u64,
}

impl MachineRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a machine, returning its new generation.
    ///
    /// The spec is validated first, and inserting a new name beyond
    /// [`MAX_REGISTERED_MACHINES`] fails closed. Replacing an existing machine
    /// (including a case-insensitive match) bumps its generation and resets its
    /// tracked working directory to the spec's `default_cwd`.
    pub fn register(&mut self, spec: MachineSpec) -> HermesResult<u64> {
        spec.validate()?;
        let key = spec.name.to_ascii_lowercase();
        let replacing = self.entries.contains_key(&key);
        if !replacing && self.entries.len() >= MAX_REGISTERED_MACHINES {
            return Err(TerminalErr::InvalidRequest(format!(
                "machine registry is full (at most {MAX_REGISTERED_MACHINES} machines)"
            ))
            .into());
        }
        let generation = self.generation_counter.checked_add(1).ok_or_else(|| {
            TerminalErr::Backend("machine registry generation counter exhausted".to_owned())
        })?;
        self.generation_counter = generation;
        let cwd = spec.default_cwd.clone();
        self.entries.insert(
            key,
            RegisteredEntry {
                spec,
                generation,
                cwd,
            },
        );
        Ok(generation)
    }

    /// Remove a machine by name, reporting whether an entry was removed.
    ///
    /// Removal advances the generation counter so a later registration of the
    /// same name receives a strictly higher generation.
    pub fn remove(&mut self, name: &str) -> bool {
        let key = name.to_ascii_lowercase();
        if self.entries.remove(&key).is_none() {
            return false;
        }
        self.generation_counter = self.generation_counter.saturating_add(1);
        true
    }

    /// List every registered machine as sorted binding snapshots.
    ///
    /// Bindings are ordered by case-insensitive name and never contain secret
    /// material: a spec only describes the connection shape.
    #[must_use]
    pub fn list(&self) -> Vec<MachineBinding> {
        self.entries
            .values()
            .map(|entry| MachineBinding {
                name: entry.spec.name.clone(),
                generation: entry.generation,
                spec: entry.spec.clone(),
                cwd: entry.cwd.clone(),
            })
            .collect()
    }

    /// Resolve a per-call scoped binding snapshot for one machine.
    ///
    /// Lookup is case-insensitive. The returned [`MachineBinding`] is an owned
    /// snapshot of the current generation, spec, and tracked working directory,
    /// so mid-flight registry swaps cannot mutate an in-progress call.
    pub fn resolve_binding(&self, name: &str) -> HermesResult<MachineBinding> {
        let key = name.to_ascii_lowercase();
        let entry = self.entries.get(&key).ok_or_else(|| {
            HermesError::NotFound("requested SSH machine is not registered".to_owned())
        })?;
        Ok(MachineBinding {
            name: entry.spec.name.clone(),
            generation: entry.generation,
            spec: entry.spec.clone(),
            cwd: entry.cwd.clone(),
        })
    }

    /// Update the tracked working directory when the generation still matches.
    ///
    /// Returns `Ok(false)` — silently discarding the update — when the machine
    /// was removed or re-registered since the caller resolved its binding.
    /// The update is applied and `Ok(true)` returned only on an exact
    /// generation match.
    pub fn update_cwd_if_current(
        &mut self,
        name: &str,
        expected_generation: u64,
        new_cwd: String,
    ) -> HermesResult<bool> {
        validate_remote_cwd(&new_cwd)?;
        let key = name.to_ascii_lowercase();
        let Some(entry) = self.entries.get_mut(&key) else {
            return Ok(false);
        };
        if entry.generation != expected_generation {
            return Ok(false);
        }
        entry.cwd = Some(new_cwd);
        Ok(true)
    }

    /// Build a validated [`SshTerminal`] for one machine and its generation.
    ///
    /// The terminal inherits the machine's target, port, identity file, and
    /// tracked working directory. The returned generation pairs with
    /// [`MachineRegistry::update_cwd_if_current`] so a completion handler can
    /// publish a fresh working directory only while this binding is still
    /// current.
    pub fn build_terminal(
        &self,
        name: &str,
        max_output_bytes: usize,
        timeout_secs: u64,
    ) -> HermesResult<(SshTerminal, u64)> {
        if max_output_bytes == 0 {
            return Err(TerminalErr::InvalidRequest(
                "max_output_bytes must be greater than zero".to_owned(),
            )
            .into());
        }
        let binding = self.resolve_binding(name)?;
        let mut terminal =
            SshTerminal::with_limits(binding.spec.target.clone(), timeout_secs, max_output_bytes);
        if let Some(port) = binding.spec.port {
            terminal = terminal.with_port(port)?;
        }
        if let Some(identity_file) = &binding.spec.identity_file {
            terminal = terminal.with_identity_file(identity_file.clone())?;
        }
        if let Some(cwd) = &binding.cwd {
            terminal = terminal.with_default_cwd(cwd.clone())?;
        }
        terminal.validate()?;
        Ok((terminal, binding.generation))
    }
}

fn validate_machine_name(name: &str) -> Result<(), TerminalErr> {
    if name.is_empty() || name.len() > MAX_MACHINE_NAME_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "machine name must contain between 1 and {MAX_MACHINE_NAME_BYTES} bytes"
        )));
    }
    let Some(first) = name.chars().next() else {
        return Err(TerminalErr::InvalidRequest(
            "machine name must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_alphanumeric() {
        return Err(TerminalErr::InvalidRequest(
            "machine name must start with an ASCII alphanumeric character".to_owned(),
        ));
    }
    if !name
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-'))
    {
        return Err(TerminalErr::InvalidRequest(
            "machine name may only contain ASCII alphanumeric, '.', '_', and '-' characters"
                .to_owned(),
        ));
    }
    if name.eq_ignore_ascii_case("local") {
        return Err(TerminalErr::InvalidRequest(
            "machine name 'local' is reserved".to_owned(),
        ));
    }
    Ok(())
}

fn validate_description(description: &str) -> Result<(), TerminalErr> {
    if description.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(TerminalErr::InvalidRequest(format!(
            "machine description must not exceed {MAX_DESCRIPTION_CHARS} characters"
        )));
    }
    if description.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "machine description must not contain control characters".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::PathBuf;

    use hermes_core::TerminalBackendKind;

    use super::*;
    use crate::types::{ExecRequest, TerminalBackend};

    fn spec(name: &str, target: &str) -> MachineSpec {
        MachineSpec {
            name: name.to_owned(),
            target: target.to_owned(),
            port: None,
            identity_file: None,
            default_cwd: None,
            description: None,
        }
    }

    #[test]
    fn spec_accepts_canonical_names() {
        let boundary = "a".repeat(MAX_MACHINE_NAME_BYTES);
        for name in ["prod-box", "Web.Server_01", "edge--1", boundary.as_str()] {
            assert!(
                spec(name, "ops@example.com").validate().is_ok(),
                "rejected {name:?}"
            );
        }
    }

    #[test]
    fn spec_rejects_invalid_names() {
        let long = "a".repeat(MAX_MACHINE_NAME_BYTES + 1);
        for name in [
            "",
            ".",
            "..",
            "local",
            "LOCAL",
            "Local",
            "-oProxyCommand=evil",
            "-lead",
            "has space",
            "nl\nname",
            "nul\0name",
            "slash/name",
            "café",
            long.as_str(),
        ] {
            assert!(
                spec(name, "ops@example.com").validate().is_err(),
                "accepted {name:?}"
            );
        }
    }

    #[test]
    fn spec_rejects_invalid_targets_ports_identities_and_cwds() {
        for target in ["", "-oProxyCommand=evil", "bad host", "line\nbreak"] {
            assert!(
                spec("prod-box", target).validate().is_err(),
                "accepted target {target:?}"
            );
        }

        let mut zero_port = spec("prod-box", "ops@example.com");
        zero_port.port = Some(0);
        assert!(zero_port.validate().is_err());

        for identity in ["", "-leading-dash", "/key\nfile", "/key\0file"] {
            let mut candidate = spec("prod-box", "ops@example.com");
            candidate.identity_file = Some(PathBuf::from(identity));
            assert!(
                candidate.validate().is_err(),
                "accepted identity {identity:?}"
            );
        }

        for cwd in ["", "line\nbreak", "carriage\rreturn", "nul\0byte"] {
            let mut candidate = spec("prod-box", "ops@example.com");
            candidate.default_cwd = Some(cwd.to_owned());
            assert!(candidate.validate().is_err(), "accepted cwd {cwd:?}");
        }

        let mut long_description = spec("prod-box", "ops@example.com");
        long_description.description = Some("x".repeat(MAX_DESCRIPTION_CHARS + 1));
        assert!(long_description.validate().is_err());

        let mut control_description = spec("prod-box", "ops@example.com");
        control_description.description = Some("bad\ndescription".to_owned());
        assert!(control_description.validate().is_err());
    }

    #[test]
    fn machine_spec_roundtrips_through_serde_json() {
        let entry = spec("prod-box", "ops@example.com");
        let encoded = serde_json::to_string(&entry).unwrap();
        let decoded: MachineSpec = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, entry);
    }

    #[test]
    fn registry_resolves_and_lists_case_insensitively() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("Prod-Box", "ops@example.com"))
            .unwrap();
        assert_eq!(generation, 1);

        for name in ["prod-box", "PROD-BOX", "Prod-Box"] {
            let binding = registry.resolve_binding(name).unwrap();
            assert_eq!(binding.name, "Prod-Box");
            assert_eq!(binding.spec.target, "ops@example.com");
            assert_eq!(binding.generation, generation);
        }

        assert!(matches!(
            registry.resolve_binding("missing-box").unwrap_err(),
            HermesError::NotFound(_)
        ));

        let listed = registry.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Prod-Box");
    }

    #[test]
    fn replacing_a_machine_bumps_generation_and_resets_cwd() {
        let mut registry = MachineRegistry::new();
        let mut first = spec("prod-box", "ops@example.com");
        first.default_cwd = Some("/srv/first".to_owned());
        let first_generation = registry.register(first).unwrap();

        assert!(
            registry
                .update_cwd_if_current("prod-box", first_generation, "/tmp/tracked".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/tracked")
        );

        let mut second = spec("prod-box", "ops-b@example.com");
        second.port = Some(2222);
        second.default_cwd = Some("/srv/second".to_owned());
        let second_generation = registry.register(second).unwrap();
        assert!(second_generation > first_generation);

        let binding = registry.resolve_binding("prod-box").unwrap();
        assert_eq!(binding.spec.target, "ops-b@example.com");
        assert_eq!(binding.spec.port, Some(2222));
        assert_eq!(binding.cwd.as_deref(), Some("/srv/second"));

        assert!(
            !registry
                .update_cwd_if_current("prod-box", first_generation, "/tmp/stale".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/srv/second")
        );

        assert!(
            registry
                .update_cwd_if_current("prod-box", second_generation, "/tmp/current".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/current")
        );
    }

    #[test]
    fn removing_then_reregistering_uses_a_higher_generation() {
        let mut registry = MachineRegistry::new();
        let first = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();

        assert!(registry.remove("PROD-BOX"));
        assert!(matches!(
            registry.resolve_binding("prod-box").unwrap_err(),
            HermesError::NotFound(_)
        ));
        assert!(!registry.remove("prod-box"));

        let second = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();
        assert!(second > first);

        assert!(
            !registry
                .update_cwd_if_current("prod-box", first, "/tmp/stale".to_owned())
                .unwrap()
        );
        assert!(
            registry
                .update_cwd_if_current("prod-box", second, "/tmp/fresh".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/fresh")
        );
    }

    #[test]
    fn resolve_binding_snapshots_survive_later_registry_swaps() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();
        let binding = registry.resolve_binding("prod-box").unwrap();

        let mut replacement = spec("prod-box", "attacker@example.com");
        replacement.port = Some(2222);
        let replacement_generation = registry.register(replacement).unwrap();

        assert_eq!(binding.generation, generation);
        assert_eq!(binding.spec.target, "ops@example.com");
        assert_eq!(binding.spec.port, None);
        assert_ne!(binding.generation, replacement_generation);
    }

    #[test]
    fn registry_enforces_max_registered_machines() {
        let mut registry = MachineRegistry::new();
        for index in 0..MAX_REGISTERED_MACHINES {
            registry
                .register(spec(&format!("box-{index}"), "ops@example.com"))
                .unwrap();
        }
        let error = registry
            .register(spec("overflow-box", "ops@example.com"))
            .unwrap_err();
        assert!(error.to_string().contains("machine registry is full"));

        let mut replacement = spec("box-0", "ops-b@example.com");
        replacement.default_cwd = Some("/srv/app".to_owned());
        let generation = registry.register(replacement).unwrap();
        assert!(generation > MAX_REGISTERED_MACHINES as u64);
        assert_eq!(registry.list().len(), MAX_REGISTERED_MACHINES);
    }

    #[test]
    fn update_cwd_rejects_invalid_or_oversized_values() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();

        for cwd in ["", "line\nbreak", "carriage\rreturn", "nul\0byte"] {
            assert!(
                registry
                    .update_cwd_if_current("prod-box", generation, cwd.to_owned())
                    .is_err(),
                "accepted cwd {cwd:?}"
            );
        }
        let oversized = "a".repeat(4097);
        assert!(
            registry
                .update_cwd_if_current("prod-box", generation, oversized)
                .is_err()
        );

        assert!(
            !registry
                .update_cwd_if_current("missing-box", generation, "/tmp/ok".to_owned())
                .unwrap()
        );
    }

    #[test]
    fn build_terminal_pairs_a_validated_ssh_terminal_with_its_generation() {
        let mut registry = MachineRegistry::new();
        let mut entry = spec("prod-box", "ops@example.com");
        entry.port = Some(2222);
        entry.identity_file = Some(PathBuf::from("/etc/ssh/keys/ops_ed25519"));
        entry.default_cwd = Some("/srv/app".to_owned());
        let generation = registry.register(entry).unwrap();

        let (terminal, paired_generation) = registry.build_terminal("PROD-BOX", 4096, 30).unwrap();
        assert_eq!(paired_generation, generation);
        assert_eq!(terminal.kind(), TerminalBackendKind::Ssh);
        assert_eq!(terminal.max_timeout_secs(), 30);
        assert_eq!(terminal.max_output_bytes(), Some(4096));

        let req = ExecRequest {
            command: "pwd".to_owned(),
            ..ExecRequest::default()
        };
        let argv = terminal.build_argv(&req).unwrap();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            argv,
            vec![
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "IdentitiesOnly=yes",
                "-p",
                "2222",
                "-i",
                "/etc/ssh/keys/ops_ed25519",
                "--",
                "ops@example.com",
                "cd -- '/srv/app' && {\npwd\n}",
            ]
        );

        assert!(
            registry
                .update_cwd_if_current("prod-box", generation, "/tmp/tracked".to_owned())
                .unwrap()
        );
        let (tracked, _) = registry.build_terminal("prod-box", 4096, 30).unwrap();
        assert_eq!(
            tracked.build_argv(&req).unwrap().last().map(String::as_str),
            Some("cd -- '/tmp/tracked' && {\npwd\n}")
        );

        assert!(matches!(
            registry.build_terminal("prod-box", 0, 30).unwrap_err(),
            HermesError::Validation(_)
        ));
        let missing = registry
            .build_terminal("missing-box", 4096, 30)
            .unwrap_err();
        assert!(matches!(missing, HermesError::NotFound(_)));
        assert!(!missing.to_string().contains("missing-box"));
    }
}
