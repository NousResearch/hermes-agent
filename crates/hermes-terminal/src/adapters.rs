//! Hardened command adapters for isolated Docker, SSH, and Kubernetes backends.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, TerminalBackendKind, TerminalConfig};

use crate::local::{
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, LocalTerminal, MAX_TIMEOUT_SECS, RedactScopes,
    RunOptions, run_argv_with_options,
};
use crate::types::{ExecOutput, ExecRequest, TerminalBackend, TerminalErr};

/// Default namespace used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_NAMESPACE: &str = "default";

/// Default dedicated pod name used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_POD: &str = "hermes-terminal";

/// Docker-backed isolated terminal using a hardened, networkless container.
#[derive(Debug, Clone)]
pub struct DockerTerminal {
    image: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
}

impl DockerTerminal {
    /// Create a Docker backend with default timeout and output bounds.
    pub fn new(image: impl Into<String>) -> Self {
        Self::with_limits(image, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a Docker backend with explicit defaults.
    pub fn with_limits(
        image: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            image: image.into(),
            default_timeout_secs,
            default_max_output_bytes,
        }
    }

    /// Validate the configured image name.
    pub fn validate(&self) -> HermesResult<()> {
        validate_docker_image(&self.image)?;
        Ok(())
    }

    /// Build a pure, hardened Docker argv for inspection and unit testing.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        validate_docker_image(&self.image)?;
        Ok(vec![
            "docker".to_owned(),
            "run".to_owned(),
            "--rm".to_owned(),
            "--network=none".to_owned(),
            "--read-only".to_owned(),
            "--cap-drop=ALL".to_owned(),
            "--security-opt=no-new-privileges".to_owned(),
            "--pids-limit=256".to_owned(),
            "--memory=512m".to_owned(),
            "-i".to_owned(),
            self.image.clone(),
            "sh".to_owned(),
            "-c".to_owned(),
            req.command.clone(),
        ])
    }
}

#[async_trait]
impl TerminalBackend for DockerTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Docker
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "docker")?;
        let argv = self.build_argv(req)?;
        run_remote_argv(
            &argv,
            req,
            self.max_timeout_secs(),
            self.default_max_output_bytes,
            "docker",
        )
        .await
    }
}

/// SSH-backed remote terminal using strict host-key and option handling.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone)]
pub struct SshTerminal {
    target: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    port: Option<u16>,
    identity_file: Option<PathBuf>,
    default_cwd: Option<String>,
}

impl SshTerminal {
    /// Create an SSH backend with default timeout and output bounds.
    pub fn new(target: impl Into<String>) -> Self {
        Self::with_limits(target, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create an SSH backend with explicit defaults.
    ///
    /// Optional port, identity-file, and remote working-directory settings
    /// default to `None` and can be attached with the `with_*` builders.
    pub fn with_limits(
        target: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            target: target.into(),
            default_timeout_secs,
            default_max_output_bytes,
            port: None,
            identity_file: None,
            default_cwd: None,
        }
    }

    /// Select a non-zero remote SSH port for this backend.
    ///
    /// Port `0` fails closed at construction instead of at argv build time.
    pub fn with_port(mut self, port: u16) -> HermesResult<Self> {
        validate_ssh_port(port)?;
        self.port = Some(port);
        Ok(self)
    }

    /// Attach an SSH identity file used with `IdentitiesOnly=yes`.
    ///
    /// The path must be valid UTF-8, non-empty, at most 4096 bytes, free of
    /// control characters, and must not start with `'-'` so it cannot be
    /// mistaken for an ssh option. The path is passed as a single argv
    /// element and is never interpolated into a shell.
    pub fn with_identity_file(mut self, identity_file: impl Into<PathBuf>) -> HermesResult<Self> {
        let identity_file = identity_file.into();
        validated_ssh_identity(&identity_file)?;
        self.identity_file = Some(identity_file);
        Ok(self)
    }

    /// Attach a default remote working directory.
    ///
    /// When a request carries its own `cwd`, that path takes precedence for
    /// the call. Otherwise commands are wrapped as a compound group
    /// `cd -- '<escaped>' && {\n<command>\n}` using POSIX single-quote escaping.
    pub fn with_default_cwd(mut self, default_cwd: impl Into<String>) -> HermesResult<Self> {
        let default_cwd = default_cwd.into();
        validate_remote_cwd(&default_cwd)?;
        self.default_cwd = Some(default_cwd);
        Ok(self)
    }

    /// Validate the SSH destination and reject option-injection targets.
    pub fn validate(&self) -> HermesResult<()> {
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
        Ok(())
    }

    /// Build a pure SSH argv for inspection and unit testing.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        validate_ssh_target(&self.target)?;
        let mut argv = vec![
            "ssh".to_owned(),
            "-o".to_owned(),
            "BatchMode=yes".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=accept-new".to_owned(),
        ];
        if self.identity_file.is_some() {
            argv.push("-o".to_owned());
            argv.push("IdentitiesOnly=yes".to_owned());
        }
        if let Some(port) = self.port {
            validate_ssh_port(port)?;
            argv.push("-p".to_owned());
            argv.push(port.to_string());
        }
        if let Some(identity_file) = &self.identity_file {
            argv.push("-i".to_owned());
            argv.push(validated_ssh_identity(identity_file)?.to_owned());
        }
        argv.push("--".to_owned());
        argv.push(self.target.clone());
        argv.push(self.remote_command(req)?);
        Ok(argv)
    }

    /// Compose the remote command, prefixing a POSIX-escaped `cd` when an
    /// effective working directory is configured for the call.
    fn remote_command(&self, req: &ExecRequest) -> Result<String, TerminalErr> {
        let effective_cwd = match req.cwd.as_deref() {
            Some(path) => Some(path.to_str().ok_or_else(|| {
                TerminalErr::InvalidRequest(
                    "ssh request cwd must be valid UTF-8 for remote execution".to_owned(),
                )
            })?),
            None => self.default_cwd.as_deref(),
        };
        let Some(cwd) = effective_cwd else {
            return Ok(req.command.clone());
        };
        if req.command.trim().is_empty() {
            return Err(TerminalErr::InvalidRequest(
                "SSH command must not be empty".to_owned(),
            ));
        }
        validate_remote_cwd(cwd)?;
        let escaped = cwd.replace('\'', "'\\''");
        Ok(format!("cd -- '{escaped}' && {{\n{}\n}}", req.command))
    }
}

#[async_trait]
impl TerminalBackend for SshTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Ssh
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "ssh")?;
        let argv = self.build_argv(req)?;
        run_remote_argv(
            &argv,
            req,
            self.max_timeout_secs(),
            self.default_max_output_bytes,
            "ssh",
        )
        .await
    }
}

/// Kubernetes execution backend using a KUBSEM-compatible `kubectl exec` argv
/// against a dedicated pod.
#[derive(Debug, Clone)]
pub struct KubernetesTerminal {
    namespace: String,
    pod: String,
    container: Option<String>,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
}

impl KubernetesTerminal {
    /// Create a Kubernetes backend targeting `pod` in `namespace`.
    pub fn new(namespace: impl Into<String>, pod: impl Into<String>) -> Self {
        Self::with_limits(
            namespace,
            pod,
            DEFAULT_TIMEOUT_SECS,
            DEFAULT_MAX_OUTPUT_BYTES,
        )
    }

    /// Create a Kubernetes backend with explicit timeout and output bounds.
    pub fn with_limits(
        namespace: impl Into<String>,
        pod: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            pod: pod.into(),
            container: None,
            default_timeout_secs,
            default_max_output_bytes,
        }
    }

    /// Select a specific container within the target pod.
    pub fn with_container(mut self, container: impl Into<String>) -> Self {
        self.container = Some(container.into());
        self
    }

    /// Validate namespace, pod, and optional container names.
    pub fn validate(&self) -> HermesResult<()> {
        validate_kubernetes_namespace(&self.namespace)?;
        validate_kubernetes_pod(&self.pod)?;
        if let Some(container) = &self.container {
            validate_kubernetes_container(container)?;
        }
        Ok(())
    }

    /// Build a pure `kubectl exec` argv for inspection and unit testing.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        self.validate()?;
        let mut argv = vec![
            "kubectl".to_owned(),
            "exec".to_owned(),
            "--namespace".to_owned(),
            self.namespace.clone(),
        ];
        if let Some(container) = &self.container {
            argv.push("--container".to_owned());
            argv.push(container.clone());
        }
        argv.push(self.pod.clone());
        argv.push("--".to_owned());
        argv.push("sh".to_owned());
        argv.push("-c".to_owned());
        argv.push(req.command.clone());
        Ok(argv)
    }
}

#[async_trait]
impl TerminalBackend for KubernetesTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Kubernetes
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "kubernetes")?;
        let argv = self.build_argv(req)?;
        run_remote_argv(
            &argv,
            req,
            self.max_timeout_secs(),
            self.default_max_output_bytes,
            "kubernetes",
        )
        .await
    }
}

async fn run_remote_argv(
    argv: &[String],
    req: &ExecRequest,
    max_timeout_secs: u64,
    default_max_output_bytes: usize,
    backend_label: &str,
) -> HermesResult<ExecOutput> {
    let timeout_secs = req.timeout_secs.map_or(max_timeout_secs, |requested| {
        requested.clamp(1, max_timeout_secs)
    });
    let max_output_bytes = req
        .max_output_bytes
        .unwrap_or(default_max_output_bytes)
        .min(default_max_output_bytes);
    let env = BTreeMap::new();
    let secrets = RedactScopes::new(req.secrets.clone(), None);
    run_argv_with_options(
        argv,
        RunOptions {
            cwd: None,
            cwd_fd: None,
            env: &env,
            timeout_secs,
            max_output_bytes,
            backend_label,
            secrets: &secrets,
        },
    )
    .await
}

fn reject_host_env(req: &ExecRequest, backend: &str) -> HermesResult<()> {
    if req.env.is_empty() {
        Ok(())
    } else {
        Err(HermesError::Security(format!(
            "custom environment variables are not supported by the {backend} terminal backend; refusing to pass model input to the host CLI"
        )))
    }
}

/// Construct a terminal backend from typed workspace configuration.
///
/// Kubernetes configuration has no explicit pod field, so the registry uses
/// [`DEFAULT_KUBERNETES_POD`] in the configured namespace. Unsupported remote
/// providers fail closed rather than silently falling back to local execution.
pub fn backend_from_config(
    cfg: &TerminalConfig,
    cwd: PathBuf,
) -> HermesResult<Box<dyn TerminalBackend>> {
    if cfg.timeout_secs == 0 {
        return Err(HermesError::Config(
            "terminal.timeout_secs must be greater than zero".to_owned(),
        ));
    }
    if cfg.max_output_bytes == 0 {
        return Err(HermesError::Config(
            "terminal.max_output_bytes must be greater than zero".to_owned(),
        ));
    }

    match cfg.backend {
        TerminalBackendKind::Local => Ok(Box::new(LocalTerminal::with_limits(
            cwd,
            cfg.timeout_secs,
            cfg.max_output_bytes,
        ))),
        TerminalBackendKind::Docker => {
            let image = cfg.docker_image.as_ref().ok_or_else(|| {
                HermesError::Config(
                    "terminal.docker_image is required for the Docker backend".to_owned(),
                )
            })?;
            let backend =
                DockerTerminal::with_limits(image.clone(), cfg.timeout_secs, cfg.max_output_bytes);
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Ssh => {
            let target = cfg.ssh_target.as_ref().ok_or_else(|| {
                HermesError::Config(
                    "terminal.ssh_target is required for the SSH backend".to_owned(),
                )
            })?;
            let backend =
                SshTerminal::with_limits(target.clone(), cfg.timeout_secs, cfg.max_output_bytes);
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Kubernetes => {
            let namespace = cfg
                .k8s_namespace
                .as_deref()
                .unwrap_or(DEFAULT_KUBERNETES_NAMESPACE);
            let backend = KubernetesTerminal::with_limits(
                namespace,
                DEFAULT_KUBERNETES_POD,
                cfg.timeout_secs,
                cfg.max_output_bytes,
            );
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Modal | TerminalBackendKind::Daytona | TerminalBackendKind::Vercel => {
            Err(HermesError::Config(format!(
                "terminal backend {:?} is not available in this build",
                cfg.backend
            )))
        }
    }
}

fn validate_docker_image(image: &str) -> Result<(), TerminalErr> {
    if image.is_empty() || image.len() > 255 {
        return Err(TerminalErr::InvalidRequest(
            "docker image must contain between 1 and 255 bytes".to_owned(),
        ));
    }
    let Some(first) = image.chars().next() else {
        return Err(TerminalErr::InvalidRequest(
            "docker image must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_alphanumeric() {
        return Err(TerminalErr::InvalidRequest(
            "docker image must start with an alphanumeric character".to_owned(),
        ));
    }
    if !image.chars().all(|character| {
        character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '/' | ':' | '@' | '-')
    }) {
        return Err(TerminalErr::InvalidRequest(
            "docker image contains unsupported characters".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_ssh_target(target: &str) -> Result<(), TerminalErr> {
    if target.is_empty() || target.len() > 255 {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must contain between 1 and 255 bytes".to_owned(),
        ));
    }
    if target.starts_with('-') {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must not start with '-'".to_owned(),
        ));
    }
    if target
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must not contain whitespace or control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Maximum accepted length of an SSH identity file path in bytes.
pub(crate) const MAX_IDENTITY_FILE_BYTES: usize = 4096;

/// Maximum accepted length of a remote working directory in bytes.
pub(crate) const MAX_REMOTE_CWD_BYTES: usize = 4096;

pub(crate) fn validate_ssh_port(port: u16) -> Result<(), TerminalErr> {
    if port == 0 {
        return Err(TerminalErr::InvalidRequest(
            "ssh port must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn validated_ssh_identity(identity_file: &Path) -> Result<&str, TerminalErr> {
    let identity = identity_file.to_str().ok_or_else(|| {
        TerminalErr::InvalidRequest("ssh identity file path must be valid UTF-8".to_owned())
    })?;
    if identity.trim().is_empty() {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not be empty".to_owned(),
        ));
    }
    if identity.len() > MAX_IDENTITY_FILE_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "ssh identity file path must not exceed {MAX_IDENTITY_FILE_BYTES} bytes"
        )));
    }
    if identity.starts_with('-') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not start with '-'".to_owned(),
        ));
    }
    if identity.starts_with('~') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not start with '~'".to_owned(),
        ));
    }
    if identity.contains('%') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain OpenSSH '%' tokens".to_owned(),
        ));
    }
    if Path::new(identity)
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain parent-directory traversal".to_owned(),
        ));
    }
    if identity.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain control characters".to_owned(),
        ));
    }
    Ok(identity)
}

pub(crate) fn validate_remote_cwd(cwd: &str) -> Result<(), TerminalErr> {
    if cwd.trim().is_empty() {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not be empty".to_owned(),
        ));
    }
    if cwd == "-" {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not be '-'".to_owned(),
        ));
    }
    if cwd.len() > MAX_REMOTE_CWD_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "remote working directory must not exceed {MAX_REMOTE_CWD_BYTES} bytes"
        )));
    }
    if cwd.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not contain control characters".to_owned(),
        ));
    }
    Ok(())
}

fn validate_kubernetes_namespace(namespace: &str) -> Result<(), TerminalErr> {
    if is_dns_label(namespace) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(format!(
            "invalid Kubernetes namespace '{namespace}'"
        )))
    }
}

fn validate_kubernetes_pod(pod: &str) -> Result<(), TerminalErr> {
    if pod.is_empty() || pod.len() > 253 {
        return Err(TerminalErr::InvalidRequest(
            "Kubernetes pod name must contain between 1 and 253 bytes".to_owned(),
        ));
    }
    if pod.split('.').all(is_dns_label) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(format!(
            "invalid Kubernetes pod '{pod}'"
        )))
    }
}

fn validate_kubernetes_container(container: &str) -> Result<(), TerminalErr> {
    if is_dns_label(container) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(format!(
            "invalid Kubernetes container '{container}'"
        )))
    }
}

fn is_dns_label(value: &str) -> bool {
    if value.is_empty() || value.len() > 63 {
        return false;
    }
    let bytes = value.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    let Some(last) = bytes.last() else {
        return false;
    };
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return false;
    }
    if !last.is_ascii_lowercase() && !last.is_ascii_digit() {
        return false;
    }
    bytes
        .iter()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    #[test]
    fn ssh_without_options_keeps_legacy_argv() {
        let terminal = SshTerminal::with_limits("ops@example.com", 10, 128);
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
    }

    #[test]
    fn ssh_options_emit_identity_only_port_and_cwd_wrapping() {
        let terminal = SshTerminal::with_limits("ops@example.com", 30, 4096)
            .with_port(2222)
            .unwrap()
            .with_identity_file("/etc/ssh/keys/ops_ed25519")
            .unwrap()
            .with_default_cwd("/srv/app")
            .unwrap();
        terminal.validate().unwrap();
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
                "-o",
                "IdentitiesOnly=yes",
                "-p",
                "2222",
                "-i",
                "/etc/ssh/keys/ops_ed25519",
                "--",
                "ops@example.com",
                "cd -- '/srv/app' && {\necho remote\n}",
            ]
        );
    }

    #[test]
    fn ssh_default_cwd_single_quotes_are_posix_escaped() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/srv/it's")
            .unwrap();
        let argv = terminal.build_argv(&request("pwd")).unwrap();
        assert_eq!(
            argv.last().map(String::as_str),
            Some("cd -- '/srv/it'\\''s' && {\npwd\n}")
        );
    }

    #[test]
    fn ssh_request_cwd_overrides_the_default_cwd() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/default/dir")
            .unwrap();
        let mut req = request("pwd");
        req.cwd = Some(PathBuf::from("/request/dir"));
        let argv = terminal.build_argv(&req).unwrap();
        assert_eq!(
            argv.last().map(String::as_str),
            Some("cd -- '/request/dir' && {\npwd\n}")
        );
    }

    #[test]
    fn ssh_cwd_wrapping_preserves_posix_precedence_and_rejects_empty_command() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/srv/app")
            .unwrap();
        for cmd in [
            "false; rm -rf /",
            "a || b",
            "echo hi # comment",
            "sleep 1 &",
        ] {
            let argv = terminal.build_argv(&request(cmd)).unwrap();
            assert_eq!(
                argv.last().map(String::as_str),
                Some(format!("cd -- '/srv/app' && {{\n{cmd}\n}}").as_str())
            );
        }
        for empty in ["", "   ", "\t\n"] {
            assert!(
                matches!(
                    terminal.build_argv(&request(empty)),
                    Err(HermesError::Validation(_))
                ),
                "accepted empty command {empty:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn ssh_rejects_non_utf8_request_cwd() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let terminal = SshTerminal::new("ops@example.com");
        let mut req = request("pwd");
        req.cwd = Some(PathBuf::from(OsString::from_vec(vec![0xff, 0xfe])));
        assert!(terminal.build_argv(&req).is_err());
    }

    #[test]
    fn ssh_builder_rejects_invalid_options() {
        assert!(SshTerminal::new("ops@example.com").with_port(0).is_err());

        for identity in [
            "",
            "   ",
            "-oProxyCommand=evil",
            "/tmp/%r_key",
            "~other/.ssh/id_ed25519",
            "../id_ed25519",
            "/bad\npath",
            "/bad\0path",
        ] {
            assert!(
                SshTerminal::new("ops@example.com")
                    .with_identity_file(identity)
                    .is_err(),
                "accepted identity {identity:?}"
            );
        }

        for cwd in [
            "",
            "   ",
            "-",
            "line\nbreak",
            "carriage\rreturn",
            "nul\0byte",
        ] {
            assert!(
                SshTerminal::new("ops@example.com")
                    .with_default_cwd(cwd)
                    .is_err(),
                "accepted cwd {cwd:?}"
            );
        }
    }

    #[test]
    fn ssh_default_cwd_length_is_bounded() {
        let too_long = "a".repeat(MAX_REMOTE_CWD_BYTES + 1);
        assert!(
            SshTerminal::new("ops@example.com")
                .with_default_cwd(too_long)
                .is_err()
        );
        let exact = "a".repeat(MAX_REMOTE_CWD_BYTES);
        assert!(
            SshTerminal::new("ops@example.com")
                .with_default_cwd(exact)
                .is_ok()
        );
    }
}
