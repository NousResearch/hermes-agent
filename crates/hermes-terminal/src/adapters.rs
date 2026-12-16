//! Hardened command adapters for isolated Docker, SSH, and Kubernetes backends.

use std::collections::BTreeMap;
use std::path::PathBuf;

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
#[derive(Debug, Clone)]
pub struct SshTerminal {
    target: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
}

impl SshTerminal {
    /// Create an SSH backend with default timeout and output bounds.
    pub fn new(target: impl Into<String>) -> Self {
        Self::with_limits(target, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create an SSH backend with explicit defaults.
    pub fn with_limits(
        target: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            target: target.into(),
            default_timeout_secs,
            default_max_output_bytes,
        }
    }

    /// Validate the SSH destination and reject option-injection targets.
    pub fn validate(&self) -> HermesResult<()> {
        validate_ssh_target(&self.target)?;
        Ok(())
    }

    /// Build a pure SSH argv for inspection and unit testing.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        validate_ssh_target(&self.target)?;
        Ok(vec![
            "ssh".to_owned(),
            "-o".to_owned(),
            "BatchMode=yes".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=accept-new".to_owned(),
            "--".to_owned(),
            self.target.clone(),
            req.command.clone(),
        ])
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

fn validate_ssh_target(target: &str) -> Result<(), TerminalErr> {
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
