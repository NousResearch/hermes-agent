//! Hardened command adapters for isolated Docker, SSH, and Kubernetes backends.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, TerminalBackendKind, TerminalConfig};
use hermes_security::boundary::{BoundaryFacts, DockerBoundaryConfig, derive_boundary_facts};

use crate::local::{
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, LocalTerminal, MAX_TIMEOUT_SECS, RedactScopes,
    RunOptions, run_argv_with_options,
};
use crate::types::{ExecOutput, ExecRequest, TerminalBackend, TerminalErr};

/// Default namespace used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_NAMESPACE: &str = "default";

/// Default dedicated pod name used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_POD: &str = "hermes-terminal";

/// In-container mount target for the optional Docker workspace bind mount.
pub const DEFAULT_DOCKER_MOUNT_TARGET: &str = "/workspace";

/// Default Docker container memory ceiling in megabytes.
pub const DEFAULT_DOCKER_MEMORY_MB: u32 = 512;

/// Minimum accepted Docker container memory ceiling in megabytes.
pub const MIN_DOCKER_MEMORY_MB: u32 = 64;

/// Maximum accepted Docker container memory ceiling in megabytes.
pub const MAX_DOCKER_MEMORY_MB: u32 = 16_384;

/// Default Docker container PID ceiling.
pub const DEFAULT_DOCKER_PIDS_LIMIT: u32 = 256;

/// Minimum accepted Docker container PID ceiling.
pub const MIN_DOCKER_PIDS_LIMIT: u32 = 16;

/// Maximum accepted Docker container PID ceiling.
pub const MAX_DOCKER_PIDS_LIMIT: u32 = 4_096;

/// Docker-backed isolated terminal using a hardened, networkless container.
///
/// The container rootfs stays read-only with no network, dropped
/// capabilities, and bounded memory and PID ceilings. An optional workspace
/// bind mount and tighter resource limits attach with the `with_*` builders.
#[derive(Debug, Clone)]
pub struct DockerTerminal {
    image: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    workspace_mount: Option<(PathBuf, bool)>,
    memory_mb: u32,
    pids_limit: u32,
}

impl DockerTerminal {
    /// Create a Docker backend with default timeout and output bounds.
    pub fn new(image: impl Into<String>) -> Self {
        Self::with_limits(image, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a Docker backend with explicit timeout and output bounds.
    ///
    /// The workspace bind mount starts unset and the memory and PID ceilings
    /// start at [`DEFAULT_DOCKER_MEMORY_MB`] and [`DEFAULT_DOCKER_PIDS_LIMIT`].
    pub fn with_limits(
        image: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            image: image.into(),
            default_timeout_secs,
            default_max_output_bytes,
            workspace_mount: None,
            memory_mb: DEFAULT_DOCKER_MEMORY_MB,
            pids_limit: DEFAULT_DOCKER_PIDS_LIMIT,
        }
    }

    /// Bind a host directory into the container at [`DEFAULT_DOCKER_MOUNT_TARGET`].
    ///
    /// The source is validated fail-closed: it must be an existing
    /// non-symlink directory whose input and canonical forms are valid
    /// UTF-8 without control characters, quotes (`"`, `'`), or the `,`, `:`,
    /// and `=` separators of Docker's `--mount` CSV syntax, and it must not
    /// resolve to a sensitive host root or a credential directory. The
    /// container rootfs stays read-only; only the mounted workspace becomes
    /// writable when `read_only` is false.
    ///
    /// # Errors
    ///
    /// Returns a validation or security error when the mount source is
    /// rejected; the half-built backend is dropped in that case.
    pub fn with_workspace_mount(
        mut self,
        host_dir: impl Into<PathBuf>,
        read_only: bool,
    ) -> HermesResult<Self> {
        let host_dir = host_dir.into();
        let canonical = validate_docker_mount_source(&host_dir)?;
        self.workspace_mount = Some((canonical, read_only));
        Ok(self)
    }

    /// Return the validated workspace bind mount, if configured.
    #[must_use]
    pub fn workspace_mount(&self) -> Option<(&Path, bool)> {
        self.workspace_mount
            .as_ref()
            .map(|(source, read_only)| (source.as_path(), *read_only))
    }

    /// Set the container memory ceiling in megabytes.
    ///
    /// # Errors
    ///
    /// Returns an error when `memory_mb` is outside
    /// `MIN_DOCKER_MEMORY_MB..=MAX_DOCKER_MEMORY_MB`.
    pub fn with_memory_mb(mut self, memory_mb: u32) -> HermesResult<Self> {
        if !(MIN_DOCKER_MEMORY_MB..=MAX_DOCKER_MEMORY_MB).contains(&memory_mb) {
            return Err(HermesError::Validation(format!(
                "docker memory must be between {MIN_DOCKER_MEMORY_MB} and {MAX_DOCKER_MEMORY_MB} megabytes"
            )));
        }
        self.memory_mb = memory_mb;
        Ok(self)
    }

    /// Set the container PID ceiling.
    ///
    /// # Errors
    ///
    /// Returns an error when `pids_limit` is outside
    /// `MIN_DOCKER_PIDS_LIMIT..=MAX_DOCKER_PIDS_LIMIT`.
    pub fn with_pids_limit(mut self, pids_limit: u32) -> HermesResult<Self> {
        if !(MIN_DOCKER_PIDS_LIMIT..=MAX_DOCKER_PIDS_LIMIT).contains(&pids_limit) {
            return Err(HermesError::Validation(format!(
                "docker pids limit must be between {MIN_DOCKER_PIDS_LIMIT} and {MAX_DOCKER_PIDS_LIMIT}"
            )));
        }
        self.pids_limit = pids_limit;
        Ok(self)
    }

    /// Validate the configured image name and workspace mount source.
    ///
    /// # Errors
    ///
    /// Returns an error when the image name is malformed or the configured
    /// workspace mount source is no longer an acceptable directory.
    pub fn validate(&self) -> HermesResult<()> {
        validate_docker_image(&self.image)?;
        if let Some((source, _)) = &self.workspace_mount {
            revalidate_configured_docker_mount(source)?;
        }
        Ok(())
    }

    /// Build a pure, hardened Docker argv for inspection and unit testing.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        validate_docker_image(&self.image)?;
        let mut argv = vec![
            "docker".to_owned(),
            "run".to_owned(),
            "--rm".to_owned(),
            "--network=none".to_owned(),
            "--read-only".to_owned(),
            "--cap-drop=ALL".to_owned(),
            "--security-opt=no-new-privileges".to_owned(),
            format!("--pids-limit={}", self.pids_limit),
            format!("--memory={}m", self.memory_mb),
            "-i".to_owned(),
        ];
        if let Some((configured, read_only)) = &self.workspace_mount {
            // Re-validate at argv-build time so a post-construction symlink,
            // intermediate-parent swap, or sensitive-directory swap cannot reach
            // the host CLI.
            let canonical = revalidate_configured_docker_mount(configured)?;
            let spec = format!(
                "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET}{}",
                canonical.display(),
                if *read_only { ",readonly" } else { "" }
            );
            argv.push("--mount".to_owned());
            argv.push(spec);
            argv.push("-w".to_owned());
            argv.push(DEFAULT_DOCKER_MOUNT_TARGET.to_owned());
        }
        argv.push(self.image.clone());
        argv.push("sh".to_owned());
        argv.push("-c".to_owned());
        argv.push(req.command.clone());
        Ok(argv)
    }

    /// Boundary configuration this backend applies to every container.
    ///
    /// The sandbox always runs without network, with a read-only root filesystem,
    /// and without added arguments or automatic read-only mounts. A configured
    /// workspace bind is carried as an explicit volume entry unless its source
    /// carries a volume-spec separator, in which case a valueless `--mount`
    /// sentinel is carried instead so the boundary listing fails closed rather
    /// than mis-splitting the host path.
    #[must_use]
    pub fn boundary_config(&self) -> DockerBoundaryConfig {
        let mut docker_volumes = Vec::new();
        let mut docker_extra_args = Vec::new();
        if let Some((source, read_only)) = &self.workspace_mount {
            let spec_safe = source
                .to_str()
                .is_some_and(|raw| !contains_forbidden_mount_char(raw));
            if spec_safe {
                docker_volumes.push(format!(
                    "{}:{DEFAULT_DOCKER_MOUNT_TARGET}{}",
                    source.display(),
                    if *read_only { ":ro" } else { "" }
                ));
            } else {
                docker_extra_args.push("--mount".to_owned());
            }
        }
        DockerBoundaryConfig {
            docker_volumes,
            docker_extra_args,
            docker_network: false,
            container_persistent: false,
            automatic_mounts: false,
            cwd: String::new(),
        }
    }

    /// Boundary facts an approval card shows for this backend.
    ///
    /// Availability stays configured unless the caller supplies a live probe
    /// result. A configured workspace bind is reported at the container mount
    /// target and marks host access. Any valid image name is accepted without
    /// inspecting the image's metadata, so the facts also carry a note that
    /// volumes the image declares itself are not listed.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        let mut facts = derive_boundary_facts(
            "docker",
            Some(&self.boundary_config()),
            self.workspace_mount.is_some(),
            crate::availability_from_probe(available),
        );
        facts.notes.push(
            "The image's declared volumes are not inspected; it may add container mounts."
                .to_owned(),
        );
        facts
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

    /// Boundary facts an approval card shows for this backend.
    ///
    /// The SSH host exposes its whole filesystem and its network policy is not
    /// reported, so network reach stays unknown. Availability stays configured
    /// unless the caller supplies a live probe result.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        derive_boundary_facts(
            "ssh",
            None,
            false,
            crate::availability_from_probe(available),
        )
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
    ///
    /// # Errors
    ///
    /// Returns an error when `container` is not an RFC 1123 DNS label
    /// (1-63 lowercase alphanumeric or `-` characters, not starting or
    /// ending with `-`).
    pub fn with_container(mut self, container: impl Into<String>) -> HermesResult<Self> {
        let container = container.into();
        validate_kubernetes_container(&container)?;
        self.container = Some(container);
        Ok(self)
    }

    /// Select a different target pod for this backend.
    ///
    /// # Errors
    ///
    /// Returns an error when `pod` is not an RFC 1123 DNS subdomain:
    /// 1-253 bytes of dot-separated DNS labels.
    pub fn with_pod(mut self, pod: impl Into<String>) -> HermesResult<Self> {
        let pod = pod.into();
        validate_kubernetes_pod(&pod)?;
        self.pod = pod;
        Ok(self)
    }

    /// Return the target pod name.
    #[must_use]
    pub fn pod(&self) -> &str {
        &self.pod
    }

    /// Return the optional target container name.
    #[must_use]
    pub fn container(&self) -> Option<&str> {
        self.container.as_deref()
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
            self.pod.clone(),
        ];
        if let Some(container) = &self.container {
            argv.push("-c".to_owned());
            argv.push(container.clone());
        }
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

/// Host directories that must never be exposed, even partially, as a Docker
/// workspace bind mount (including macOS canonical `/private/*` aliases and
/// container runtime state directories).
const DOCKER_MOUNT_BLOCKED_ROOTS: [&str; 24] = [
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/bin",
    "/sbin",
    "/usr",
    "/lib",
    "/lib64",
    "/run",
    "/var/run",
    "/var/lib/docker",
    "/var/lib/containerd",
    "/var/lib/kubelet",
    "/var/lib/containers",
    "/var/lib/crio",
    "/private/etc",
    "/private/var/run",
    "/private/var/root",
    "/private/var/db",
    "/private/var/lib/docker",
    "/private/var/lib/containerd",
];

/// Host directories that are too broad to expose as a workspace even though
/// their subdirectories stay eligible (for example `/tmp` scratch dirs and
/// macOS `/private/var/folders/...` temporary directories).
const DOCKER_MOUNT_BLOCKED_EXACT: [&str; 7] = [
    "/",
    "/home",
    "/tmp",
    "/var",
    "/Users",
    "/private/tmp",
    "/private/var",
];

/// Credential directory names rejected case-insensitively as any component of
/// a mount source.
const DOCKER_MOUNT_BLOCKED_COMPONENTS: [&str; 6] =
    [".ssh", ".gnupg", ".aws", ".kube", ".docker", ".codex"];

fn contains_forbidden_mount_char(value: &str) -> bool {
    value.chars().any(|character| {
        character.is_control() || matches!(character, ',' | ':' | '=' | '"' | '\'')
    })
}

fn check_docker_mount_blocklist(path: &Path) -> HermesResult<()> {
    for exact in DOCKER_MOUNT_BLOCKED_EXACT {
        if path == Path::new(exact) {
            return Err(HermesError::Security(format!(
                "docker workspace mount source {exact} is a sensitive host root and must not be mounted"
            )));
        }
    }
    for blocked in DOCKER_MOUNT_BLOCKED_ROOTS {
        if path.starts_with(blocked) {
            return Err(HermesError::Security(format!(
                "docker workspace mount source {} is inside sensitive host path {blocked}",
                path.display()
            )));
        }
    }
    for component in path.components() {
        if let Component::Normal(segment) = component
            && let Some(segment) = segment.to_str()
            && DOCKER_MOUNT_BLOCKED_COMPONENTS
                .iter()
                .any(|blocked| segment.eq_ignore_ascii_case(blocked))
        {
            return Err(HermesError::Security(format!(
                "docker workspace mount source {} must not expose credential directory '{segment}'",
                path.display()
            )));
        }
    }
    Ok(())
}

fn revalidate_configured_docker_mount(configured: &Path) -> HermesResult<PathBuf> {
    let canonical = validate_docker_mount_source(configured)?;
    if canonical != configured {
        return Err(HermesError::Security(format!(
            "docker workspace mount source {} changed target since configuration",
            configured.display()
        )));
    }
    Ok(canonical)
}

/// Validate a host directory intended for the Docker workspace bind mount.
///
/// Fail-closed checks: the input path must be non-empty valid UTF-8 without
/// control characters, quotes (`"`, `'`), or the `,`, `:`, and `=` separators
/// of Docker's `--mount` CSV syntax; trailing `/` and `/.` suffixes are
/// stripped before calling `symlink_metadata` so POSIX `lstat(2)` does not
/// dereference a trailing-slash symlink; `symlink_metadata` must report an
/// existing non-symlink directory; the canonicalized path must repeat those
/// character rules and pass [`check_docker_mount_blocklist`]. The canonical
/// path is returned on success so callers mount exactly what was checked.
fn validate_docker_mount_source(path: &Path) -> HermesResult<PathBuf> {
    let Some(raw) = path.to_str() else {
        return Err(HermesError::Validation(
            "docker workspace mount source must be valid UTF-8".to_owned(),
        ));
    };
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "docker workspace mount source must not be empty".to_owned(),
        ));
    }
    if contains_forbidden_mount_char(raw) {
        return Err(HermesError::Security(format!(
            "docker workspace mount source {raw:?} must not contain control characters, quotes, or the ',', ':', '=' mount-spec separators"
        )));
    }
    // Strip trailing `/` and `/.` so POSIX `lstat(2)` inspects the symlink
    // itself rather than dereferencing through the trailing separator.
    let mut trimmed = raw.trim_end_matches('/');
    while let Some(stripped) = trimmed.strip_suffix("/.") {
        trimmed = stripped.trim_end_matches('/');
    }
    let check_path = if trimmed.is_empty() {
        Path::new("/")
    } else {
        Path::new(trimmed)
    };
    let metadata = std::fs::symlink_metadata(check_path).map_err(|error| {
        HermesError::Validation(format!(
            "docker workspace mount source {} is not an accessible directory: {error}",
            path.display()
        ))
    })?;
    if metadata.is_symlink() {
        return Err(HermesError::Security(format!(
            "docker workspace mount source {} must not be a symlink",
            path.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(format!(
            "docker workspace mount source {} must be a directory",
            path.display()
        )));
    }
    let canonical = std::fs::canonicalize(check_path).map_err(|error| {
        HermesError::Validation(format!(
            "docker workspace mount source {} could not be canonicalized: {error}",
            path.display()
        ))
    })?;
    let Some(canonical_raw) = canonical.to_str() else {
        return Err(HermesError::Validation(
            "docker workspace mount source must canonicalize to valid UTF-8".to_owned(),
        ));
    };
    if contains_forbidden_mount_char(canonical_raw) {
        return Err(HermesError::Security(format!(
            "docker workspace mount source {canonical_raw:?} canonicalizes to a path with control characters, quotes, or mount-spec separators"
        )));
    }
    check_docker_mount_blocklist(&canonical)?;
    Ok(canonical)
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
    use hermes_security::boundary::{Knowledge, NetworkPolicy, format_boundary_summary};
    use tempfile::tempdir;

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

    #[test]
    fn docker_workspace_mount_validates_paths_and_emits_mount_flag() {
        assert_eq!(DEFAULT_DOCKER_MOUNT_TARGET, "/workspace");
        assert!(
            DockerTerminal::new("alpine:3.20")
                .workspace_mount()
                .is_none()
        );

        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let canonical = std::fs::canonicalize(&project).unwrap();

        let read_only_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        let (mounted, read_only) = read_only_terminal.workspace_mount().unwrap();
        assert!(read_only);
        assert_eq!(mounted, canonical.as_path());
        read_only_terminal.validate().unwrap();

        let expected_ro = format!(
            "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET},readonly",
            canonical.display()
        );
        let argv = read_only_terminal.build_argv(&request("pwd")).unwrap();
        assert!(argv.contains(&expected_ro));
        assert!(argv.contains(&"--mount".to_owned()));
        assert!(argv.contains(&"-w".to_owned()));
        assert!(argv.contains(&"--read-only".to_owned()));
        let mount_index = argv
            .iter()
            .position(|argument| argument == "--mount")
            .unwrap();
        assert_eq!(argv[mount_index + 1], expected_ro);
        let workdir_index = argv.iter().position(|argument| argument == "-w").unwrap();
        assert_eq!(argv[workdir_index + 1], DEFAULT_DOCKER_MOUNT_TARGET);
        let image_index = argv
            .iter()
            .position(|argument| argument == "alpine:3.20")
            .unwrap();
        assert!(mount_index < image_index);

        let read_write_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, false)
            .unwrap();
        assert!(!read_write_terminal.workspace_mount().unwrap().1);
        let expected_writable = format!(
            "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET}",
            canonical.display()
        );
        let argv = read_write_terminal.build_argv(&request("pwd")).unwrap();
        assert!(argv.contains(&expected_writable));

        for hostile in ["/", "/etc", "/tmp", "/home", "/var/run"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(refused.is_err(), "accepted mount source {hostile:?}");
        }
        for hostile in ["/", "/etc", "/tmp"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "did not security-refuse {hostile:?}"
            );
        }

        let manifest = workspace.path().join("manifest.yaml");
        std::fs::write(&manifest, "kind: workspace").unwrap();
        assert!(
            DockerTerminal::new("alpine:3.20")
                .with_workspace_mount(&manifest, true)
                .is_err()
        );

        for hostile in [
            "/definitely/missing/colon:dir",
            "/definitely/missing/eq=dir",
            "/definitely/missing/nul\0dir",
            "",
        ] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(refused.is_err(), "accepted mount source {hostile:?}");
        }

        let comma_dir = workspace.path().join("comma,dir");
        std::fs::create_dir(&comma_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&comma_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        let ssh_dir = workspace.path().join(".ssh");
        std::fs::create_dir(&ssh_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&ssh_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        let kube_dir = project.join(".kube");
        std::fs::create_dir(&kube_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&kube_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let escape = workspace.path().join("escape");
            std::fs::create_dir(&escape).unwrap();
            let link = workspace.path().join("link");
            symlink(&escape, &link).unwrap();
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&link, true);
            assert!(matches!(refused, Err(HermesError::Security(_))));
        }
    }

    #[cfg(unix)]
    #[test]
    fn docker_workspace_mount_revalidates_toctou_and_canonical_swaps() {
        use std::os::unix::fs::symlink;

        let workspace = tempdir().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let outside = workspace.path().join("outside");
        std::fs::create_dir(&outside).unwrap();

        // A symlink swapped in after construction is caught at argv-build time.
        let terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&sub, false)
            .unwrap();
        let moved = workspace.path().join("moved");
        std::fs::rename(&sub, &moved).unwrap();
        symlink(&outside, &sub).unwrap();
        assert!(terminal.build_argv(&request("ls")).is_err());
        assert!(terminal.validate().is_err());

        // A clean input path reached through an intermediate symlink whose
        // canonical target carries a mount-spec separator is still rejected.
        let hostile_target = workspace.path().join("target,x");
        std::fs::create_dir(&hostile_target).unwrap();
        std::fs::create_dir(hostile_target.join("inside")).unwrap();
        let alias = workspace.path().join("alias");
        symlink(&hostile_target, &alias).unwrap();
        let refused =
            DockerTerminal::new("alpine:3.20").with_workspace_mount(alias.join("inside"), true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        // Swapping an intermediate parent directory to a symlink targeting a
        // different directory causes canonical drift and is rejected.
        let parent = workspace.path().join("parent");
        let nested = parent.join("sub");
        std::fs::create_dir_all(&nested).unwrap();
        let other_parent = workspace.path().join("other_parent");
        std::fs::create_dir_all(other_parent.join("sub")).unwrap();
        let drift_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&nested, true)
            .unwrap();
        std::fs::rename(&parent, workspace.path().join("parent_old")).unwrap();
        symlink(&other_parent, &parent).unwrap();
        assert!(matches!(
            drift_terminal.validate(),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            drift_terminal.build_argv(&request("ls")),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn docker_workspace_mount_blocks_trailing_slash_symlinks_quotes_and_blocklist_variants() {
        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let canonical = std::fs::canonicalize(&project).unwrap();

        // Legitimate directory with trailing slash still canonicalizes cleanly.
        let with_slash = format!("{}/", project.display());
        let accepted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&with_slash, true)
            .unwrap();
        assert_eq!(accepted.workspace_mount().unwrap().0, canonical.as_path());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let target = workspace.path().join("target");
            std::fs::create_dir(&target).unwrap();
            let link = workspace.path().join("link");
            symlink(&target, &link).unwrap();
            for suffix in ["/", "///", "/.", "/.//", "/./."] {
                let candidate = format!("{}{suffix}", link.display());
                let refused =
                    DockerTerminal::new("alpine:3.20").with_workspace_mount(&candidate, true);
                assert!(
                    matches!(refused, Err(HermesError::Security(_))),
                    "accepted trailing-separator symlink {candidate:?}"
                );
            }

            // Quotes in both raw and canonical paths are rejected.
            for quote_name in ["dq\"dir", "sq'dir"] {
                let dir = workspace.path().join(quote_name);
                std::fs::create_dir(&dir).unwrap();
                let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&dir, true);
                assert!(
                    matches!(refused, Err(HermesError::Security(_))),
                    "accepted quoted mount source {dir:?}"
                );
            }
        }

        for hostile in ["/definitely/missing/dq\"dir", "/definitely/missing/sq'dir"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "accepted quoted mount source {hostile:?}"
            );
        }

        // Case-insensitive credential directory names are rejected on disk.
        for cred in [".SSH", ".AWS", ".Kube", ".Docker", ".Gnupg", ".Codex"] {
            let cred_dir = workspace.path().join(cred);
            std::fs::create_dir(&cred_dir).unwrap();
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&cred_dir, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "accepted credential directory {cred_dir:?}"
            );
            let nested = cred_dir.join("sub");
            std::fs::create_dir(&nested).unwrap();
            let refused_nested =
                DockerTerminal::new("alpine:3.20").with_workspace_mount(&nested, true);
            assert!(
                matches!(refused_nested, Err(HermesError::Security(_))),
                "accepted nested credential directory {nested:?}"
            );
        }

        // Pure blocklist helper covers macOS `/private/*` aliases, container
        // runtime paths, and case-insensitive segments while keeping temp dirs.
        for blocked in [
            "/private/etc",
            "/private/etc/ssh",
            "/private/var/run",
            "/private/var/root",
            "/private/var/db",
            "/private/var/lib/docker",
            "/private/var/lib/containerd",
            "/private/tmp",
            "/private/var",
            "/var/lib/kubelet",
            "/var/lib/containers",
            "/var/lib/crio",
            "/tmp/ws/.SSH",
        ] {
            assert!(
                matches!(
                    check_docker_mount_blocklist(Path::new(blocked)),
                    Err(HermesError::Security(_))
                ),
                "blocklist accepted {blocked:?}"
            );
        }
        for allowed in ["/private/var/folders/ab/ws", "/private/tmp/ws", "/tmp/ws"] {
            assert!(
                check_docker_mount_blocklist(Path::new(allowed)).is_ok(),
                "blocklist rejected {allowed:?}"
            );
        }
    }

    #[test]
    fn docker_workspace_mount_refuses_codex_home_auth_and_allows_project_files() {
        let workspace = tempdir().unwrap();
        let home = workspace.path().join("home");
        let codex = home.join(".codex");
        std::fs::create_dir_all(&codex).unwrap();
        std::fs::write(codex.join("auth.json"), b"{}").unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&codex, true);
        assert!(
            matches!(refused, Err(HermesError::Security(_))),
            "accepted .codex credential directory"
        );

        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        std::fs::write(project.join("auth.json"), b"{}").unwrap();
        std::fs::write(project.join("report.json"), b"{}").unwrap();
        let canonical = std::fs::canonicalize(&project).unwrap();
        let accepted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        assert_eq!(accepted.workspace_mount().unwrap().0, canonical.as_path());
    }

    #[test]
    fn docker_resource_limits_validate_bounds_and_emit_flags() {
        assert_eq!(DEFAULT_DOCKER_MEMORY_MB, 512);
        assert_eq!(MIN_DOCKER_MEMORY_MB, 64);
        assert_eq!(MAX_DOCKER_MEMORY_MB, 16_384);
        assert_eq!(DEFAULT_DOCKER_PIDS_LIMIT, 256);
        assert_eq!(MIN_DOCKER_PIDS_LIMIT, 16);
        assert_eq!(MAX_DOCKER_PIDS_LIMIT, 4_096);

        for memory_mb in [
            MIN_DOCKER_MEMORY_MB,
            DEFAULT_DOCKER_MEMORY_MB,
            MAX_DOCKER_MEMORY_MB,
        ] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_memory_mb(memory_mb)
                    .is_ok(),
                "rejected memory {memory_mb}"
            );
        }
        for pids_limit in [
            MIN_DOCKER_PIDS_LIMIT,
            DEFAULT_DOCKER_PIDS_LIMIT,
            MAX_DOCKER_PIDS_LIMIT,
        ] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_pids_limit(pids_limit)
                    .is_ok(),
                "rejected pids limit {pids_limit}"
            );
        }
        for memory_mb in [MIN_DOCKER_MEMORY_MB - 1, MAX_DOCKER_MEMORY_MB + 1] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_memory_mb(memory_mb)
                    .is_err(),
                "accepted memory {memory_mb}"
            );
        }
        for pids_limit in [MIN_DOCKER_PIDS_LIMIT - 1, MAX_DOCKER_PIDS_LIMIT + 1] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_pids_limit(pids_limit)
                    .is_err(),
                "accepted pids limit {pids_limit}"
            );
        }

        let tuned = DockerTerminal::new("alpine:3.20")
            .with_memory_mb(2_048)
            .unwrap()
            .with_pids_limit(512)
            .unwrap();
        let argv = tuned.build_argv(&request("true")).unwrap();
        assert!(argv.contains(&"--memory=2048m".to_owned()));
        assert!(argv.contains(&"--pids-limit=512".to_owned()));

        let defaults = DockerTerminal::new("alpine:3.20")
            .build_argv(&request("true"))
            .unwrap();
        assert!(defaults.contains(&format!("--memory={DEFAULT_DOCKER_MEMORY_MB}m")));
        assert!(defaults.contains(&format!("--pids-limit={DEFAULT_DOCKER_PIDS_LIMIT}")));
    }

    #[test]
    fn docker_boundary_facts_reflect_the_hardened_argv() {
        let terminal = DockerTerminal::new("alpine:3.20");
        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, Vec::<String>::new());
        assert!(!config.docker_network);
        assert!(!config.container_persistent);
        assert!(!config.automatic_mounts);
        assert_eq!(config.cwd, "");

        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "docker");
        assert_eq!(facts.availability, Knowledge::Configured);
        assert_eq!(facts.network, NetworkPolicy::Off);
        assert_eq!(facts.mounts, []);
        assert!(!facts.host_access);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes"))
        );

        let verified = terminal.boundary_facts(Some(true));
        assert_eq!(verified.availability, Knowledge::Verified);
        let unavailable = terminal.boundary_facts(Some(false));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(
            unavailable
                .notes
                .iter()
                .any(|note| note.contains("will not run elsewhere"))
        );
    }

    #[test]
    fn docker_boundary_facts_note_image_declared_volumes() {
        // Any valid image name is accepted without inspecting the image's
        // metadata, so the facts must never imply the container has no mounts
        // beyond the configured workspace bind.
        let terminal = DockerTerminal::new("alpine:3.20");
        let facts = terminal.boundary_facts(None);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes") && note.contains("not inspected"))
        );

        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        let mounted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        let facts = mounted.boundary_facts(None);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes") && note.contains("not inspected"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(summary.contains("Note: The image's declared volumes"));
    }

    #[test]
    fn docker_boundary_facts_fail_closed_when_mount_source_carries_separators() {
        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();

        // Construction validation keeps separators out of every mount source,
        // so reaching this state requires mutating the field directly: a colon
        // in the host path would make a `-v` spec split on the wrong boundary.
        let mut terminal = DockerTerminal::new("alpine:3.20");
        terminal.workspace_mount = Some((PathBuf::from("/host/proj:etc"), false));
        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, vec!["--mount".to_owned()]);

        let facts = terminal.boundary_facts(None);
        assert!(facts.host_access);
        assert_eq!(facts.mounts, []);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("cannot be listed"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(!summary.contains("/host/proj"));
        assert!(!summary.contains(":etc"));

        // A separator-free source still travels as an ordinary volume entry.
        let clean = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, false)
            .unwrap();
        let config = clean.boundary_config();
        assert_eq!(config.docker_extra_args, Vec::<String>::new());
        assert_eq!(config.docker_volumes.len(), 1);
        let facts = clean.boundary_facts(None);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
    }

    #[cfg(unix)]
    #[test]
    fn docker_boundary_facts_fail_closed_when_mount_source_is_not_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let mut terminal = DockerTerminal::new("alpine:3.20");
        terminal.workspace_mount =
            Some((PathBuf::from(OsStr::from_bytes(b"/host/proj/\xff")), false));

        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, vec!["--mount".to_owned()]);

        let facts = terminal.boundary_facts(None);
        assert!(facts.host_access);
        assert_eq!(facts.mounts.len(), 0);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("cannot be listed"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(!summary.contains("/host/proj"));
    }

    #[test]
    fn docker_boundary_facts_report_the_workspace_mount_and_host_access() {
        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();

        for read_only in [true, false] {
            let terminal = DockerTerminal::new("alpine:3.20")
                .with_workspace_mount(&project, read_only)
                .unwrap();
            let config = terminal.boundary_config();
            assert_eq!(config.docker_volumes.len(), 1);
            assert_eq!(
                config.docker_volumes[0],
                format!(
                    "{}:{DEFAULT_DOCKER_MOUNT_TARGET}{}",
                    std::fs::canonicalize(&project).unwrap().display(),
                    if read_only { ":ro" } else { "" }
                )
            );

            let facts = terminal.boundary_facts(None);
            assert_eq!(facts.network, NetworkPolicy::Off);
            assert!(facts.host_access);
            assert_eq!(facts.mounts.len(), 1);
            assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
            assert_eq!(facts.mounts[0].read_only, read_only);
        }
    }

    #[test]
    fn ssh_boundary_facts_report_host_files_and_unknown_network() {
        let terminal = SshTerminal::new("ssh-host");
        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "ssh");
        assert_eq!(facts.availability, Knowledge::Configured);
        assert_eq!(facts.network, NetworkPolicy::Unknown);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, "/");
        assert!(!facts.host_access);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("network policy"))
        );

        let verified = terminal.boundary_facts(Some(true));
        assert_eq!(verified.availability, Knowledge::Verified);
        let unavailable = terminal.boundary_facts(Some(false));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(
            unavailable
                .notes
                .iter()
                .any(|note| note.contains("will not run elsewhere"))
        );
    }

    #[test]
    fn kubernetes_terminal_validates_pod_and_container_and_orders_flags_before_separator() {
        let terminal = KubernetesTerminal::new("sandbox", "staging-pod")
            .with_pod("agent-pod-1")
            .unwrap()
            .with_container("runner")
            .unwrap();
        assert_eq!(terminal.pod(), "agent-pod-1");
        assert_eq!(terminal.container(), Some("runner"));
        terminal.validate().unwrap();

        let argv = terminal.build_argv(&request("echo pod")).unwrap();
        let rendered: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            rendered,
            vec![
                "kubectl",
                "exec",
                "--namespace",
                "sandbox",
                "agent-pod-1",
                "-c",
                "runner",
                "--",
                "sh",
                "-c",
                "echo pod",
            ]
        );
        let container_flag = rendered
            .iter()
            .position(|argument| *argument == "-c")
            .unwrap();
        let separator = rendered
            .iter()
            .position(|argument| *argument == "--")
            .unwrap();
        assert!(container_flag < separator);
        assert_eq!(rendered[container_flag + 1], "runner");
        assert_eq!(rendered[container_flag - 1], "agent-pod-1");

        let oversized = "a".repeat(64);
        for name in [
            "-bad",
            "bad-",
            "UPPER",
            "a/b",
            "a..b",
            "",
            oversized.as_str(),
        ] {
            assert!(
                KubernetesTerminal::new("sandbox", "runner-1")
                    .with_pod(name)
                    .is_err(),
                "accepted pod {name:?}"
            );
            assert!(
                KubernetesTerminal::new("sandbox", "runner-1")
                    .with_container(name)
                    .is_err(),
                "accepted container {name:?}"
            );
        }

        let legacy = KubernetesTerminal::new("sandbox", DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy.pod(), DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy.container(), None);
        let legacy_argv = legacy.build_argv(&request("true")).unwrap();
        assert_eq!(legacy_argv[4], DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy_argv[5], "--");
    }
}
