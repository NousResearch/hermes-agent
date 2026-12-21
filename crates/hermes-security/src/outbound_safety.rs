//! Fail-closed path validation for outbound media replies and uploads.

#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::ErrorKind;
#[cfg(unix)]
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, SecretScope};

use crate::Redactor;
use crate::approval::{
    SENSITIVE_CREDENTIAL_FILES, SENSITIVE_HERMES_HOME_FILES, SENSITIVE_HOME_DIRS,
    SENSITIVE_SHELL_RC_FILES,
};

/// Default maximum number of bytes inspected by an outbound upload scan.
pub const DEFAULT_MAX_UPLOAD_SCAN_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound for a caller-selected outbound upload scan limit.
pub const MAX_UPLOAD_SCAN_CAP_BYTES: usize = 32 * 1024 * 1024;

/// Maximum distance between a `BEGIN` prefix and its closing armor line.
const PEM_PRIVATE_KEY_HEADER_WINDOW: usize = 96;

/// Exact device and process pseudo-files that must never be read or uploaded.
const BLOCKED_DEVICE_PATHS: &[&str] = &[
    "/dev/zero",
    "/dev/random",
    "/dev/urandom",
    "/dev/full",
    "/dev/stdin",
    "/dev/tty",
    "/dev/console",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/fd/0",
    "/dev/fd/1",
    "/dev/fd/2",
];

/// Suffixes of `/proc` process-inspection files that leak process memory or fds.
///
/// Entries are component-relative and must not start with `/`: a leading slash
/// introduces `Component::RootDir`, which can never match a suffix of
/// `/proc/<pid>/...`.
const BLOCKED_PROC_SUFFIXES: &[&str] = &[
    "fd/0",
    "fd/1",
    "fd/2",
    "environ",
    "cmdline",
    "maps",
    "smaps",
    "smaps_rollup",
    "numa_maps",
    "mem",
    "auxv",
    "pagemap",
];

/// Case-insensitive project dotenv basenames whose contents may hold credentials.
const PROJECT_DOTENV_BASENAMES: &[&str] = &[
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.test",
    ".env.staging",
    ".envrc",
];

/// Template basenames that are safe to read and write outside credential roots.
const SAFE_DOTENV_TEMPLATE_BASENAMES: &[&str] = &[".env.example", ".env.sample", ".env.template"];

const CREDENTIAL_NAME_GLOBS: &[&str] = &[
    ".env*",
    ".envrc",
    ".op.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    "*_history",
];

const HERMES_CREDENTIAL_FILES: &[&str] = &[
    "auth.json",
    "auth.lock",
    "credentials",
    ".anthropic_oauth.json",
    "auth/google_oauth.json",
    "webhook_subscriptions.json",
    "proxy_token",
    "bws_cache.json",
    "bws_cache.enc.json",
    "op_cache.json",
    "photon-sidecar.json",
    "google_token.json",
    "google_client_secret.json",
    "google_oauth_pending.json",
];

const HERMES_CREDENTIAL_FILE_GLOBS: &[&str] = &[
    "auth.json.*",
    ".proxy_token.*.tmp",
    "state.db*",
    "kanban.db*",
];

const HERMES_CREDENTIAL_DIRS: &[&str] = &[
    "mcp-tokens",
    "vault",
    "webapp",
    "sessions",
    "browser-profile",
    "browser-profiles",
    "pairing",
    "platforms/pairing",
    "whatsapp/session",
    "platforms/whatsapp/session",
    "matrix/store",
    "platforms/matrix/store",
    "backend_migration",
    "skills/.hub",
];

const HERMES_CACHE_FILES: &[&str] = &["bws_cache.json", "bws_cache.enc.json", "op_cache.json"];

/// Filesystem roots against which outbound paths are checked.
///
/// The policy never discovers roots from process environment variables. Callers
/// provide every home and every active, root, or sibling-profile Hermes home so
/// validation is deterministic and cannot silently omit another profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutboundSafetyPolicy {
    homes: Vec<PathBuf>,
    hermes_roots: Vec<PathBuf>,
}

impl OutboundSafetyPolicy {
    /// Build a policy from explicit operator homes and Hermes profile homes.
    pub fn new<H, R>(homes: H, hermes_roots: R) -> Self
    where
        H: IntoIterator,
        H::Item: Into<PathBuf>,
        R: IntoIterator,
        R::Item: Into<PathBuf>,
    {
        Self {
            homes: homes
                .into_iter()
                .map(Into::into)
                .map(|path| lexical_normalize(&path))
                .collect(),
            hermes_roots: hermes_roots
                .into_iter()
                .map(Into::into)
                .map(|path| lexical_normalize(&path))
                .collect(),
        }
    }

    /// Build a policy from operator homes and explicit active, root, and sibling profiles.
    pub fn from_profile_homes<H, S>(
        homes: H,
        active_profile_home: impl Into<PathBuf>,
        root_profile_home: impl Into<PathBuf>,
        sibling_profile_homes: S,
    ) -> Self
    where
        H: IntoIterator,
        H::Item: Into<PathBuf>,
        S: IntoIterator,
        S::Item: Into<PathBuf>,
    {
        let mut hermes_roots = vec![active_profile_home.into(), root_profile_home.into()];
        hermes_roots.extend(sibling_profile_homes.into_iter().map(Into::into));
        Self::new(homes, hermes_roots)
    }

    /// Validate a path used by an outbound media reply.
    ///
    /// Both the supplied lexical path and its resolved form are checked. When
    /// the leaf does not exist yet, the deepest existing ancestor is
    /// canonicalized and the missing components are appended. Dangling links
    /// and filesystem failures are refused rather than treated as new paths.
    pub fn check_outbound_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        Self::check_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        Self::check_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        let resolved = resolve_through_existing_ancestor(&normalized)?;
        Self::check_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        Self::check_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    /// Validate an outbound upload and require an existing regular file.
    ///
    /// Safe links to regular files are resolved, but directories, FIFOs,
    /// sockets, missing paths, dangling links, and other non-regular targets
    /// are rejected. A resolved link cannot bypass any lexical or root check.
    pub fn check_outbound_upload(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        Self::check_candidate(raw_path, &self.homes, &self.hermes_roots)?;

        let normalized = absolute_normalized(raw_path)?;
        Self::check_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        let raw_metadata =
            std::fs::symlink_metadata(raw_path).map_err(|error| upload_metadata_error(&error))?;
        if !raw_metadata.file_type().is_symlink() && !raw_metadata.is_file() {
            return Err(OutboundPathDenial::NotRegularFile);
        }

        let resolved =
            std::fs::canonicalize(&normalized).map_err(|error| upload_metadata_error(&error))?;
        Self::check_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        Self::check_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;

        let resolved_metadata =
            std::fs::symlink_metadata(&resolved).map_err(|error| upload_metadata_error(&error))?;
        if !resolved_metadata.is_file() {
            return Err(OutboundPathDenial::NotRegularFile);
        }
        Ok(resolved)
    }

    /// Validate a path before it is read by a workspace tool.
    ///
    /// Device and process pseudo-files, protected home credential directories,
    /// profile credential stores, and project dotenv basenames are refused. The
    /// raw path is checked before resolution so a device or process file is
    /// never opened merely to classify it, then the resolved path is checked
    /// against both the supplied and the canonicalized roots.
    pub fn check_read_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        if is_blocked_device_path(raw_path) {
            return Err(OutboundPathDenial::BlockedDevicePath);
        }

        let normalized = absolute_normalized(raw_path)?;
        check_read_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        let resolved = resolve_through_existing_ancestor(&normalized)?;
        check_read_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        check_read_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    /// Validate a path before a workspace tool writes to it.
    ///
    /// Device, process, and sysfs pseudo-filesystems are refused, as are broad
    /// roots, protected home credential directories, profile credential stores,
    /// project dotenv basenames, credential-like filenames, and shell startup
    /// files. The three safe template basenames remain writable outside a
    /// credential directory or store. Both the supplied and the canonicalized
    /// roots are checked after resolution.
    pub fn check_write_path(&self, raw_path: &Path) -> Result<PathBuf, OutboundPathDenial> {
        validate_raw_path(raw_path)?;
        if is_pseudo_filesystem_write_path(raw_path) {
            return Err(OutboundPathDenial::PseudoFilesystemWrite);
        }

        let normalized = absolute_normalized(raw_path)?;
        check_write_candidate(&normalized, &self.homes, &self.hermes_roots)?;

        let resolved = resolve_through_existing_ancestor(&normalized)?;
        check_write_candidate(&resolved, &self.homes, &self.hermes_roots)?;
        let canonical_homes = canonical_roots(&self.homes)?;
        let canonical_hermes_roots = canonical_roots(&self.hermes_roots)?;
        check_write_candidate(&resolved, &canonical_homes, &canonical_hermes_roots)?;
        Ok(resolved)
    }

    fn check_candidate(
        candidate: &Path,
        homes: &[PathBuf],
        hermes_roots: &[PathBuf],
    ) -> Result<(), OutboundPathDenial> {
        let normalized = lexical_normalize(candidate);
        if is_broad_root(&normalized, homes, hermes_roots) {
            return Err(OutboundPathDenial::BroadRoot);
        }
        if is_under_sensitive_home_dir(&normalized, homes) {
            return Err(OutboundPathDenial::HomeCredentialDir);
        }
        if is_hermes_credential_store(&normalized, hermes_roots) {
            return Err(OutboundPathDenial::HermesCredentialStore);
        }
        let Some(name) = normalized.file_name().and_then(OsStr::to_str) else {
            return Ok(());
        };
        let folded_name = fold_for_match(name);
        if CREDENTIAL_NAME_GLOBS
            .iter()
            .any(|pattern| simple_glob_matches(&folded_name, pattern))
            || SENSITIVE_CREDENTIAL_FILES
                .iter()
                .chain(SENSITIVE_SHELL_RC_FILES)
                .any(|sensitive| folded_name == fold_for_match(sensitive))
        {
            return Err(OutboundPathDenial::CredentialFileName);
        }
        Ok(())
    }
}

/// Neutral, path-redacted reasons for refusing an outbound path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutboundPathDenial {
    /// The supplied path contains an invalid or platform-ambiguous form.
    InvalidPath,
    /// The path is a filesystem, drive, home, or Hermes root.
    BroadRoot,
    /// The path is inside a protected home credential directory.
    HomeCredentialDir,
    /// The path has a credential-like filename.
    CredentialFileName,
    /// The path belongs to a protected Hermes credential store.
    HermesCredentialStore,
    /// The path targets a blocked device or process pseudo-file.
    BlockedDevicePath,
    /// A write targets a blocked pseudo-filesystem root.
    PseudoFilesystemWrite,
    /// An upload target is missing or is not a regular file.
    NotRegularFile,
    /// Filesystem inspection failed and the path could not be proven safe.
    IoError,
}

impl fmt::Display for OutboundPathDenial {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::InvalidPath => "outbound path has an invalid form",
            Self::BroadRoot => "outbound path targets a broad filesystem root",
            Self::HomeCredentialDir => "outbound path is in a protected home credential directory",
            Self::CredentialFileName => "outbound path has a protected credential filename",
            Self::HermesCredentialStore => {
                "outbound path targets a protected Hermes credential store"
            }
            Self::BlockedDevicePath => "path targets a blocked device or process pseudo-file",
            Self::PseudoFilesystemWrite => "write targets a blocked pseudo-filesystem root",
            Self::NotRegularFile => "outbound upload is not an existing regular file",
            Self::IoError => "outbound path could not be safely resolved",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for OutboundPathDenial {}

/// Validate only the raw lexical form of a path without touching the filesystem.
///
/// Callers use this before anchoring a relative workspace path so invalid,
/// control-character, Windows-device, and NT-namespace spellings cannot be
/// joined to a trusted root and reinterpreted later.
pub fn check_raw_path(path: &Path) -> Result<(), OutboundPathDenial> {
    validate_raw_path(path)
}

fn validate_raw_path(path: &Path) -> Result<(), OutboundPathDenial> {
    let mut normalized = path.as_os_str().as_encoded_bytes().to_vec();
    if normalized.is_empty() {
        return Err(OutboundPathDenial::InvalidPath);
    }
    for byte in &mut normalized {
        if *byte == b'/' {
            *byte = b'\\';
        }
    }
    let forbidden_prefixes: [&[u8]; 4] = [
        b"\\??\\",
        b"\\\\.\\",
        b"\\\\?\\UNC\\",
        b"\\\\?\\GLOBALROOT\\",
    ];
    let forbidden_namespace = normalized.starts_with(b"\\\\")
        || forbidden_prefixes.iter().any(|prefix| {
            normalized
                .get(..prefix.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(prefix))
        });
    if forbidden_namespace || normalized.iter().any(u8::is_ascii_control) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    let raw = path.as_os_str().to_string_lossy();
    if raw.split(['/', '\\']).any(is_windows_device_name) {
        return Err(OutboundPathDenial::InvalidPath);
    }
    Ok(())
}

fn is_windows_device_name(component: &str) -> bool {
    let bytes = component.as_bytes();
    let component = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        component.get(2..).map_or("", |stripped| stripped)
    } else {
        component
    };
    let trimmed = component.trim_end_matches([' ', '.']);
    let base = trimmed
        .split(['.', ':'])
        .next()
        .map_or("", |base| base)
        .to_uppercase();
    if matches!(
        base.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    for prefix in ["COM", "LPT"] {
        if let Some(number) = base.strip_prefix(prefix) {
            return matches!(
                number,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            );
        }
    }
    false
}

fn absolute_normalized(path: &Path) -> Result<PathBuf, OutboundPathDenial> {
    if path.is_absolute() {
        return Ok(lexical_normalize(path));
    }
    let current_directory = std::env::current_dir().map_err(|_| OutboundPathDenial::IoError)?;
    Ok(lexical_normalize(&current_directory.join(path)))
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized
                    .file_name()
                    .is_some_and(|name| name != OsStr::new(".."))
                {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

fn resolve_through_existing_ancestor(normalized: &Path) -> Result<PathBuf, OutboundPathDenial> {
    let mut ancestor = normalized.to_path_buf();
    let mut missing: Vec<OsString> = Vec::new();
    loop {
        match std::fs::canonicalize(&ancestor) {
            Ok(mut resolved) => {
                for component in missing.iter().rev() {
                    resolved.push(component);
                }
                return Ok(lexical_normalize(&resolved));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                match std::fs::symlink_metadata(&ancestor) {
                    Err(metadata_error) if metadata_error.kind() == ErrorKind::NotFound => {}
                    Ok(_) | Err(_) => return Err(OutboundPathDenial::IoError),
                }
                let Some(name) = ancestor.file_name() else {
                    return Err(OutboundPathDenial::IoError);
                };
                missing.push(name.to_os_string());
                if !ancestor.pop() {
                    return Err(OutboundPathDenial::IoError);
                }
            }
            Err(_) => return Err(OutboundPathDenial::IoError),
        }
    }
}

fn canonical_roots(roots: &[PathBuf]) -> Result<Vec<PathBuf>, OutboundPathDenial> {
    let mut canonical = Vec::with_capacity(roots.len());
    for root in roots {
        match std::fs::canonicalize(root) {
            Ok(path) => canonical.push(path),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                canonical.push(resolve_through_existing_ancestor(root)?);
            }
            Err(_) => return Err(OutboundPathDenial::IoError),
        }
    }
    Ok(canonical)
}

fn upload_metadata_error(error: &std::io::Error) -> OutboundPathDenial {
    if error.kind() == ErrorKind::NotFound {
        OutboundPathDenial::NotRegularFile
    } else {
        OutboundPathDenial::IoError
    }
}

/// Whether `path` names a blocked device or process pseudo-file.
///
/// The path is reduced to a collapsed POSIX absolute form first. `/proc` prefix
/// and suffix components are matched after Unicode case folding, so a
/// differently-cased spelling cannot evade the process-file guard. `/dev/null`
/// is deliberately allowed because it is a benign discard sink rather than an
/// infinite or process-state source.
#[must_use]
pub fn is_blocked_device_path(path: &Path) -> bool {
    let Some(normalized) = normalize_posix_absolute(path) else {
        return false;
    };
    if BLOCKED_DEVICE_PATHS
        .iter()
        .any(|blocked| normalized == Path::new(blocked))
    {
        return true;
    }
    let under_proc = normalized.starts_with(Path::new("/proc"))
        || path_equals_or_is_under_folded(&normalized, "/proc");
    if !under_proc || normalized == Path::new("/proc") {
        return false;
    }
    BLOCKED_PROC_SUFFIXES
        .iter()
        .any(|suffix| path_ends_with_folded(&normalized, suffix))
}

/// Whether `path` is an absolute POSIX pseudo-filesystem write target.
///
/// `/dev/shm` and paths strictly beneath it are exempt with exact,
/// case-sensitive matching. `/dev`, `/proc`, and `/sys` are matched after
/// Unicode case folding, so a differently-cased spelling cannot widen the
/// exemption or bypass the block.
#[must_use]
pub fn is_pseudo_filesystem_write_path(path: &Path) -> bool {
    let Some(normalized) = normalize_posix_absolute(path) else {
        return false;
    };
    if normalized == Path::new("/dev/shm") || normalized.starts_with(Path::new("/dev/shm")) {
        return false;
    }
    ["/dev", "/proc", "/sys"]
        .iter()
        .any(|prefix| path_equals_or_is_under_folded(&normalized, prefix))
}

/// Whether `name` is a project dotenv basename that may hold scoped credentials.
///
/// Matching folds Unicode case, including the long-s character, so alternate
/// spellings cannot evade the guard. The three explicit template basenames are
/// not matched by this helper.
#[must_use]
pub fn is_project_env_basename(name: &str) -> bool {
    let folded = fold_for_match(name);
    PROJECT_DOTENV_BASENAMES
        .iter()
        .any(|candidate| folded == *candidate)
}

fn normalize_posix_absolute(path: &Path) -> Option<PathBuf> {
    if !path.as_os_str().as_encoded_bytes().starts_with(b"/") {
        return None;
    }
    let normalized = lexical_normalize(path);
    let mut collapsed = PathBuf::from("/");
    for component in normalized.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if !collapsed.pop() {
                    return Some(PathBuf::from("/"));
                }
            }
            Component::Normal(part) => collapsed.push(part),
        }
    }
    Some(collapsed)
}

fn path_equals_or_is_under_folded(path: &Path, prefix: &str) -> bool {
    let mut components = path.components().filter_map(|component| match component {
        Component::Normal(part) => Some(part),
        _ => None,
    });
    for expected in prefix.split('/').filter(|part| !part.is_empty()) {
        let Some(component) = components.next() else {
            return false;
        };
        if fold_component(component) != fold_for_match(expected) {
            return false;
        }
    }
    true
}

/// Whether the trailing components of `path` equal `suffix` after case folding.
fn path_ends_with_folded(path: &Path, suffix: &str) -> bool {
    let components = normal_components(path);
    let suffix_components = suffix.split('/').count();
    components
        .len()
        .checked_sub(suffix_components)
        .is_some_and(|start| sensitive_path_starts_at(&components, start, suffix))
}

fn check_read_candidate(
    candidate: &Path,
    homes: &[PathBuf],
    hermes_roots: &[PathBuf],
) -> Result<(), OutboundPathDenial> {
    let normalized = lexical_normalize(candidate);
    if is_blocked_device_path(&normalized) {
        return Err(OutboundPathDenial::BlockedDevicePath);
    }
    if is_under_sensitive_home_dir(&normalized, homes) {
        return Err(OutboundPathDenial::HomeCredentialDir);
    }
    if is_hermes_credential_store(&normalized, hermes_roots) {
        return Err(OutboundPathDenial::HermesCredentialStore);
    }
    if normalized
        .file_name()
        .and_then(OsStr::to_str)
        .is_some_and(is_project_env_basename)
    {
        return Err(OutboundPathDenial::CredentialFileName);
    }
    Ok(())
}

fn check_write_candidate(
    candidate: &Path,
    homes: &[PathBuf],
    hermes_roots: &[PathBuf],
) -> Result<(), OutboundPathDenial> {
    let normalized = lexical_normalize(candidate);
    if is_pseudo_filesystem_write_path(&normalized) {
        return Err(OutboundPathDenial::PseudoFilesystemWrite);
    }
    if is_broad_root(&normalized, homes, hermes_roots) {
        return Err(OutboundPathDenial::BroadRoot);
    }
    if is_under_sensitive_home_dir(&normalized, homes) {
        return Err(OutboundPathDenial::HomeCredentialDir);
    }
    if is_hermes_credential_store(&normalized, hermes_roots) {
        return Err(OutboundPathDenial::HermesCredentialStore);
    }
    if is_blocked_write_filename(&normalized) {
        return Err(OutboundPathDenial::CredentialFileName);
    }
    Ok(())
}

fn is_blocked_write_filename(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return false;
    };
    let folded = fold_for_match(name);
    if SAFE_DOTENV_TEMPLATE_BASENAMES
        .iter()
        .any(|template| folded == *template)
    {
        return false;
    }
    if is_project_env_basename(name) {
        return true;
    }
    if CREDENTIAL_NAME_GLOBS
        .iter()
        .any(|pattern| simple_glob_matches(&folded, pattern))
    {
        return true;
    }
    SENSITIVE_CREDENTIAL_FILES
        .iter()
        .chain(SENSITIVE_SHELL_RC_FILES)
        .any(|sensitive| folded == fold_for_match(sensitive))
}

fn is_broad_root(path: &Path, homes: &[PathBuf], hermes_roots: &[PathBuf]) -> bool {
    let has_normal_component = path
        .components()
        .any(|component| matches!(component, Component::Normal(_)));
    if path.has_root() && !has_normal_component {
        return true;
    }
    if is_windows_drive_root(path) {
        return true;
    }
    homes
        .iter()
        .chain(hermes_roots)
        .any(|root| path == lexical_normalize(root))
}

fn is_windows_drive_root(path: &Path) -> bool {
    let raw = path.as_os_str().to_string_lossy().replace('\\', "/");
    let mut components = raw.split('/');
    let Some(prefix) = components.next() else {
        return false;
    };
    let bytes = prefix.as_bytes();
    bytes.len() == 2
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && components.all(|component| component.is_empty() || component == ".")
}

fn is_under_sensitive_home_dir(path: &Path, homes: &[PathBuf]) -> bool {
    homes.iter().any(|home| {
        let Ok(relative) = path.strip_prefix(home) else {
            return false;
        };
        let components = normal_components(relative);
        (0..components.len()).any(|start| {
            SENSITIVE_HOME_DIRS
                .iter()
                .any(|sensitive| sensitive_path_starts_at(&components, start, sensitive))
        })
    })
}

fn normal_components(path: &Path) -> Vec<&OsStr> {
    path.components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .collect()
}

fn fold_component(component: &OsStr) -> String {
    component.to_str().map_or_else(String::new, fold_for_match)
}

fn sensitive_path_starts_at(components: &[&OsStr], start: usize, sensitive: &str) -> bool {
    sensitive.split('/').enumerate().all(|(offset, part)| {
        components
            .get(start + offset)
            .is_some_and(|component| fold_component(component) == fold_for_match(part))
    })
}

fn components_equal_sensitive_path(components: &[&OsStr], sensitive: &str) -> bool {
    components.len() == sensitive.split('/').count()
        && sensitive_path_starts_at(components, 0, sensitive)
}

fn is_hermes_credential_store(path: &Path, hermes_roots: &[PathBuf]) -> bool {
    hermes_roots.iter().any(|root| {
        let Ok(relative) = path.strip_prefix(root) else {
            return false;
        };
        let components = normal_components(relative);
        let Some((first, rest)) = components.split_first() else {
            return true;
        };
        if HERMES_CREDENTIAL_DIRS
            .iter()
            .any(|sensitive| sensitive_path_starts_at(&components, 0, sensitive))
        {
            return true;
        }
        if HERMES_CREDENTIAL_FILES
            .iter()
            .chain(SENSITIVE_HERMES_HOME_FILES)
            .any(|sensitive| components_equal_sensitive_path(&components, sensitive))
        {
            return true;
        }
        let first_name = fold_component(first);
        if rest.is_empty()
            && HERMES_CREDENTIAL_FILE_GLOBS
                .iter()
                .any(|pattern| simple_glob_matches(&first_name, pattern))
        {
            return true;
        }
        if rest.len() == 1 && first_name == "cache" {
            let name = fold_component(rest[0]);
            return HERMES_CACHE_FILES
                .iter()
                .any(|sensitive| name == fold_for_match(sensitive));
        }
        if rest.len() == 1 && first_name == "runtime" {
            return fold_component(rest[0]) == "photon-sidecar.json";
        }
        false
    })
}

fn simple_glob_matches(name: &str, pattern: &str) -> bool {
    let Some((prefix, suffix)) = pattern.split_once('*') else {
        return name == pattern;
    };
    name.len() >= prefix.len() + suffix.len() && name.starts_with(prefix) && name.ends_with(suffix)
}

fn fold_for_match(value: &str) -> String {
    let mut folded = String::new();
    for character in value.chars().flat_map(char::to_lowercase) {
        match character {
            '\u{00df}' => folded.push_str("ss"),
            '\u{017f}' => folded.push('s'),
            '\u{fb00}' => folded.push_str("ff"),
            '\u{fb01}' => folded.push_str("fi"),
            '\u{fb02}' => folded.push_str("fl"),
            '\u{fb03}' => folded.push_str("ffi"),
            '\u{fb04}' => folded.push_str("ffl"),
            '\u{fb05}' | '\u{fb06}' => folded.push_str("st"),
            other => folded.push(other),
        }
    }
    folded
}

/// Pinned identity of the exact file version that was scanned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedFileIdentity {
    /// Device identifier.
    pub dev: u64,
    /// Inode number.
    pub ino: u64,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Modification time seconds component.
    pub mtime_secs: i64,
    /// Modification time nanoseconds component.
    pub mtime_nanos: i64,
    /// Status-change time seconds component.
    pub ctime_secs: i64,
    /// Status-change time nanoseconds component.
    pub ctime_nanos: i64,
}

/// Content and identity proven by [`OutboundUploadScanner::scan_and_read_file`].
#[derive(Clone, PartialEq, Eq)]
pub struct VerifiedUploadPayload {
    /// Canonical path whose identity and content were verified.
    pub canonical_path: PathBuf,
    /// Number of bytes in `bytes`.
    pub size_bytes: u64,
    /// Lowercase hexadecimal SHA-256 digest of `bytes`.
    pub sha256: String,
    /// Pinned identity observed after the bounded read completed.
    pub identity: ScannedFileIdentity,
    /// Exact bytes that passed content scanning.
    pub bytes: Vec<u8>,
}

impl fmt::Debug for VerifiedUploadPayload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifiedUploadPayload")
            .field("canonical_path", &self.canonical_path)
            .field("size_bytes", &self.size_bytes)
            .field("sha256", &self.sha256)
            .field("identity", &self.identity)
            .field("bytes_len", &self.bytes.len())
            .finish()
    }
}

/// Result of scanning one outbound upload or export candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UploadScanOutcome {
    /// The file passed path validation and content scanning.
    Clean {
        /// Canonical path that was scanned.
        canonical_path: PathBuf,
        /// Number of bytes inspected.
        size_bytes: u64,
        /// Lowercase hexadecimal SHA-256 digest of the scanned bytes.
        sha256: String,
        /// Pinned identity observed after the bounded read completed.
        identity: ScannedFileIdentity,
    },
    /// Path validation refused the candidate before any content was read.
    BlockedPath(OutboundPathDenial),
    /// Content scanning found credential-shaped material.
    BlockedSecretContent {
        /// Stable rule identifier for the match.
        rule: &'static str,
    },
    /// The candidate exceeds the configured scan size limit.
    FileTooLarge {
        /// Active scan limit in bytes.
        max_bytes: usize,
    },
}

/// Fail-closed outbound upload and export content scanner.
///
/// The scanner validates the path through [`OutboundSafetyPolicy`], pins and
/// inspects a regular file without following links, and rejects private-key
/// headers, scoped secret values (including inside binary payloads), and text
/// that the redactor would change.
pub struct OutboundUploadScanner<'a> {
    policy: &'a OutboundSafetyPolicy,
    secrets: Option<&'a SecretScope>,
    max_bytes: usize,
}

impl fmt::Debug for OutboundUploadScanner<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OutboundUploadScanner")
            .field("max_bytes", &self.max_bytes)
            .field("has_secrets", &self.secrets.is_some())
            .finish()
    }
}

impl<'a> OutboundUploadScanner<'a> {
    /// Build a scanner with the default 4 MiB limit.
    #[must_use]
    pub fn new(policy: &'a OutboundSafetyPolicy, secrets: Option<&'a SecretScope>) -> Self {
        Self {
            policy,
            secrets,
            max_bytes: DEFAULT_MAX_UPLOAD_SCAN_BYTES,
        }
    }

    /// Build a scanner with an explicit byte limit.
    ///
    /// A zero limit and limits above [`MAX_UPLOAD_SCAN_CAP_BYTES`] are rejected
    /// rather than clamped silently.
    pub fn with_max_bytes(
        policy: &'a OutboundSafetyPolicy,
        secrets: Option<&'a SecretScope>,
        max_bytes: usize,
    ) -> Result<Self, HermesError> {
        if max_bytes == 0 {
            return Err(HermesError::Validation(
                "outbound upload scan limit must be greater than zero".to_owned(),
            ));
        }
        if max_bytes > MAX_UPLOAD_SCAN_CAP_BYTES {
            return Err(HermesError::Validation(format!(
                "outbound upload scan limit exceeds the {MAX_UPLOAD_SCAN_CAP_BYTES}-byte cap"
            )));
        }
        Ok(Self {
            policy,
            secrets,
            max_bytes,
        })
    }

    /// Scan an in-memory payload.
    ///
    /// The size check runs first, followed by raw-byte private-key header
    /// detection, contiguous scoped-secret matching (valid for binary input),
    /// and finally a text redaction pass.
    pub fn scan_bytes(&self, bytes: &[u8]) -> Result<(), &'static str> {
        self.scan_bytes_with_scope(bytes, self.secrets)
    }

    /// Scan an in-memory payload against an explicit secret scope.
    ///
    /// Callers that must enforce more than one independent [`SecretScope`] (for
    /// example a profile store plus gateway credentials) run this once per
    /// scope over the exact same bytes. The size, private-key-header, and
    /// redactor checks are identical to [`Self::scan_bytes`]; only the scoped
    /// secret store changes.
    pub fn scan_bytes_with_scope(
        &self,
        bytes: &[u8],
        scope: Option<&SecretScope>,
    ) -> Result<(), &'static str> {
        if bytes.len() > self.max_bytes {
            return Err("payload_too_large");
        }
        if contains_private_key_header(bytes) {
            return Err("private_key_material");
        }
        if let Some(scope) = scope
            && scope.contains_secret_bytes(bytes)
        {
            return Err("scoped_secret_match");
        }
        let text = String::from_utf8_lossy(bytes);
        if Redactor::redact_text(&text, scope) != text.as_ref() {
            return Err("redactor_secret_match");
        }
        Ok(())
    }

    /// Validate, open without following links, verify identity, and return the
    /// exact bytes that passed content scanning.
    ///
    /// Device and process pseudo-files are rejected by the raw read guard before
    /// the upload check or any open. On Unix the opened descriptor and the path
    /// are identity-pinned before and after the bounded read, and all read,
    /// upload, and content guards run again before the payload is returned.
    pub fn scan_and_read_file(
        &self,
        raw_path: &Path,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        if let Err(denial) = self.policy.check_read_path(raw_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        let canonical_path = match self.policy.check_outbound_upload(raw_path) {
            Ok(path) => path,
            Err(denial) => return Err(UploadScanOutcome::BlockedPath(denial)),
        };

        #[cfg(unix)]
        {
            self.scan_and_read_file_unix(&canonical_path)
        }
        #[cfg(not(unix))]
        {
            let _ = canonical_path;
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        }
    }

    /// Validate and scan an already-opened descriptor without resolving a pathname.
    ///
    /// `display_path` is the caller-visible path that must satisfy the outbound
    /// read and upload policies; `canonical_path` is the pre-resolved path under
    /// the caller's confinement root; `file` is the exact descriptor the caller
    /// opened for that path. On Unix the descriptor's `fstat` device and inode
    /// must be a regular file matching the no-follow metadata of `canonical_path`,
    /// and its identity is inspected before and after the bounded read. The
    /// returned bytes are the bytes that were scanned, so a concurrent rename or
    /// symlink swap cannot substitute a different file between validation and use.
    pub fn scan_and_read_pinned_file(
        &self,
        display_path: &Path,
        canonical_path: &Path,
        file: &std::fs::File,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        if let Err(denial) = self.policy.check_read_path(display_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(display_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        #[cfg(unix)]
        {
            let Ok(path_metadata) = std::fs::symlink_metadata(canonical_path) else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            let Ok(descriptor_metadata) = file.metadata() else {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            };
            if !descriptor_metadata.file_type().is_file() {
                return Err(UploadScanOutcome::BlockedPath(
                    OutboundPathDenial::NotRegularFile,
                ));
            }
            if !path_metadata.file_type().is_file()
                || (descriptor_metadata.dev(), descriptor_metadata.ino())
                    != (path_metadata.dev(), path_metadata.ino())
            {
                return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
            }
            self.read_pinned_file(canonical_path, file)
        }
        #[cfg(not(unix))]
        {
            let _ = (canonical_path, file);
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        }
    }

    /// Validate, open without following links, and scan one outbound upload.
    #[must_use]
    pub fn scan_file(&self, raw_path: &Path) -> UploadScanOutcome {
        match self.scan_and_read_file(raw_path) {
            Ok(payload) => UploadScanOutcome::Clean {
                canonical_path: payload.canonical_path,
                size_bytes: payload.size_bytes,
                sha256: payload.sha256,
                identity: payload.identity,
            },
            Err(outcome) => outcome,
        }
    }

    #[cfg(unix)]
    fn scan_and_read_file_unix(
        &self,
        canonical_path: &Path,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        use std::os::unix::fs::MetadataExt;

        use rustix::fs::{CWD, Mode, OFlags, openat};

        let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
        let Ok(descriptor) = openat(CWD, canonical_path, flags, Mode::empty()) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let file = std::fs::File::from(descriptor);

        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        let Ok(path_before) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let Ok(before) = file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if !before.is_file() {
            return Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile,
            ));
        }
        if (before.dev(), before.ino()) != (path_before.dev(), path_before.ino()) {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        let payload = self.read_pinned_file(canonical_path, &file)?;

        let Ok(path_after) = std::fs::symlink_metadata(canonical_path) else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if (path_after.dev(), path_after.ino()) != (payload.identity.dev, payload.identity.ino) {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        if let Err(denial) = self.policy.check_read_path(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }
        if let Err(denial) = self.policy.check_outbound_upload(canonical_path) {
            return Err(UploadScanOutcome::BlockedPath(denial));
        }

        Ok(payload)
    }

    /// Read one already-opened descriptor under the scan limits and verify that
    /// its identity did not change across the read.
    #[cfg(unix)]
    fn read_pinned_file(
        &self,
        canonical_path: &Path,
        file: &std::fs::File,
    ) -> Result<VerifiedUploadPayload, UploadScanOutcome> {
        let Ok(before) = file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        if !before.is_file() {
            return Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile,
            ));
        }
        let before_identity = scanned_file_identity(&before);
        if before.len() > self.max_bytes as u64 {
            return Err(UploadScanOutcome::FileTooLarge {
                max_bytes: self.max_bytes,
            });
        }

        let mut bytes = Vec::new();
        let read_limit = self.max_bytes.saturating_add(1) as u64;
        if file.take(read_limit).read_to_end(&mut bytes).is_err() {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }
        if bytes.len() > self.max_bytes {
            return Err(UploadScanOutcome::FileTooLarge {
                max_bytes: self.max_bytes,
            });
        }

        let Ok(after) = file.metadata() else {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        };
        let after_identity = scanned_file_identity(&after);
        if !after.is_file()
            || after_identity != before_identity
            || after.len() != bytes.len() as u64
        {
            return Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError));
        }

        let sha256 = Redactor::sha256_hex(&bytes);
        match self.scan_bytes(&bytes) {
            Ok(()) => Ok(VerifiedUploadPayload {
                canonical_path: canonical_path.to_path_buf(),
                size_bytes: bytes.len() as u64,
                sha256,
                identity: after_identity,
                bytes,
            }),
            Err("payload_too_large") => Err(UploadScanOutcome::FileTooLarge {
                max_bytes: self.max_bytes,
            }),
            Err(rule) => Err(UploadScanOutcome::BlockedSecretContent { rule }),
        }
    }
}

#[cfg(unix)]
fn scanned_file_identity(metadata: &std::fs::Metadata) -> ScannedFileIdentity {
    use std::os::unix::fs::MetadataExt;

    ScannedFileIdentity {
        dev: metadata.dev(),
        ino: metadata.ino(),
        size_bytes: metadata.len(),
        mtime_secs: metadata.mtime(),
        mtime_nanos: metadata.mtime_nsec(),
        ctime_secs: metadata.ctime(),
        ctime_nanos: metadata.ctime_nsec(),
    }
}

fn contains_private_key_header(bytes: &[u8]) -> bool {
    const BEGIN: &[u8] = b"-----BEGIN";
    const CLOSE: &[u8] = b"-----";
    if bytes.len() < BEGIN.len().saturating_add(CLOSE.len()) {
        return false;
    }
    for start in 0..=bytes.len().saturating_sub(BEGIN.len()) {
        let Some(candidate) = bytes.get(start..start.saturating_add(BEGIN.len())) else {
            continue;
        };
        if !candidate.eq_ignore_ascii_case(BEGIN) {
            continue;
        }
        let header_start = start.saturating_add(BEGIN.len());
        let header_end = header_start
            .saturating_add(PEM_PRIVATE_KEY_HEADER_WINDOW)
            .min(bytes.len());
        let Some(window) = bytes.get(header_start..header_end) else {
            continue;
        };
        let Some(close_offset) = window
            .windows(CLOSE.len())
            .position(|candidate| candidate == CLOSE)
        else {
            continue;
        };
        let Some(header) = window.get(..close_offset) else {
            continue;
        };
        if header.iter().any(|byte| matches!(*byte, b'\r' | b'\n')) {
            continue;
        }
        if header_has_private_key_tokens(header) {
            return true;
        }
    }
    false
}

fn header_has_private_key_tokens(header: &[u8]) -> bool {
    let mut saw_private = false;
    for token in header
        .split(u8::is_ascii_whitespace)
        .filter(|token| !token.is_empty())
    {
        if token.eq_ignore_ascii_case(b"PRIVATE") {
            saw_private = true;
        } else if saw_private && token.eq_ignore_ascii_case(b"KEY") {
            return true;
        } else {
            saw_private = false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::{TempDir, tempdir};

    struct Fixture {
        temporary_directory: TempDir,
        workspace: PathBuf,
        home: PathBuf,
        active: PathBuf,
        root_profile: PathBuf,
        sibling: PathBuf,
        policy: OutboundSafetyPolicy,
    }

    impl Fixture {
        fn new() -> Self {
            let temporary_directory = tempdir().unwrap();
            let base = temporary_directory.path();
            let workspace = base.join("workspace");
            let home = base.join("operator-home");
            let active = base.join("profiles/active");
            let root_profile = base.join("profiles/root");
            let sibling = base.join("profiles/sibling");
            for directory in [&workspace, &home, &active, &root_profile, &sibling] {
                std::fs::create_dir_all(directory).unwrap();
            }
            let policy = OutboundSafetyPolicy::from_profile_homes(
                [home.clone()],
                active.clone(),
                root_profile.clone(),
                [sibling.clone()],
            );
            Self {
                temporary_directory,
                workspace,
                home,
                active,
                root_profile,
                sibling,
                policy,
            }
        }

        fn all_hermes_roots(&self) -> [&Path; 3] {
            [&self.active, &self.root_profile, &self.sibling]
        }
    }

    fn write_file(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"ordinary test data").unwrap();
    }

    fn synthetic_pgp_private_key() -> String {
        [
            "-----BEGIN ",
            "PGP ",
            "PRIVATE",
            " KEY BLOCK",
            "-----",
            "\n",
        ]
        .concat()
    }

    fn synthetic_whitespace_private_key() -> String {
        ["-----BEGIN", "  ", "PRIVATE", "\t", "KEY", "-----", "\n"].concat()
    }

    fn assert_denied(result: &Result<PathBuf, OutboundPathDenial>, expected: OutboundPathDenial) {
        assert_eq!(result, &Err(expected));
    }

    #[test]
    fn every_sensitive_home_directory_is_blocked_lexically_and_after_resolution() {
        let fixture = Fixture::new();
        for &entry in SENSITIVE_HOME_DIRS {
            let existing = fixture.home.join(entry).join("artifact.txt");
            write_file(&existing);
            assert_denied(
                &fixture.policy.check_outbound_upload(&existing),
                OutboundPathDenial::HomeCredentialDir,
            );

            let folded_case = fixture
                .home
                .join(entry.to_uppercase())
                .join("not-created.txt");
            assert_denied(
                &fixture.policy.check_outbound_path(&folded_case),
                OutboundPathDenial::HomeCredentialDir,
            );
        }
        assert_eq!(SENSITIVE_HOME_DIRS.len(), 9);
    }

    #[test]
    fn sensitive_home_directories_are_blocked_below_nested_components() {
        let fixture = Fixture::new();
        for relative in [
            "backup/.aws/credentials",
            "backup/.ssh/config",
            "backup/.config/gh/hosts.yml",
            "backup/.config/gcloud/credentials.db",
        ] {
            let path = fixture.home.join(relative);
            write_file(&path);
            assert_denied(
                &fixture.policy.check_outbound_upload(&path),
                OutboundPathDenial::HomeCredentialDir,
            );
        }
    }

    #[test]
    fn unicode_case_folding_covers_sensitive_directory_names() {
        let fixture = Fixture::new();
        let path = fixture.home.join(".\u{17f}sh").join("artifact.txt");
        write_file(&path);
        assert_denied(
            &fixture.policy.check_outbound_upload(&path),
            OutboundPathDenial::HomeCredentialDir,
        );
    }

    #[test]
    fn credential_globs_and_home_credential_filenames_are_blocked() {
        let fixture = Fixture::new();
        for name in [
            ".env",
            ".env.local",
            ".envrc",
            "server.key",
            "cert.pem",
            "bundle.p12",
            "bundle.pfx",
            "id_rsa_backup",
            "id_dsa",
            "id_ecdsa",
            "id_ed25519_backup",
            ".bash_history",
            ".netrc",
            "_netrc",
            ".npmrc",
            ".pypirc",
            ".git-credentials",
            ".pgpass",
            ".op.env",
            ".bashrc",
            ".zshrc",
            ".profile",
            ".bash_profile",
            ".zprofile",
            ".ENV.LOCAL",
            ".BASHRC",
            "SERVER.KEY",
        ] {
            for base in [&fixture.workspace, &fixture.home] {
                let path = base.join(name);
                write_file(&path);
                assert_denied(
                    &fixture.policy.check_outbound_upload(&path),
                    OutboundPathDenial::CredentialFileName,
                );
            }
        }
    }

    #[test]
    fn every_hermes_credential_store_is_blocked_for_every_profile_root() {
        let fixture = Fixture::new();
        let protected = [
            "auth.json",
            "auth.json.backup",
            "auth.lock",
            "credentials",
            "config.yaml",
            ".env",
            ".op.env",
            ".anthropic_oauth.json",
            "auth/google_oauth.json",
            "webhook_subscriptions.json",
            ".proxy_token.12345.tmp",
            "mcp-tokens/token.json",
            "proxy_token",
            "bws_cache.json",
            "bws_cache.enc.json",
            "op_cache.json",
            "photon-sidecar.json",
            "cache/bws_cache.json",
            "cache/bws_cache.enc.json",
            "cache/op_cache.json",
            "runtime/photon-sidecar.json",
            "google_token.json",
            "google_client_secret.json",
            "google_oauth_pending.json",
            "skills/.hub/token.json",
            "vault/item.json",
            "webapp/index.html",
            "sessions/session.json",
            "state.db",
            "state.db-wal",
            "state.db-shm",
            "state.db-journal",
            "state.db.backup",
            "kanban.db",
            "kanban.db-wal",
            "browser-profile/default/preferences.json",
            "browser-profiles/default/preferences.json",
            "pairing/request.json",
            "platforms/pairing/request.json",
            "whatsapp/session/credentials.json",
            "platforms/whatsapp/session/credentials.json",
            "matrix/store/state.json",
            "platforms/matrix/store/state.json",
            "backend_migration/migration.json",
        ];
        for root in fixture.all_hermes_roots() {
            for relative in protected {
                let path = root.join(relative);
                write_file(&path);
                assert_denied(
                    &fixture.policy.check_outbound_upload(&path),
                    OutboundPathDenial::HermesCredentialStore,
                );
            }
        }
    }

    #[test]
    fn hermes_credential_directories_are_blocked_themselves() {
        let fixture = Fixture::new();
        for root in fixture.all_hermes_roots() {
            for &relative in HERMES_CREDENTIAL_DIRS {
                let directory = root.join(relative);
                std::fs::create_dir_all(&directory).unwrap();
                assert_denied(
                    &fixture.policy.check_outbound_path(&directory),
                    OutboundPathDenial::HermesCredentialStore,
                );
            }
        }
    }

    #[test]
    fn ordinary_project_files_and_missing_media_targets_are_allowed() {
        let fixture = Fixture::new();
        let project_auth = fixture.workspace.join("project/auth.json");
        let report = fixture.workspace.join("report.json");
        write_file(&project_auth);
        write_file(&report);
        assert_eq!(
            fixture.policy.check_outbound_upload(&project_auth),
            Ok(std::fs::canonicalize(&project_auth).unwrap())
        );
        assert_eq!(
            fixture.policy.check_outbound_upload(&report),
            Ok(std::fs::canonicalize(&report).unwrap())
        );
        let missing = fixture.workspace.join("project/new-report.json");
        assert!(fixture.policy.check_outbound_path(&missing).is_ok());
        let unrelated_store = fixture.workspace.join("mcp-tokens/example.json");
        write_file(&unrelated_store);
        assert!(
            fixture
                .policy
                .check_outbound_upload(&unrelated_store)
                .is_ok()
        );
    }

    #[test]
    fn broad_roots_are_blocked() {
        let fixture = Fixture::new();
        assert_denied(
            &fixture.policy.check_outbound_path(Path::new("/")),
            OutboundPathDenial::BroadRoot,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&fixture.home),
            OutboundPathDenial::BroadRoot,
        );
        for root in fixture.all_hermes_roots() {
            assert_denied(
                &fixture.policy.check_outbound_path(root),
                OutboundPathDenial::BroadRoot,
            );
        }
        for drive_root in [r"C:\", "D:/"] {
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(drive_root)),
                OutboundPathDenial::BroadRoot,
            );
        }
    }

    #[test]
    fn nt_unc_device_and_drive_relative_paths_are_rejected() {
        let fixture = Fixture::new();
        for invalid in [
            "",
            "bad\0name",
            r"\??\C:\secret.txt",
            r"\\?\C:\secret.txt",
            r"\\.\PhysicalDrive0",
            r"\\host\share",
            "//?/C:/secret.txt",
            "//./PhysicalDrive0",
            "//host/share/secret.txt",
            "/??/UNC/host/share",
            r"\??/C:/Windows",
            r"\/??/UNC/host/share",
            "//?/GLOBALROOT/Device/Harddisk0",
            "CON",
            "C:CON",
            "C:NUL.txt",
            "report/PRN.txt",
            r"C:\AUX\artifact.txt",
            "com1.txt",
            "LPT9:stream",
        ] {
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn every_ascii_control_byte_is_rejected_before_filesystem_access() {
        let fixture = Fixture::new();
        for byte in (0x00_u8..=0x1F).chain(std::iter::once(0x7F)) {
            let invalid = format!("report{}artifact.png", char::from(byte));
            assert_denied(
                &fixture.policy.check_outbound_path(Path::new(&invalid)),
                OutboundPathDenial::InvalidPath,
            );
            assert_denied(
                &fixture.policy.check_outbound_upload(Path::new(&invalid)),
                OutboundPathDenial::InvalidPath,
            );
        }
    }

    #[test]
    fn upload_rejects_a_directory() {
        let fixture = Fixture::new();
        let directory = fixture.workspace.join("images");
        std::fs::create_dir(&directory).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&directory),
            OutboundPathDenial::NotRegularFile,
        );
        assert!(fixture.policy.check_outbound_path(&directory).is_ok());
    }

    #[test]
    fn missing_paths_are_not_regular_uploads() {
        let fixture = Fixture::new();
        assert_denied(
            &fixture
                .policy
                .check_outbound_upload(&fixture.workspace.join("missing.png")),
            OutboundPathDenial::NotRegularFile,
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_cannot_hide_home_or_sibling_profile_credentials() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let private_key = fixture.home.join(".ssh/id_ed25519");
        write_file(&private_key);
        let key_link = fixture.workspace.join("harmless-image.png");
        symlink(&private_key, &key_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&key_link),
            OutboundPathDenial::HomeCredentialDir,
        );

        let sibling_auth = fixture.sibling.join("auth.json");
        write_file(&sibling_auth);
        let auth_link = fixture.workspace.join("ordinary-response.json");
        symlink(&sibling_auth, &auth_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&auth_link),
            OutboundPathDenial::HermesCredentialStore,
        );

        let missing_target = fixture.workspace.join("future-image.png");
        let directory_link = fixture.workspace.join("linked-media");
        symlink(fixture.home.join(".ssh"), &directory_link).unwrap();
        assert_denied(
            &fixture
                .policy
                .check_outbound_path(&directory_link.join(missing_target.file_name().unwrap())),
            OutboundPathDenial::HomeCredentialDir,
        );
    }

    #[cfg(unix)]
    #[test]
    fn uploads_reject_fifos_sockets_and_broken_links() {
        use std::os::unix::fs::symlink;
        use std::os::unix::net::UnixListener;
        use std::process::Command;

        let fixture = Fixture::new();
        let fifo = fixture.workspace.join("stream.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert_denied(
            &fixture.policy.check_outbound_upload(&fifo),
            OutboundPathDenial::NotRegularFile,
        );

        let socket = fixture.workspace.join("service.socket");
        let _listener = UnixListener::bind(&socket).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&socket),
            OutboundPathDenial::NotRegularFile,
        );

        let broken_link = fixture.workspace.join("broken.png");
        symlink(fixture.workspace.join("absent-target.png"), &broken_link).unwrap();
        assert_denied(
            &fixture.policy.check_outbound_upload(&broken_link),
            OutboundPathDenial::NotRegularFile,
        );
        assert_denied(
            &fixture.policy.check_outbound_path(&broken_link),
            OutboundPathDenial::IoError,
        );
    }

    #[test]
    fn denial_messages_are_neutral_and_path_redacted() {
        let fixture = Fixture::new();
        let home = fixture.home.to_string_lossy();
        for denial in [
            OutboundPathDenial::InvalidPath,
            OutboundPathDenial::BroadRoot,
            OutboundPathDenial::HomeCredentialDir,
            OutboundPathDenial::CredentialFileName,
            OutboundPathDenial::HermesCredentialStore,
            OutboundPathDenial::BlockedDevicePath,
            OutboundPathDenial::PseudoFilesystemWrite,
            OutboundPathDenial::NotRegularFile,
            OutboundPathDenial::IoError,
        ] {
            let message = denial.to_string();
            assert!(!message.contains(home.as_ref()));
            assert!(!message.contains("artifact.txt"));
            assert!(!message.contains("ordinary test data"));
        }
    }

    #[test]
    fn device_and_pseudo_filesystem_classification_matches_the_contract() {
        for path in [
            "/dev/zero",
            "/dev/random",
            "/dev/urandom",
            "/dev/full",
            "/dev/fd/0",
            "/dev/fd/1",
            "/dev/fd/2",
            "/dev/stdout",
            "/proc/self/environ",
            "/proc/4321/cmdline",
            "/proc/4321/task/8765/maps",
            "/proc/self/smaps_rollup",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        for path in ["/dev/null", "/dev/shm/note", "/proc/self/status"] {
            assert!(!is_blocked_device_path(Path::new(path)), "{path}");
        }

        for path in [
            "/dev/sda",
            "/proc/self/mem",
            "/sys/kernel",
            "/DEV/SHM/x",
            "/dev",
        ] {
            assert!(is_pseudo_filesystem_write_path(Path::new(path)), "{path}");
        }
        for path in ["/dev/shm", "/dev/shm/ok", "proc/self/mem", "relative/dev"] {
            assert!(!is_pseudo_filesystem_write_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn blocked_proc_suffixes_match_components_without_a_root_dir() {
        for path in [
            "/proc/self/fd/0",
            "/proc/self/fd/1",
            "/proc/self/fd/2",
            "/proc/4321/environ",
            "/proc/4321/cmdline",
            "/proc/4321/maps",
            "/proc/4321/smaps",
            "/proc/4321/smaps_rollup",
            "/proc/4321/numa_maps",
            "/proc/4321/mem",
            "/proc/4321/auxv",
            "/proc/4321/pagemap",
            "/proc/4321/task/8765/fd/2",
            "/proc/./self/../self/environ",
            "/PROC/self/ENVIRON",
            "/Proc/Self/Fd/1",
        ] {
            assert!(is_blocked_device_path(Path::new(path)), "{path}");
        }
        for path in [
            "/proc",
            "/proc/",
            "/proc/self/status",
            "/proc/self/mountinfo",
            "/procfs/self/environ",
            "/proc/self/environ.bak",
            "/proc/self/memory",
            "proc/self/environ",
        ] {
            assert!(!is_blocked_device_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn project_env_basenames_fold_case_and_keep_templates_safe() {
        for name in [
            ".env",
            ".env.local",
            ".env.development",
            ".env.production",
            ".env.test",
            ".env.staging",
            ".envrc",
            ".ENV.LOCAL",
            ".env.\u{17f}taging",
        ] {
            assert!(is_project_env_basename(name), "{name}");
        }
        for name in [".env.example", ".env.sample", ".env.template", "notes.env"] {
            assert!(!is_project_env_basename(name), "{name}");
        }
    }

    #[test]
    fn read_and_write_guards_refuse_credentials_and_allow_templates() {
        let fixture = Fixture::new();
        write_file(&fixture.workspace.join(".env"));
        write_file(&fixture.workspace.join(".env.local"));
        write_file(&fixture.workspace.join(".envrc"));
        write_file(&fixture.workspace.join(".env.example"));
        write_file(&fixture.sibling.join("auth.json"));
        write_file(&fixture.sibling.join("vault/item.json"));

        for name in [".env", ".env.local", ".envrc"] {
            assert_denied(
                &fixture
                    .policy
                    .check_read_path(&fixture.workspace.join(name)),
                OutboundPathDenial::CredentialFileName,
            );
            assert_denied(
                &fixture
                    .policy
                    .check_write_path(&fixture.workspace.join(name)),
                OutboundPathDenial::CredentialFileName,
            );
        }
        assert_denied(
            &fixture.policy.check_read_path(Path::new("/dev/zero")),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(Path::new("/proc/self/environ")),
            OutboundPathDenial::BlockedDevicePath,
        );
        assert_denied(
            &fixture
                .policy
                .check_write_path(Path::new("/proc/sys/kernel")),
            OutboundPathDenial::PseudoFilesystemWrite,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(&fixture.sibling.join("auth.json")),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &fixture
                .policy
                .check_read_path(&fixture.sibling.join("vault/item.json")),
            OutboundPathDenial::HermesCredentialStore,
        );
        for name in [".bashrc", "id_rsa", "server.pem"] {
            assert_denied(
                &fixture
                    .policy
                    .check_write_path(&fixture.workspace.join(name)),
                OutboundPathDenial::CredentialFileName,
            );
        }

        let template = fixture.workspace.join(".env.example");
        assert!(fixture.policy.check_read_path(&template).is_ok());
        assert!(fixture.policy.check_write_path(&template).is_ok());
        let normal = fixture.workspace.join("notes.txt");
        write_file(&normal);
        assert!(fixture.policy.check_read_path(&normal).is_ok());
        assert!(fixture.policy.check_write_path(&normal).is_ok());
    }

    #[test]
    fn upload_scanner_detects_scoped_text_binary_and_private_key_material() {
        let fixture = Fixture::new();
        let mut scope = SecretScope::in_memory();
        let scoped_marker = ["synth", "etic", "upload", "value", "42"].join("-");
        scope.set("SCANNED_VALUE", scoped_marker.clone()).unwrap();
        let short_marker = ["98", "76"].concat();
        scope
            .set("SHORT_SCANNED_VALUE", short_marker.clone())
            .unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, Some(&scope));

        assert_eq!(scanner.scan_bytes(b"ordinary build notes\n"), Ok(()));
        assert_eq!(
            scanner.scan_bytes(format!("prefix {scoped_marker} suffix").as_bytes()),
            Err("scoped_secret_match")
        );
        let mut binary = b"header\0".to_vec();
        binary.extend_from_slice(scoped_marker.as_bytes());
        binary.extend_from_slice(b"\xff\n");
        assert_eq!(scanner.scan_bytes(&binary), Err("scoped_secret_match"));
        assert_eq!(
            scanner.scan_bytes(format!("short {short_marker} value").as_bytes()),
            Err("scoped_secret_match")
        );
        let mut short_binary = b"binary\0".to_vec();
        short_binary.extend_from_slice(short_marker.as_bytes());
        short_binary.extend_from_slice(b"\xff\n");
        assert_eq!(
            scanner.scan_bytes(&short_binary),
            Err("scoped_secret_match")
        );

        let pem = [
            "-----BEGIN ",
            "RSA ",
            "PRIVATE",
            " KEY-----",
            "\n",
            "synthetic body\n",
            "-----END ",
            "RSA ",
            "PRIVATE",
            " KEY-----",
            "\n",
        ]
        .concat();
        assert_eq!(
            scanner.scan_bytes(pem.as_bytes()),
            Err("private_key_material")
        );
        let ec_header = ["-----BEGIN ", "EC ", "PRIVATE", " KEY-----", "\n"].concat();
        assert_eq!(
            scanner.scan_bytes(ec_header.as_bytes()),
            Err("private_key_material")
        );
        assert_eq!(
            scanner.scan_bytes(synthetic_pgp_private_key().as_bytes()),
            Err("private_key_material")
        );
        assert_eq!(
            scanner.scan_bytes(synthetic_whitespace_private_key().as_bytes()),
            Err("private_key_material")
        );

        let debug = format!("{scanner:?}");
        assert!(debug.contains("has_secrets: true"), "{debug}");
        assert!(!debug.contains(&scoped_marker), "{debug}");
    }

    #[test]
    fn private_key_header_detection_handles_pgp_and_whitespace_variants() {
        let pgp = synthetic_pgp_private_key();
        let whitespace = synthetic_whitespace_private_key();
        let openssh = ["-----BEGIN ", "OPENSSH ", "PRIVATE", " KEY-----"].concat();
        let encrypted = ["-----BEGIN ", "ENCRYPTED ", "PRIVATE", " KEY-----"].concat();
        for header in [pgp, whitespace, openssh, encrypted] {
            assert!(
                contains_private_key_header(header.as_bytes()),
                "header was not detected"
            );
        }

        let public = ["-----BEGIN ", "PUBLIC KEY", "-----"].concat();
        assert!(!contains_private_key_header(public.as_bytes()));
        let line_broken = ["-----BEGIN ", "PRIVATE", "\n", "KEY", "-----"].concat();
        assert!(!contains_private_key_header(line_broken.as_bytes()));
    }

    #[test]
    fn upload_scanner_rejects_device_paths_before_opening() {
        let fixture = Fixture::new();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        for path in ["/dev/zero", "/proc/self/maps", "/proc/self/environ"] {
            assert_eq!(
                scanner.scan_file(Path::new(path)),
                UploadScanOutcome::BlockedPath(OutboundPathDenial::BlockedDevicePath),
                "{path}"
            );
        }
    }

    #[test]
    fn upload_scanner_caps_limits_and_scans_existing_files() {
        let fixture = Fixture::new();
        assert!(OutboundUploadScanner::with_max_bytes(&fixture.policy, None, 0).is_err());
        assert!(
            OutboundUploadScanner::with_max_bytes(
                &fixture.policy,
                None,
                MAX_UPLOAD_SCAN_CAP_BYTES.saturating_add(1)
            )
            .is_err()
        );

        let clean = fixture.workspace.join("clean.txt");
        write_file(&clean);
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        #[cfg(unix)]
        {
            let expected_size = std::fs::metadata(&clean).unwrap().len();
            let expected_canonical_path = std::fs::canonicalize(&clean).unwrap();
            let expected_sha256 = Redactor::sha256_hex(b"ordinary test data");
            let expected_identity = scanned_file_identity(&std::fs::metadata(&clean).unwrap());
            match scanner.scan_file(&clean) {
                UploadScanOutcome::Clean {
                    canonical_path,
                    size_bytes,
                    sha256,
                    identity,
                } => {
                    assert_eq!(canonical_path, expected_canonical_path);
                    assert_eq!(size_bytes, expected_size);
                    assert_eq!(sha256, expected_sha256);
                    assert_eq!(identity, expected_identity);
                }
                other => panic!("clean scan returned {other:?}"),
            }

            let payload = scanner.scan_and_read_file(&clean).unwrap();
            assert_eq!(payload.canonical_path, expected_canonical_path);
            assert_eq!(payload.size_bytes, expected_size);
            assert_eq!(payload.sha256, expected_sha256);
            assert_eq!(payload.identity, expected_identity);
            assert_eq!(payload.bytes.as_slice(), b"ordinary test data".as_slice());
            let payload_debug = format!("{payload:?}");
            assert!(payload_debug.contains("bytes_len: 18"), "{payload_debug}");
            assert!(
                !payload_debug.contains("ordinary test data"),
                "{payload_debug}"
            );
        }
        #[cfg(not(unix))]
        {
            assert_eq!(
                scanner.scan_file(&clean),
                UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError)
            );
            assert_eq!(
                scanner.scan_and_read_file(&clean),
                Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
            );
        }

        let large = fixture.workspace.join("large.txt");
        std::fs::write(&large, b"0123456789abcdef").unwrap();
        let capped = OutboundUploadScanner::with_max_bytes(&fixture.policy, None, 8).unwrap();
        #[cfg(unix)]
        assert_eq!(
            capped.scan_file(&large),
            UploadScanOutcome::FileTooLarge { max_bytes: 8 }
        );
        #[cfg(not(unix))]
        assert_eq!(
            capped.scan_file(&large),
            UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError)
        );
        assert_eq!(scanner.scan_bytes(b"0123456789abcdef"), Ok(()));
        assert_eq!(
            capped.scan_bytes(b"0123456789abcdef"),
            Err("payload_too_large")
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_the_descriptor_after_a_symlink_swap() {
        let fixture = Fixture::new();
        let inside = fixture.workspace.join("inside.txt");
        std::fs::write(&inside, b"original inside bytes").unwrap();
        let outside_directory = fixture.temporary_directory.path().join("outside");
        std::fs::create_dir_all(&outside_directory).unwrap();
        let outside = outside_directory.join("outside.txt");
        std::fs::write(&outside, b"outside replacement bytes").unwrap();

        let canonical = std::fs::canonicalize(&inside).unwrap();
        let file = std::fs::File::open(&inside).unwrap();
        std::fs::remove_file(&inside).unwrap();
        std::os::unix::fs::symlink(&outside, &inside).unwrap();

        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        assert_eq!(
            scanner.scan_and_read_pinned_file(&inside, &canonical, &file),
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_succeeds_when_descriptor_matches_validated_path() {
        let fixture = Fixture::new();
        let path = fixture.workspace.join("pinned-match.txt");
        std::fs::write(&path, b"verified pinned descriptor bytes").unwrap();
        let canonical = std::fs::canonicalize(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        let payload = scanner
            .scan_and_read_pinned_file(&path, &canonical, &file)
            .unwrap();
        assert_eq!(
            payload.bytes.as_slice(),
            b"verified pinned descriptor bytes".as_slice()
        );
        assert_eq!(payload.canonical_path, canonical);
        assert_eq!(
            payload.identity,
            scanned_file_identity(&std::fs::metadata(&path).unwrap())
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_descriptor_identity_mismatch() {
        let fixture = Fixture::new();
        let declared_path = fixture.workspace.join("declared.txt");
        let decoy_path = fixture.workspace.join("decoy.txt");
        std::fs::write(&declared_path, b"declared file bytes").unwrap();
        std::fs::write(&decoy_path, b"decoy file bytes").unwrap();
        let mismatched_file = std::fs::File::open(&decoy_path).unwrap();
        let declared_canonical = std::fs::canonicalize(&declared_path).unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, None);
        assert_eq!(
            scanner.scan_and_read_pinned_file(
                &declared_path,
                &declared_canonical,
                &mismatched_file
            ),
            Err(UploadScanOutcome::BlockedPath(OutboundPathDenial::IoError))
        );

        let directory_handle = std::fs::File::open(&fixture.workspace).unwrap();
        assert_eq!(
            scanner.scan_and_read_pinned_file(
                &declared_path,
                &declared_canonical,
                &directory_handle
            ),
            Err(UploadScanOutcome::BlockedPath(
                OutboundPathDenial::NotRegularFile
            ))
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_existent_symlinked_root_is_resolved_and_rejected_by_callers() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new();
        let base = fixture.temporary_directory.path();
        let real_profiles = base.join("real-profiles");
        std::fs::create_dir_all(&real_profiles).unwrap();
        let linked_profiles = base.join("linked-profiles");
        symlink(&real_profiles, &linked_profiles).unwrap();

        let configured_sibling = linked_profiles.join("sibling");
        let resolved_sibling = std::fs::canonicalize(&real_profiles)
            .unwrap()
            .join("sibling");
        let canonical = canonical_roots(std::slice::from_ref(&configured_sibling)).unwrap();
        assert_eq!(
            canonical.as_slice(),
            std::slice::from_ref(&resolved_sibling)
        );

        let policy = OutboundSafetyPolicy::from_profile_homes(
            [fixture.home.clone()],
            fixture.active.clone(),
            fixture.root_profile.clone(),
            [configured_sibling],
        );
        let store_target = resolved_sibling.join("vault").join("artifact.bin");
        assert_denied(
            &policy.check_outbound_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_read_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_write_path(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
        assert_denied(
            &policy.check_outbound_upload(&store_target),
            OutboundPathDenial::NotRegularFile,
        );

        std::fs::create_dir_all(store_target.parent().unwrap()).unwrap();
        std::fs::write(&store_target, b"ordinary test data").unwrap();
        assert_denied(
            &policy.check_outbound_upload(&store_target),
            OutboundPathDenial::HermesCredentialStore,
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_scan_refuses_scoped_secrets_in_the_opened_descriptor() {
        let fixture = Fixture::new();
        let path = fixture.workspace.join("carrier.png");
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(b"custom-profile-value-9f8e7d");
        std::fs::write(&path, &bytes).unwrap();
        let canonical = std::fs::canonicalize(&path).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut scope = SecretScope::in_memory();
        scope
            .set("CUSTOM_PROFILE_VALUE", "custom-profile-value-9f8e7d")
            .unwrap();
        let scanner = OutboundUploadScanner::new(&fixture.policy, Some(&scope));
        assert_eq!(
            scanner.scan_and_read_pinned_file(&path, &canonical, &file),
            Err(UploadScanOutcome::BlockedSecretContent {
                rule: "scoped_secret_match"
            })
        );
    }
}
