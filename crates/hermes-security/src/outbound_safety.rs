//! Fail-closed path validation for outbound media replies and uploads.

#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use crate::approval::{
    SENSITIVE_CREDENTIAL_FILES, SENSITIVE_HERMES_HOME_FILES, SENSITIVE_HOME_DIRS,
    SENSITIVE_SHELL_RC_FILES,
};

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
            Self::NotRegularFile => "outbound upload is not an existing regular file",
            Self::IoError => "outbound path could not be safely resolved",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for OutboundPathDenial {}

fn validate_raw_path(path: &Path) -> Result<(), OutboundPathDenial> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty()
        || bytes.starts_with(b"\\??\\")
        || bytes.starts_with(b"\\\\")
        || bytes.starts_with(b"//")
        || bytes.iter().any(u8::is_ascii_control)
    {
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
            Err(error) if error.kind() == ErrorKind::NotFound => {}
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

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::{TempDir, tempdir};

    struct Fixture {
        _temporary_directory: TempDir,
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
                _temporary_directory: temporary_directory,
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
            OutboundPathDenial::NotRegularFile,
            OutboundPathDenial::IoError,
        ] {
            let message = denial.to_string();
            assert!(!message.contains(home.as_ref()));
            assert!(!message.contains("artifact.txt"));
            assert!(!message.contains("ordinary test data"));
        }
    }
}
