//! Self-update manifest checking, strict SemVer downgrade protection, and SHA-256 verified staging.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor, SsrfPolicy};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::support::{
    DEFAULT_HTTP_TIMEOUT_SECS, atomic_write_private, enforce_https_download,
    http_get_bounded_with_policy, normalize_sha256_hex,
};

/// Default maximum size of a remote release manifest JSON payload (256 KiB).
pub const DEFAULT_MAX_MANIFEST_BYTES: usize = 256 * 1024;

/// Default maximum size of a downloaded release artifact (64 MiB).
pub const DEFAULT_MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

/// Strict `major.minor.patch` semantic version with total ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    /// Major version component (breaking changes).
    pub major: u64,
    /// Minor version component (backward-compatible additions).
    pub minor: u64,
    /// Patch version component (backward-compatible fixes).
    pub patch: u64,
}

impl SemVer {
    /// Construct a [`SemVer`] from explicit numeric components.
    pub const fn new(major: u64, minor: u64, patch: u64) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Strictly parse a `major.minor.patch` version string.
    ///
    /// Rejects leading zeros on multi-digit components (e.g. `01.0.0`), missing or extra
    /// segments, whitespace, signs, and pre-release/build suffixes.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        let mut parts = raw.split('.');
        let major_str = parts.next().ok_or_else(|| invalid_semver(raw))?;
        let minor_str = parts.next().ok_or_else(|| invalid_semver(raw))?;
        let patch_str = parts.next().ok_or_else(|| invalid_semver(raw))?;
        if parts.next().is_some() {
            return Err(invalid_semver(raw));
        }

        let major = parse_semver_component(major_str, raw)?;
        let minor = parse_semver_component(minor_str, raw)?;
        let patch = parse_semver_component(patch_str, raw)?;
        Ok(Self {
            major,
            minor,
            patch,
        })
    }

    /// Parse a release tag that may optionally carry a single leading `v` prefix (e.g. `v1.2.3`).
    pub fn parse_tag(raw: &str) -> HermesResult<Self> {
        let stripped = raw.strip_prefix('v').unwrap_or(raw);
        Self::parse(stripped)
    }
}

fn parse_semver_component(segment: &str, full: &str) -> HermesResult<u64> {
    if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid_semver(full));
    }
    if segment.len() > 1 && segment.starts_with('0') {
        return Err(invalid_semver(full));
    }
    segment.parse::<u64>().map_err(|_| invalid_semver(full))
}

fn invalid_semver(raw: &str) -> HermesError {
    HermesError::Validation(format!(
        "invalid semantic version '{raw}': expected strict major.minor.patch"
    ))
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

impl FromStr for SemVer {
    type Err = HermesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl Serialize for SemVer {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for SemVer {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Release metadata published at the update manifest endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseManifest {
    /// Strict semantic version of this release.
    pub version: SemVer,
    /// Expected 64-character hex SHA-256 digest of the release artifact.
    pub sha256: String,
    /// Direct HTTP(S) download URL of the release artifact (SSRF-validated).
    pub download_url: String,
    /// Human-readable release notes.
    #[serde(default)]
    pub notes: String,
}

/// Outcome of evaluating a release manifest or verifying a downloaded artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum UpdateDecision {
    /// The installed version already matches the advertised release.
    UpToDate {
        /// Currently installed version.
        current: SemVer,
        /// Latest version advertised by the manifest.
        latest: SemVer,
    },
    /// A valid update (or explicitly authorized downgrade) is available to stage.
    Available {
        /// Currently installed version.
        current: SemVer,
        /// Validated release manifest ready for download.
        release: ReleaseManifest,
    },
    /// The manifest version is lower than the current version and downgrades are disabled.
    BlockedDowngrade {
        /// Currently installed version.
        current: SemVer,
        /// Lower candidate version rejected by the downgrade guard.
        candidate: SemVer,
    },
    /// The downloaded artifact's SHA-256 digest did not match the release manifest.
    DigestMismatch {
        /// Expected normalized SHA-256 digest from the manifest.
        expected: String,
        /// Actual computed SHA-256 digest of the downloaded bytes.
        actual: String,
    },
}

/// Metadata for a verified release artifact atomically staged on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedUpdate {
    /// Version of the staged release artifact.
    pub version: SemVer,
    /// Verified lowercase hex SHA-256 digest of the staged file.
    pub sha256: String,
    /// Confined path to the staged artifact file.
    pub staged_path: PathBuf,
    /// Exact byte size written.
    pub bytes_written: usize,
}

/// Result returned by [`UpdateChecker::download_and_stage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageOutcome {
    /// Artifact passed downgrade and SHA-256 checks and was atomically staged on disk.
    Staged(StagedUpdate),
    /// Staging was skipped or refused due to an [`UpdateDecision`] (e.g. downgrade or digest mismatch).
    Decision(UpdateDecision),
}

/// SSRF-guarded release update checker with strict downgrade protection and digest verification.
#[derive(Debug, Clone)]
pub struct UpdateChecker {
    current_version: SemVer,
    manifest_url: String,
    allow_downgrade: bool,
    allow_private: bool,
    require_https_downloads: bool,
    max_manifest_bytes: usize,
    max_artifact_bytes: usize,
    timeout_secs: u64,
}

impl UpdateChecker {
    /// Construct an update checker anchored at `current_version` and `manifest_url`.
    ///
    /// Defaults to `allow_downgrade = false`, `require_https_downloads = true`,
    /// and strict public-only SSRF validation.
    pub fn new(current_version: SemVer, manifest_url: impl Into<String>) -> Self {
        Self {
            current_version,
            manifest_url: manifest_url.into(),
            allow_downgrade: false,
            allow_private: false,
            require_https_downloads: true,
            max_manifest_bytes: DEFAULT_MAX_MANIFEST_BYTES,
            max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
        }
    }

    /// Explicitly allow or forbid installing versions lower than `current_version`.
    pub const fn with_allow_downgrade(mut self, allow_downgrade: bool) -> Self {
        self.allow_downgrade = allow_downgrade;
        self
    }

    /// Allow or forbid private/loopback network destinations (for loopback tests only).
    pub const fn with_allow_private(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Require HTTPS downloads except for explicitly permitted loopback mirrors.
    pub const fn with_require_https_downloads(mut self, required: bool) -> Self {
        self.require_https_downloads = required;
        self
    }

    /// Override the maximum allowed download size for release artifacts.
    pub const fn with_max_artifact_bytes(mut self, max_bytes: usize) -> Self {
        self.max_artifact_bytes = max_bytes;
        self
    }

    /// Return the currently installed semantic version.
    pub const fn current_version(&self) -> SemVer {
        self.current_version
    }

    /// Return whether downgrades are currently permitted.
    pub const fn allow_downgrade(&self) -> bool {
        self.allow_downgrade
    }

    /// Pure version-comparison policy implementing the downgrade guard.
    pub fn evaluate_manifest(&self, manifest: &ReleaseManifest) -> UpdateDecision {
        if manifest.version == self.current_version {
            UpdateDecision::UpToDate {
                current: self.current_version,
                latest: manifest.version,
            }
        } else if manifest.version > self.current_version || self.allow_downgrade {
            UpdateDecision::Available {
                current: self.current_version,
                release: manifest.clone(),
            }
        } else {
            UpdateDecision::BlockedDowngrade {
                current: self.current_version,
                candidate: manifest.version,
            }
        }
    }

    /// Fetch and validate the remote release manifest and return the [`UpdateDecision`].
    pub async fn check(&self) -> HermesResult<UpdateDecision> {
        let bytes = http_get_bounded_with_policy(
            &self.manifest_url,
            self.allow_private,
            self.timeout_secs,
            self.max_manifest_bytes,
            self.require_https_downloads,
        )
        .await?;
        let mut manifest: ReleaseManifest = serde_json::from_slice(&bytes)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        enforce_https_download(&manifest.download_url, self.require_https_downloads)?;
        let _ = SsrfPolicy::validate_url(&manifest.download_url, self.allow_private)?;
        Ok(self.evaluate_manifest(&manifest))
    }

    /// Download a candidate release artifact, enforce the downgrade guard, verify its SHA-256
    /// digest in constant time, and atomically stage the verified binary inside `staging_dir`.
    ///
    /// Writes nothing to disk when the downgrade guard triggers or when the digest mismatches.
    pub async fn download_and_stage(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        let decision = self.evaluate_manifest(manifest);
        match decision {
            UpdateDecision::BlockedDowngrade { .. } | UpdateDecision::UpToDate { .. } => {
                return Ok(StageOutcome::Decision(decision));
            }
            UpdateDecision::Available { .. } | UpdateDecision::DigestMismatch { .. } => {}
        }

        let expected_sha = normalize_sha256_hex(&manifest.sha256)?;
        let artifact_bytes = http_get_bounded_with_policy(
            &manifest.download_url,
            self.allow_private,
            self.timeout_secs,
            self.max_artifact_bytes,
            self.require_https_downloads,
        )
        .await?;

        let actual_sha = Redactor::sha256_hex(&artifact_bytes);
        if !Redactor::constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
            return Ok(StageOutcome::Decision(UpdateDecision::DigestMismatch {
                expected: expected_sha,
                actual: actual_sha,
            }));
        }

        ensure_private_dir(staging_dir)?;
        let policy = PathPolicy::new(staging_dir)?;
        let file_name = format!("hermes-{}.bin", manifest.version);
        let staged_path = policy.check_write(Path::new(&file_name))?;
        atomic_write_private(&staged_path, &artifact_bytes)?;

        Ok(StageOutcome::Staged(StagedUpdate {
            version: manifest.version,
            sha256: actual_sha,
            staged_path,
            bytes_written: artifact_bytes.len(),
        }))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn updater_requires_https_by_default_and_allows_opt_out() {
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), "http://192.0.2.10/release.json");
        assert!(checker.require_https_downloads);
        let err = checker.check().await.unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(msg) if msg.contains("non-https") && msg.contains("require_https_downloads")),
            "{err:?}"
        );

        let opted_out = checker.with_require_https_downloads(false);
        assert!(!opted_out.require_https_downloads);
    }
}
