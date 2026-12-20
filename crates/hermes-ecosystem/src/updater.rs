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

/// Domain-separation tag prefixed to every release-manifest Ed25519 signing payload.
pub const MANIFEST_SIGNING_DOMAIN: &[u8] = b"hermes-release-manifest-v1\n";

/// Exact length of an Ed25519 public key in bytes.
const ED25519_PUBLIC_KEY_BYTES: usize = 32;

/// Exact length of an Ed25519 signature in bytes.
const ED25519_SIGNATURE_BYTES: usize = 64;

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
    /// Optional 128-character hex-encoded 64-byte Ed25519 signature over
    /// [`canonical_signing_payload`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature_ed25519: Option<String>,
}

/// Trust outcome for a release manifest evaluated by [`UpdateChecker::verify_manifest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignatureStatus {
    /// The manifest signature was verified against the configured trusted key.
    Verified,
    /// No trusted key was configured and signature verification was not required.
    Unsigned,
}

/// Append an 8-byte big-endian length prefix followed by the exact field bytes.
fn push_length_prefixed(payload: &mut Vec<u8>, field: &[u8]) {
    let length = u64::try_from(field.len()).unwrap_or(u64::MAX);
    payload.extend_from_slice(&length.to_be_bytes());
    payload.extend_from_slice(field);
}

/// Build the canonical, domain-separated payload covered by an Ed25519 release signature.
///
/// The exact byte format is:
///
/// 1. the ASCII domain tag [`MANIFEST_SIGNING_DOMAIN`] (`hermes-release-manifest-v1\n`);
/// 2. the canonical `major.minor.patch` version string, prefixed by its 8-byte big-endian length;
/// 3. the exact `download_url` UTF-8 bytes, prefixed by their 8-byte big-endian length;
/// 4. the normalized lowercase 64-character hex `sha256` digest, prefixed by its 8-byte
///    big-endian length.
///
/// Release notes, signatures, and unrelated metadata are intentionally excluded so the
/// three security-critical fields are bound together under a dedicated domain tag.
pub fn canonical_signing_payload(manifest: &ReleaseManifest) -> Vec<u8> {
    let version = manifest.version.to_string();
    let sha256 = manifest.sha256.trim().to_ascii_lowercase();
    let mut payload = Vec::new();
    payload.extend_from_slice(MANIFEST_SIGNING_DOMAIN);
    push_length_prefixed(&mut payload, version.as_bytes());
    push_length_prefixed(&mut payload, manifest.download_url.as_bytes());
    push_length_prefixed(&mut payload, sha256.as_bytes());
    payload
}

/// Decode exactly `N` bytes from a strict, fixed-length hexadecimal string.
fn parse_fixed_hex<const N: usize>(raw: &str, label: &str) -> HermesResult<[u8; N]> {
    let expected_chars = N.saturating_mul(2);
    if raw.len() != expected_chars || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Security(format!(
            "{label} must be a {expected_chars}-character hex string"
        )));
    }
    let decoded = hex::decode(raw).map_err(|_| {
        HermesError::Security(format!("{label} must contain only hexadecimal characters"))
    })?;
    let bytes: [u8; N] = decoded
        .try_into()
        .map_err(|_| HermesError::Security(format!("{label} must decode to exactly {N} bytes")))?;
    Ok(bytes)
}

/// Parse a trusted Ed25519 public key from exactly 64 hexadecimal characters.
///
/// Whitespace, prefixes, separators, and any other non-hex characters are rejected.
pub fn parse_ed25519_public_key_hex(raw: &str) -> HermesResult<[u8; ED25519_PUBLIC_KEY_BYTES]> {
    parse_fixed_hex(raw, "trusted Ed25519 public key")
}

/// Verify the manifest's Ed25519 signature over [`canonical_signing_payload`].
///
/// Fails closed with [`HermesError::Security`] when the signature is missing,
/// malformed, or does not verify against `public_key`.
pub fn verify_manifest_signature(
    manifest: &ReleaseManifest,
    public_key: &[u8; ED25519_PUBLIC_KEY_BYTES],
) -> HermesResult<()> {
    let signature_hex = manifest.signature_ed25519.as_deref().ok_or_else(|| {
        HermesError::Security(
            "release manifest is missing signature_ed25519; refusing unsigned update".to_owned(),
        )
    })?;
    let signature = parse_fixed_hex::<ED25519_SIGNATURE_BYTES>(
        signature_hex,
        "release manifest Ed25519 signature",
    )?;
    let payload = canonical_signing_payload(manifest);
    ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, public_key.as_slice())
        .verify(payload.as_slice(), signature.as_slice())
        .map_err(|_| {
            HermesError::Security(
                "release manifest Ed25519 signature verification failed".to_owned(),
            )
        })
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
#[allow(clippy::struct_excessive_bools)]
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
    trusted_public_key: Option<[u8; ED25519_PUBLIC_KEY_BYTES]>,
    require_signature: bool,
}

impl UpdateChecker {
    /// Construct an update checker anchored at `current_version` and `manifest_url`.
    ///
    /// Defaults to `allow_downgrade = false`, `require_https_downloads = true`,
    /// `require_signature = true`, and strict public-only SSRF validation. Callers must
    /// explicitly use [`Self::with_require_signature`] with `false` to accept unsigned manifests.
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
            trusted_public_key: None,
            require_signature: true,
        }
    }

    /// Configure a trusted Ed25519 public key and require valid manifest signatures.
    ///
    /// Once a key is configured, every manifest is verified against it regardless of
    /// [`Self::with_require_signature`], and missing or invalid signatures fail closed.
    pub const fn with_trusted_public_key(mut self, key: [u8; ED25519_PUBLIC_KEY_BYTES]) -> Self {
        self.trusted_public_key = Some(key);
        self.require_signature = true;
        self
    }

    /// Explicitly require or permit unsigned manifests when no trusted key is configured.
    ///
    /// Signatures are required by default; pass `false` to deliberately accept unsigned manifests.
    /// A configured trusted key still requires a valid signature when this is `false`.
    pub const fn with_require_signature(mut self, require: bool) -> Self {
        self.require_signature = require;
        self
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

    /// Return whether a trusted Ed25519 public key is configured.
    pub const fn has_trusted_public_key(&self) -> bool {
        self.trusted_public_key.is_some()
    }

    /// Return whether signature verification is mandatory.
    pub const fn require_signature(&self) -> bool {
        self.require_signature
    }

    /// Fail closed when signature verification is required without a trusted key.
    fn ensure_signature_configuration(&self) -> HermesResult<()> {
        if self.require_signature && self.trusted_public_key.is_none() {
            return Err(HermesError::Config(
                "update signature verification required but no trusted Ed25519 public key configured"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Apply the configured trust policy to `manifest`.
    ///
    /// A configured trusted key always verifies `manifest.signature_ed25519`, even after
    /// [`Self::with_require_signature`] is called with `false`. Without a configured key, a manifest
    /// is accepted as [`SignatureStatus::Unsigned`] only when signatures are not required.
    pub fn verify_manifest(&self, manifest: &ReleaseManifest) -> HermesResult<SignatureStatus> {
        self.ensure_signature_configuration()?;
        if let Some(public_key) = self.trusted_public_key.as_ref() {
            verify_manifest_signature(manifest, public_key)?;
            Ok(SignatureStatus::Verified)
        } else {
            Ok(SignatureStatus::Unsigned)
        }
    }

    /// Pure version-comparison policy implementing the downgrade guard.
    ///
    /// This method intentionally does not evaluate signatures; call [`Self::verify_manifest`]
    /// before approving a manifest.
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

    /// Fetch and validate the remote release manifest, returning its signature status and the
    /// [`UpdateDecision`].
    ///
    /// Signature verification is enforced before a manifest can be approved as an update.
    pub async fn check_with_signature_status(
        &self,
    ) -> HermesResult<(SignatureStatus, UpdateDecision)> {
        self.ensure_signature_configuration()?;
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
        let signature_status = self.verify_manifest(&manifest)?;
        Ok((signature_status, self.evaluate_manifest(&manifest)))
    }

    /// Fetch and validate the remote release manifest and return the [`UpdateDecision`].
    pub async fn check(&self) -> HermesResult<UpdateDecision> {
        let (_, decision) = self.check_with_signature_status().await?;
        Ok(decision)
    }

    /// Verify the manifest signature, then download a candidate release artifact, enforce the
    /// downgrade guard, verify its SHA-256 digest in constant time, and atomically stage the
    /// verified binary inside `staging_dir`.
    ///
    /// Signature verification happens before version evaluation, any network request, or any
    /// disk write, so an unsigned or tampered manifest is rejected before the artifact is
    /// fetched. Writes nothing to disk when signature verification fails, the downgrade guard
    /// triggers, or the digest mismatches.
    pub async fn stage_update(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        self.verify_manifest(manifest)?;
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

    /// Backward-compatible alias for [`Self::stage_update`].
    pub async fn download_and_stage(
        &self,
        manifest: &ReleaseManifest,
        staging_dir: &Path,
    ) -> HermesResult<StageOutcome> {
        self.stage_update(manifest, staging_dir).await
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::Json;
    use axum::Router;
    use axum::routing::get;
    use ring::signature::Ed25519KeyPair;
    use tempfile::tempdir;

    use super::*;

    const TEST_SEED: [u8; 32] = [0x42; 32];

    fn test_keypair() -> Ed25519KeyPair {
        Ed25519KeyPair::from_seed_unchecked(&TEST_SEED).unwrap()
    }

    fn public_key_bytes(keypair: &Ed25519KeyPair) -> [u8; ED25519_PUBLIC_KEY_BYTES] {
        let mut key = [0u8; ED25519_PUBLIC_KEY_BYTES];
        key.copy_from_slice(
            <Ed25519KeyPair as ring::signature::KeyPair>::public_key(keypair).as_ref(),
        );
        key
    }

    fn sign_manifest(manifest: &mut ReleaseManifest, keypair: &Ed25519KeyPair) {
        let signature = keypair.sign(&canonical_signing_payload(manifest));
        manifest.signature_ed25519 = Some(hex::encode(signature.as_ref()));
    }

    fn sample_manifest(download_url: impl Into<String>) -> ReleaseManifest {
        ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: "a".repeat(64),
            download_url: download_url.into(),
            notes: "Signed release fixtures".to_owned(),
            signature_ed25519: None,
        }
    }

    async fn serve_counting_artifact(counter: Arc<AtomicUsize>, body: Vec<u8>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/artifact.bin",
            get(move || {
                let counter = Arc::clone(&counter);
                let body = body.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    body
                }
            }),
        );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        base
    }

    #[tokio::test]
    async fn updater_requires_https_by_default_and_allows_opt_out() {
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), "http://192.0.2.10/release.json")
            .with_require_signature(false);
        assert!(checker.require_https_downloads);
        let err = checker.check().await.unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(msg) if msg.contains("non-https") && msg.contains("require_https_downloads")),
            "{err:?}"
        );

        let opted_out = checker.with_require_https_downloads(false);
        assert!(!opted_out.require_https_downloads);
    }

    #[test]
    fn canonical_signing_payload_is_domain_separated_and_length_prefixed() {
        let manifest = ReleaseManifest {
            version: SemVer::new(1, 2, 3),
            sha256: "AB".repeat(32),
            download_url: "https://releases.example.invalid/hermes-1.2.3".to_owned(),
            notes: "ignored metadata".to_owned(),
            signature_ed25519: None,
        };
        let payload = canonical_signing_payload(&manifest);
        let lowercase_sha = "ab".repeat(32);
        let fields = [
            "1.2.3",
            "https://releases.example.invalid/hermes-1.2.3",
            lowercase_sha.as_str(),
        ];
        let mut expected = MANIFEST_SIGNING_DOMAIN.to_vec();
        for field in fields {
            expected.extend_from_slice(&u64::try_from(field.len()).unwrap().to_be_bytes());
            expected.extend_from_slice(field.as_bytes());
        }
        assert_eq!(payload, expected);
        assert!(payload.starts_with(b"hermes-release-manifest-v1\n"));

        let mut changed_notes = manifest.clone();
        changed_notes.notes = "different metadata".to_owned();
        assert_eq!(canonical_signing_payload(&changed_notes), payload);

        let mut changed_signature = manifest;
        changed_signature.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        assert_eq!(canonical_signing_payload(&changed_signature), payload);
    }

    #[test]
    fn unsigned_manifest_json_remains_backward_compatible() {
        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let value = serde_json::to_value(&manifest).unwrap();
        assert!(value.get("signature_ed25519").is_none());
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, manifest);

        let mut signed = manifest;
        signed.signature_ed25519 = Some("00".repeat(ED25519_SIGNATURE_BYTES));
        let value = serde_json::to_value(&signed).unwrap();
        assert_eq!(
            value["signature_ed25519"].as_str(),
            signed.signature_ed25519.as_deref()
        );
        let decoded: ReleaseManifest = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, signed);
    }

    #[test]
    fn ed25519_public_key_hex_is_strictly_validated() {
        let keypair = test_keypair();
        let expected = public_key_bytes(&keypair);
        let encoded = hex::encode(expected);
        assert_eq!(parse_ed25519_public_key_hex(&encoded).unwrap(), expected);
        assert_eq!(
            parse_ed25519_public_key_hex(&encoded.to_ascii_uppercase()).unwrap(),
            expected
        );

        for invalid in [
            String::new(),
            encoded[..62].to_owned(),
            format!("{encoded}00"),
            "zz".repeat(32),
            format!(" {encoded}"),
            format!("{encoded}\n"),
        ] {
            let error = parse_ed25519_public_key_hex(&invalid).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        }
    }

    #[test]
    fn signed_manifest_rejects_tampering_and_wrong_keys() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        sign_manifest(&mut manifest, &keypair);
        verify_manifest_signature(&manifest, &public_key).unwrap();

        let other_keypair = Ed25519KeyPair::from_seed_unchecked(&[0x24; 32]).unwrap();
        let other_public_key = public_key_bytes(&other_keypair);
        let wrong_key_error = verify_manifest_signature(&manifest, &other_public_key).unwrap_err();
        assert!(
            matches!(wrong_key_error, HermesError::Security(_)),
            "{wrong_key_error:?}"
        );

        let wrong_checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(other_public_key);
        let checker_error = wrong_checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(checker_error, HermesError::Security(_)),
            "{checker_error:?}"
        );

        let mut version_tampered = manifest.clone();
        version_tampered.version = SemVer::new(9, 9, 8);
        assert!(matches!(
            verify_manifest_signature(&version_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut url_tampered = manifest.clone();
        url_tampered.download_url = "https://releases.example.invalid/hermes-9.9.8".to_owned();
        assert!(matches!(
            verify_manifest_signature(&url_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut sha_tampered = manifest.clone();
        sha_tampered.sha256 = "f".repeat(64);
        assert!(matches!(
            verify_manifest_signature(&sha_tampered, &public_key).unwrap_err(),
            HermesError::Security(_)
        ));

        let mut uppercase_sha = manifest;
        uppercase_sha.sha256 = uppercase_sha.sha256.to_ascii_uppercase();
        verify_manifest_signature(&uppercase_sha, &public_key).unwrap();
    }

    #[test]
    fn missing_or_malformed_signatures_fail_closed_when_key_is_configured() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_trusted_public_key(public_key)
        .with_require_signature(false);
        let mut manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");

        let missing_error = checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(missing_error, HermesError::Security(_)),
            "{missing_error:?}"
        );

        for signature in [
            String::new(),
            "00".to_owned(),
            "0".repeat(126),
            "0".repeat(130),
            "z".repeat(128),
            "0".repeat(128),
        ] {
            manifest.signature_ed25519 = Some(signature);
            let error = checker.verify_manifest(&manifest).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error:?}");
        }

        manifest.signature_ed25519 = None;
        let direct_error = verify_manifest_signature(&manifest, &public_key).unwrap_err();
        assert!(
            matches!(direct_error, HermesError::Security(_)),
            "{direct_error:?}"
        );
    }

    #[test]
    fn new_refuses_unsigned_manifest_by_default_without_key() {
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        );
        assert!(checker.require_signature());
        assert!(!checker.has_trusted_public_key());

        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let error = checker.verify_manifest(&manifest).unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message)
                    if message == "update signature verification required but no trusted Ed25519 public key configured"
            ),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn require_signature_without_key_fails_before_network_or_staging() {
        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), "http://192.0.2.10/release.json")
            .with_require_signature(true);
        let check_error = checker.check().await.unwrap_err();
        assert!(
            matches!(check_error, HermesError::Config(_)),
            "{check_error:?}"
        );

        let dir = tempdir().unwrap();
        let manifest = sample_manifest("https://releases.example.invalid/hermes-9.9.9");
        let stage_error = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap_err();
        assert!(
            matches!(stage_error, HermesError::Config(_)),
            "{stage_error:?}"
        );
        assert!(!dir.path().join("stage").exists());
    }

    #[tokio::test]
    async fn signed_manifest_passes_check_and_stage_update() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let sha256 = Redactor::sha256_hex(&artifact_bytes);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut manifest = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256,
            download_url: format!("{base}/artifact.bin"),
            notes: "Signed release".to_owned(),
            signature_ed25519: None,
        };
        sign_manifest(&mut manifest, &keypair);

        let release_manifest = manifest.clone();
        let route_artifact = artifact_bytes.clone();
        let app = Router::new()
            .route(
                "/release.json",
                get(move || {
                    let manifest = release_manifest.clone();
                    async move { Json(manifest) }
                }),
            )
            .route(
                "/artifact.bin",
                get(move || {
                    let artifact = route_artifact.clone();
                    async move { artifact }
                }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/release.json"))
            .with_allow_private(true)
            .with_trusted_public_key(public_key)
            .with_require_signature(false);

        let decision = checker.check().await.unwrap();
        assert!(matches!(&decision, UpdateDecision::Available { .. }));

        let (status, decision_with_status) = checker.check_with_signature_status().await.unwrap();
        assert_eq!(status, SignatureStatus::Verified);
        assert_eq!(decision_with_status, decision);
        assert_eq!(
            checker.verify_manifest(&manifest).unwrap(),
            SignatureStatus::Verified
        );

        let dir = tempdir().unwrap();
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected a staged update");
        };
        assert_eq!(staged.sha256, manifest.sha256);
        assert_eq!(std::fs::read(&staged.staged_path).unwrap(), artifact_bytes);
    }

    #[tokio::test]
    async fn tampered_manifests_fail_before_artifact_download() {
        let keypair = test_keypair();
        let public_key = public_key_bytes(&keypair);
        let artifact_bytes = b"hermes-release-binary-9.9.9".to_vec();
        let sha256 = Redactor::sha256_hex(&artifact_bytes);
        let downloads = Arc::new(AtomicUsize::new(0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let mut signed = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256,
            download_url: format!("{base}/artifact.bin"),
            notes: "Signed release".to_owned(),
            signature_ed25519: None,
        };
        sign_manifest(&mut signed, &keypair);

        let mut tampered_for_check = signed.clone();
        tampered_for_check.version = SemVer::new(9, 9, 8);
        let route_artifact = artifact_bytes;
        let route_downloads = Arc::clone(&downloads);
        let app = Router::new()
            .route(
                "/tampered.json",
                get(move || {
                    let manifest = tampered_for_check.clone();
                    async move { Json(manifest) }
                }),
            )
            .route(
                "/artifact.bin",
                get(move || {
                    let downloads = Arc::clone(&route_downloads);
                    let artifact = route_artifact.clone();
                    async move {
                        downloads.fetch_add(1, Ordering::SeqCst);
                        artifact
                    }
                }),
            );
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let checker = UpdateChecker::new(SemVer::new(1, 0, 0), format!("{base}/tampered.json"))
            .with_allow_private(true)
            .with_trusted_public_key(public_key)
            .with_require_signature(false);
        let check_error = checker.check().await.unwrap_err();
        assert!(
            matches!(check_error, HermesError::Security(_)),
            "{check_error:?}"
        );

        let dir = tempdir().unwrap();
        let mut version_tampered = signed.clone();
        version_tampered.version = SemVer::new(9, 9, 8);
        let version_error = checker
            .stage_update(&version_tampered, &dir.path().join("version"))
            .await
            .unwrap_err();
        assert!(
            matches!(version_error, HermesError::Security(_)),
            "{version_error:?}"
        );

        let mut url_tampered = signed.clone();
        url_tampered.download_url = format!("{base}/artifact.bin?tampered=1");
        let url_error = checker
            .stage_update(&url_tampered, &dir.path().join("url"))
            .await
            .unwrap_err();
        assert!(
            matches!(url_error, HermesError::Security(_)),
            "{url_error:?}"
        );

        let mut sha_tampered = signed.clone();
        sha_tampered.sha256 = "f".repeat(64);
        let sha_error = checker
            .stage_update(&sha_tampered, &dir.path().join("sha"))
            .await
            .unwrap_err();
        assert!(
            matches!(sha_error, HermesError::Security(_)),
            "{sha_error:?}"
        );

        let mut missing_signature = signed;
        missing_signature.signature_ed25519 = None;
        let missing_error = checker
            .stage_update(&missing_signature, &dir.path().join("missing"))
            .await
            .unwrap_err();
        assert!(
            matches!(missing_error, HermesError::Security(_)),
            "{missing_error:?}"
        );

        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!dir.path().join("version").exists());
        assert!(!dir.path().join("url").exists());
        assert!(!dir.path().join("sha").exists());
        assert!(!dir.path().join("missing").exists());
    }

    #[tokio::test]
    async fn unsigned_manifest_is_allowed_with_explicit_opt_out_without_configured_key() {
        let artifact_bytes = b"unsigned-release-binary-9.9.9".to_vec();
        let downloads = Arc::new(AtomicUsize::new(0));
        let base = serve_counting_artifact(Arc::clone(&downloads), artifact_bytes.clone()).await;
        let manifest = ReleaseManifest {
            version: SemVer::new(9, 9, 9),
            sha256: Redactor::sha256_hex(&artifact_bytes),
            download_url: format!("{base}/artifact.bin"),
            notes: "Unsigned release".to_owned(),
            signature_ed25519: None,
        };
        let checker = UpdateChecker::new(
            SemVer::new(1, 0, 0),
            "https://releases.example.invalid/release.json",
        )
        .with_allow_private(true)
        .with_require_signature(false);
        assert!(!checker.require_signature());
        assert_eq!(
            checker.verify_manifest(&manifest).unwrap(),
            SignatureStatus::Unsigned
        );

        let dir = tempdir().unwrap();
        let outcome = checker
            .stage_update(&manifest, &dir.path().join("stage"))
            .await
            .unwrap();
        let StageOutcome::Staged(staged) = outcome else {
            panic!("expected an unsigned staged update");
        };
        assert_eq!(std::fs::read(&staged.staged_path).unwrap(), artifact_bytes);
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
    }
}
