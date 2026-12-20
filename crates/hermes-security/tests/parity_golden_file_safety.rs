#![forbid(unsafe_code)]

//! Golden fail-closed file-safety and outbound upload-scanning checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::{Path, PathBuf};

use hermes_core::SecretScope;
use hermes_security::{
    OutboundPathDenial, OutboundSafetyPolicy, OutboundUploadScanner, UploadScanOutcome,
    is_blocked_device_path, is_project_env_basename, is_pseudo_filesystem_write_path,
};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

const UPSTREAM_SHA: &str = "98bed1c3bc8191beb32c3b0373f823d86ed593e3";
const EXPECTED_CASE_COUNT: usize = 67;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    kind: CaseKind,
    #[serde(default)]
    base: CaseBase,
    #[serde(default)]
    path: String,
    #[serde(default)]
    input: Vec<InputSegment>,
    #[serde(default)]
    max_bytes: Option<usize>,
    expected: Expected,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CaseKind {
    BlockedDevicePath,
    PseudoFilesystemWrite,
    ProjectEnvBasename,
    ReadPath,
    WritePath,
    ScanBytes,
    ScanFile,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CaseBase {
    #[default]
    Raw,
    Workspace,
    Home,
    Active,
    Root,
    Sibling,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum InputSegment {
    Text { text: String },
    Bytes { bytes: Vec<u8> },
    Scoped,
    ShortScoped,
    SyntheticPem,
    SyntheticPgpPem,
    SyntheticWhitespacePem,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    allowed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    denial: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    outcome: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    size_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    limit_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}

impl Expected {
    fn allowed() -> Self {
        Self {
            allowed: true,
            denial: None,
            outcome: None,
            rule: None,
            size_bytes: None,
            limit_bytes: None,
            sha256: None,
        }
    }

    fn denied(denial: Option<String>) -> Self {
        Self {
            allowed: false,
            denial,
            outcome: None,
            rule: None,
            size_bytes: None,
            limit_bytes: None,
            sha256: None,
        }
    }
}

struct CaseRoots {
    workspace: PathBuf,
    home: PathBuf,
    active: PathBuf,
    root_profile: PathBuf,
    sibling: PathBuf,
}

fn case_path(case: &ContractCase, roots: &CaseRoots) -> PathBuf {
    match case.base {
        CaseBase::Raw => PathBuf::from(case.path.as_str()),
        CaseBase::Workspace => roots.workspace.join(&case.path),
        CaseBase::Home => roots.home.join(&case.path),
        CaseBase::Active => roots.active.join(&case.path),
        CaseBase::Root => roots.root_profile.join(&case.path),
        CaseBase::Sibling => roots.sibling.join(&case.path),
    }
}

fn scoped_marker() -> String {
    ["synth", "etic", "upload", "value", "42"].join("-")
}

fn short_scoped_marker() -> String {
    ["98", "76"].concat()
}

fn synthetic_pgp_pem() -> String {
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

fn synthetic_whitespace_pem() -> String {
    ["-----BEGIN", "  ", "PRIVATE", "\t", "KEY", "-----", "\n"].concat()
}

fn synthetic_pem() -> String {
    [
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
    .concat()
}

fn build_input(case: &ContractCase, scoped_marker: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    for segment in &case.input {
        match segment {
            InputSegment::Text { text } => bytes.extend_from_slice(text.as_bytes()),
            InputSegment::Bytes { bytes: raw } => bytes.extend_from_slice(raw),
            InputSegment::Scoped => bytes.extend_from_slice(scoped_marker.as_bytes()),
            InputSegment::ShortScoped => {
                bytes.extend_from_slice(short_scoped_marker().as_bytes());
            }
            InputSegment::SyntheticPem => bytes.extend_from_slice(synthetic_pem().as_bytes()),
            InputSegment::SyntheticPgpPem => {
                bytes.extend_from_slice(synthetic_pgp_pem().as_bytes());
            }
            InputSegment::SyntheticWhitespacePem => {
                bytes.extend_from_slice(synthetic_whitespace_pem().as_bytes());
            }
        }
    }
    bytes
}

fn materialize_case(
    case: &ContractCase,
    roots: &CaseRoots,
    scoped_marker: &str,
) -> Result<(), Box<dyn Error>> {
    if matches!(case.base, CaseBase::Raw)
        || !matches!(
            case.kind,
            CaseKind::ReadPath | CaseKind::WritePath | CaseKind::ScanFile
        )
    {
        return Ok(());
    }
    let target = case_path(case, roots);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(target, build_input(case, scoped_marker))?;
    Ok(())
}

fn scanner_for<'a>(
    case: &ContractCase,
    policy: &'a OutboundSafetyPolicy,
    scope: &'a SecretScope,
) -> Result<OutboundUploadScanner<'a>, Box<dyn Error>> {
    match case.max_bytes {
        Some(max_bytes) => OutboundUploadScanner::with_max_bytes(policy, Some(scope), max_bytes)
            .map_err(|error| std::io::Error::other(error.to_string()).into()),
        None => Ok(OutboundUploadScanner::new(policy, Some(scope))),
    }
}

fn denial_name(denial: OutboundPathDenial) -> &'static str {
    match denial {
        OutboundPathDenial::InvalidPath => "InvalidPath",
        OutboundPathDenial::BroadRoot => "BroadRoot",
        OutboundPathDenial::HomeCredentialDir => "HomeCredentialDir",
        OutboundPathDenial::CredentialFileName => "CredentialFileName",
        OutboundPathDenial::HermesCredentialStore => "HermesCredentialStore",
        OutboundPathDenial::BlockedDevicePath => "BlockedDevicePath",
        OutboundPathDenial::PseudoFilesystemWrite => "PseudoFilesystemWrite",
        OutboundPathDenial::NotRegularFile => "NotRegularFile",
        OutboundPathDenial::IoError => "IoError",
    }
}

fn evaluate_case(
    case: &ContractCase,
    roots: &CaseRoots,
    policy: &OutboundSafetyPolicy,
    scope: &SecretScope,
    scoped_marker: &str,
) -> Result<Expected, Box<dyn Error>> {
    let path = case_path(case, roots);
    match case.kind {
        CaseKind::BlockedDevicePath => {
            let matched = is_blocked_device_path(Path::new(&case.path));
            Ok(if matched {
                Expected::denied(None)
            } else {
                Expected::allowed()
            })
        }
        CaseKind::PseudoFilesystemWrite => {
            let matched = is_pseudo_filesystem_write_path(Path::new(&case.path));
            Ok(if matched {
                Expected::denied(None)
            } else {
                Expected::allowed()
            })
        }
        CaseKind::ProjectEnvBasename => {
            let matched = is_project_env_basename(&case.path);
            Ok(if matched {
                Expected::denied(None)
            } else {
                Expected::allowed()
            })
        }
        CaseKind::ReadPath => match policy.check_read_path(&path) {
            Ok(_) => Ok(Expected::allowed()),
            Err(denial) => Ok(Expected::denied(Some(denial_name(denial).to_owned()))),
        },
        CaseKind::WritePath => match policy.check_write_path(&path) {
            Ok(_) => Ok(Expected::allowed()),
            Err(denial) => Ok(Expected::denied(Some(denial_name(denial).to_owned()))),
        },
        CaseKind::ScanBytes => {
            let scanner = scanner_for(case, policy, scope)?;
            let bytes = build_input(case, scoped_marker);
            match scanner.scan_bytes(&bytes) {
                Ok(()) => Ok(Expected {
                    allowed: true,
                    outcome: Some("Clean".to_owned()),
                    ..Expected::allowed()
                }),
                Err(rule) => Ok(Expected {
                    allowed: false,
                    outcome: Some(scan_error_outcome(rule).to_owned()),
                    rule: Some(rule.to_owned()),
                    ..Expected::allowed()
                }),
            }
        }
        CaseKind::ScanFile => {
            let scanner = scanner_for(case, policy, scope)?;
            match scanner.scan_file(&path) {
                UploadScanOutcome::Clean {
                    size_bytes, sha256, ..
                } => Ok(Expected {
                    allowed: true,
                    outcome: Some("Clean".to_owned()),
                    size_bytes: Some(size_bytes),
                    sha256: Some(sha256),
                    ..Expected::allowed()
                }),
                UploadScanOutcome::BlockedPath(denial) => Ok(Expected {
                    allowed: false,
                    outcome: Some("BlockedPath".to_owned()),
                    denial: Some(denial_name(denial).to_owned()),
                    ..Expected::allowed()
                }),
                UploadScanOutcome::BlockedSecretContent { rule } => Ok(Expected {
                    allowed: false,
                    outcome: Some("BlockedSecretContent".to_owned()),
                    rule: Some(rule.to_owned()),
                    ..Expected::allowed()
                }),
                UploadScanOutcome::FileTooLarge { max_bytes } => Ok(Expected {
                    allowed: false,
                    outcome: Some("FileTooLarge".to_owned()),
                    limit_bytes: Some(max_bytes),
                    ..Expected::allowed()
                }),
            }
        }
    }
}

fn scan_error_outcome(rule: &str) -> &'static str {
    if rule == "payload_too_large" {
        "PayloadTooLarge"
    } else {
        "BlockedSecretContent"
    }
}

fn platform_expected(case: &ContractCase, expected: Expected) -> Expected {
    #[cfg(not(unix))]
    {
        if matches!(case.kind, CaseKind::ScanFile)
            && matches!(
                expected.outcome.as_deref(),
                Some("Clean" | "BlockedSecretContent" | "FileTooLarge")
            )
        {
            return Expected {
                allowed: false,
                denial: Some("IoError".to_owned()),
                outcome: Some("BlockedPath".to_owned()),
                rule: None,
                size_bytes: None,
                limit_bytes: None,
                sha256: None,
            };
        }
    }
    let _ = case;
    expected
}

#[test]
fn file_safety_and_upload_scan_contract_matches_every_golden_case_twice()
-> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/file_safety_and_upload_scan_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "file_safety_and_upload_scan_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), EXPECTED_CASE_COUNT);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let temporary_directory = TempDir::new()?;
    let base = temporary_directory.path();
    let roots = CaseRoots {
        workspace: base.join("workspace"),
        home: base.join("home"),
        active: base.join("profiles/active"),
        root_profile: base.join("profiles/root"),
        sibling: base.join("profiles/sibling"),
    };
    for directory in [
        &roots.workspace,
        &roots.home,
        &roots.active,
        &roots.root_profile,
        &roots.sibling,
    ] {
        std::fs::create_dir_all(directory)?;
    }

    let policy = OutboundSafetyPolicy::new(
        [roots.home.clone()],
        [
            roots.active.clone(),
            roots.root_profile.clone(),
            roots.sibling.clone(),
        ],
    );
    let mut scope = SecretScope::in_memory();
    let scoped_marker = scoped_marker();
    scope
        .set("SCANNED_VALUE", scoped_marker.clone())
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    scope
        .set("SHORT_SCANNED_VALUE", short_scoped_marker())
        .map_err(|error| std::io::Error::other(error.to_string()))?;

    for case in &fixture.cases {
        let name = case.name.as_str();
        materialize_case(case, &roots, &scoped_marker)?;
        let first = evaluate_case(case, &roots, &policy, &scope, &scoped_marker)?;
        let second = evaluate_case(case, &roots, &policy, &scope, &scoped_marker)?;
        let expected = platform_expected(case, case.expected.clone());
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected output");
        assert_eq!(first, expected, "{name} expected value");
    }
    Ok(())
}
