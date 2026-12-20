#![forbid(unsafe_code)]

//! Golden contract for Telegram outbound media classification and multipart framing.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_core::SecretScope;
use hermes_gateway::{
    MultipartField, TelegramMediaKind, classify_telegram_media_with_filename,
    encode_telegram_multipart_with_boundary, is_http_media_target,
    prepare_telegram_outbound_upload,
};
use hermes_security::OutboundSafetyPolicy;
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

const UPSTREAM_SHA: &str = "98bed1c3bc8191beb32c3b0373f823d86ed593e3";
const EXPECTED_CASE_COUNT: usize = 29;
const FILE_TOKEN: &str = "{{file}}";
const BOUNDARY_TOKEN: &str = "{{boundary}}";
const UPLOAD_LIMIT_BYTES: usize = 64 * 1024;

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
    input_hex: String,
    #[serde(default)]
    file_name: String,
    #[serde(default)]
    fields: Vec<FieldPair>,
    #[serde(default)]
    file_field: String,
    #[serde(default)]
    boundary: String,
    expected: Expected,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CaseKind {
    Classify,
    Multipart,
    MediaTarget,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldPair {
    name: String,
    value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    #[serde(default)]
    rejected: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    media_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content_type: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    parts: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    remote_target: Option<bool>,
}

impl Expected {
    fn meta(&self) -> Self {
        Self {
            parts: Vec::new(),
            ..self.clone()
        }
    }

    fn rejected() -> Self {
        Self {
            rejected: true,
            media_kind: None,
            mime_type: None,
            content_type: None,
            parts: Vec::new(),
            remote_target: None,
        }
    }
}

/// Evaluated contract outcome: the normalized expectation and the exact
/// multipart body the transport must emit for it.
type Evaluation = Result<(Expected, Option<Vec<u8>>), Box<dyn Error>>;

fn media_kind_name(kind: TelegramMediaKind) -> &'static str {
    match kind {
        TelegramMediaKind::Photo => "photo",
        TelegramMediaKind::Audio => "audio",
        TelegramMediaKind::Voice => "voice",
        TelegramMediaKind::Document => "document",
    }
}

fn decode_hex(raw: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if !raw.len().is_multiple_of(2) {
        return Err("hex input must have an even length".into());
    }
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    for index in (0..raw.len()).step_by(2) {
        let pair = raw
            .get(index..index.saturating_add(2))
            .ok_or("hex input is truncated")?;
        bytes.push(u8::from_str_radix(pair, 16)?);
    }
    Ok(bytes)
}

fn evaluate(
    case: &ContractCase,
    root: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
) -> Evaluation {
    let bytes = decode_hex(&case.input_hex)?;
    match case.kind {
        CaseKind::Classify => {
            let file_name = (!case.file_name.is_empty()).then_some(case.file_name.as_str());
            match classify_telegram_media_with_filename(&bytes, file_name) {
                Ok((kind, mime_type)) => Ok((
                    Expected {
                        rejected: false,
                        media_kind: Some(media_kind_name(kind).to_owned()),
                        mime_type: Some(mime_type.to_owned()),
                        content_type: None,
                        parts: Vec::new(),
                        remote_target: None,
                    },
                    None,
                )),
                Err(_) => Ok((Expected::rejected(), None)),
            }
        }
        CaseKind::MediaTarget => {
            let target = std::str::from_utf8(&bytes)?;
            Ok((
                Expected {
                    rejected: false,
                    media_kind: None,
                    mime_type: None,
                    content_type: None,
                    parts: Vec::new(),
                    remote_target: Some(is_http_media_target(target)),
                },
                None,
            ))
        }
        CaseKind::Multipart => {
            let path = root.join(&case.file_name);
            std::fs::write(&path, &bytes)?;
            let upload =
                prepare_telegram_outbound_upload(&path, policy, secrets, UPLOAD_LIMIT_BYTES)?;
            let fields: Vec<MultipartField> = case
                .fields
                .iter()
                .map(|field| MultipartField::new(field.name.as_str(), field.value.as_str()))
                .collect();
            match encode_telegram_multipart_with_boundary(
                &fields,
                &case.file_field,
                &upload,
                &case.boundary,
            ) {
                Ok(body) => Ok((
                    Expected {
                        rejected: false,
                        media_kind: Some(media_kind_name(upload.kind()).to_owned()),
                        mime_type: Some(upload.mime_type().to_owned()),
                        content_type: Some(body.content_type),
                        parts: Vec::new(),
                        remote_target: None,
                    },
                    Some(body.body),
                )),
                Err(_) => Ok((Expected::rejected(), None)),
            }
        }
    }
}

/// Rebuild one expected multipart body from its ordered parts.
fn expected_body(parts: &[String], boundary: &str, file: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        let expanded = part.replace(BOUNDARY_TOKEN, boundary);
        let mut segments = expanded.split(FILE_TOKEN);
        if let Some(first) = segments.next() {
            body.extend_from_slice(first.as_bytes());
        }
        for segment in segments {
            body.extend_from_slice(file);
            body.extend_from_slice(segment.as_bytes());
        }
    }
    body
}

#[test]
fn gateway_files_and_upload_transport_contract_matches_every_case_twice()
-> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_files_and_upload_transport_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.family,
        "gateway_files_and_upload_transport_contract"
    );
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), EXPECTED_CASE_COUNT);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let temporary_directory = TempDir::new()?;
    let workspace = temporary_directory.path().join("workspace");
    std::fs::create_dir_all(&workspace)?;
    let policy = OutboundSafetyPolicy::new([workspace.clone()], [workspace.join(".hermes")]);
    let secrets = SecretScope::in_memory();

    for case in &fixture.cases {
        let name = case.name.as_str();
        let (first, first_body) = evaluate(case, &workspace, &policy, &secrets)?;
        let (second, second_body) = evaluate(case, &workspace, &policy, &secrets)?;

        assert_eq!(first, case.expected.meta(), "{name} expected metadata");
        assert_eq!(first, second, "{name} repeated metadata");
        assert_eq!(
            serde_json::to_vec(&first)?,
            serde_json::to_vec(&second)?,
            "{name} byte-identical metadata"
        );

        if case.expected.parts.is_empty() {
            assert_eq!(first_body, None, "{name} must not encode a body");
            assert_eq!(second_body, None, "{name} must not encode a body");
            continue;
        }
        let file = decode_hex(&case.input_hex)?;
        let expected = expected_body(&case.expected.parts, &case.boundary, &file);
        let first_body = first_body.ok_or("multipart case produced no body")?;
        assert_eq!(first_body, expected, "{name} expected body");
        assert_eq!(first_body, second_body.unwrap_or_default(), "{name} body");
        assert_eq!(
            first_body,
            expected_body(&case.expected.parts, &case.boundary, &file),
            "{name} byte-identical body"
        );
    }
    Ok(())
}
