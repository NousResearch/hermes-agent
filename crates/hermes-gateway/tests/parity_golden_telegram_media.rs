#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden Telegram file-path validation and inbound media extraction checks.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_gateway::telegram_media::{
    TelegramInboundMediaKind, TelegramInboundMediaRef, extract_telegram_media_refs,
    validate_telegram_file_path,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const UPSTREAM_SHA: &str = "2c772fda02709747d85929a7cde7559b9e8b3d20";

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
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractCase {
    ValidateTelegramFilePath {
        name: String,
        input: String,
        #[serde(default)]
        input_codepoint: Option<u32>,
        expected: Value,
    },
    ExtractTelegramMediaRefs {
        name: String,
        input: Value,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        match self {
            Self::ValidateTelegramFilePath { name, expected, .. }
            | Self::ExtractTelegramMediaRefs { name, expected, .. } => (name, expected),
        }
    }
}

#[derive(Serialize)]
struct MediaRefOutput<'a> {
    kind: &'static str,
    file_id: &'a str,
    file_unique_id: Option<&'a str>,
    file_name: Option<&'a str>,
    mime_type: Option<&'a str>,
    file_size: Option<u64>,
    duration_secs: Option<u64>,
}

impl<'a> From<&'a TelegramInboundMediaRef> for MediaRefOutput<'a> {
    fn from(media_ref: &'a TelegramInboundMediaRef) -> Self {
        let kind = match media_ref.kind {
            TelegramInboundMediaKind::Voice => "voice",
            TelegramInboundMediaKind::Audio => "audio",
            TelegramInboundMediaKind::Photo => "photo",
            TelegramInboundMediaKind::Document => "document",
            TelegramInboundMediaKind::Video => "video",
            TelegramInboundMediaKind::Animation => "animation",
            TelegramInboundMediaKind::Sticker => "sticker",
        };
        Self {
            kind,
            file_id: &media_ref.file_id,
            file_unique_id: media_ref.file_unique_id.as_deref(),
            file_name: media_ref.file_name.as_deref(),
            mime_type: media_ref.mime_type.as_deref(),
            file_size: media_ref.file_size,
            duration_secs: media_ref.duration_secs,
        }
    }
}

fn evaluate(case: &ContractCase) -> Value {
    match case {
        ContractCase::ValidateTelegramFilePath {
            input,
            input_codepoint,
            ..
        } => {
            let mut input = input.clone();
            if let Some(codepoint) = input_codepoint {
                let replacement = char::from_u32(*codepoint).unwrap().to_string();
                input = input.replace("{codepoint}", &replacement);
            }
            match validate_telegram_file_path(&input) {
                Ok(path) => Value::String(path.to_owned()),
                Err(error) => Value::String(error.to_owned()),
            }
        }
        ContractCase::ExtractTelegramMediaRefs { input, .. } => {
            let media_refs = extract_telegram_media_refs(input);
            let output: Vec<MediaRefOutput<'_>> =
                media_refs.iter().map(MediaRefOutput::from).collect();
            serde_json::to_value(output).unwrap()
        }
    }
}

#[test]
fn telegram_media_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/telegram_media_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "telegram_media_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 17);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
