#![forbid(unsafe_code)]

//! Golden media-endpoint URL gate and audio magic-byte sniffing checks.
//!
//! `validate_media_endpoint` is the synchronous shape and literal-address gate,
//! so these cases perform no DNS resolution and no network I/O.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_core::HermesError;
use hermes_media::audio::sniff_audio_format;
use hermes_media::validate_media_endpoint;
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "45b4acabd014fb2f57db0a4d14857d809522617e";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    input: Probe,
    expected: Vec<Outcome>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Probe {
    ValidateMediaEndpoint {
        urls: Vec<String>,
        allow_loopback: bool,
    },
    SniffAudioFormat {
        headers_hex: Vec<String>,
    },
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    accepted: bool,
    value: Option<String>,
}

fn evaluate(case: &ContractCase) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let name = case.name.as_str();
    match &case.input {
        Probe::ValidateMediaEndpoint {
            urls,
            allow_loopback,
        } => {
            assert_eq!(
                case.expected.len(),
                urls.len(),
                "{name} endpoint outcome count"
            );
            Ok(urls
                .iter()
                .map(|raw| endpoint_outcome(raw, *allow_loopback))
                .collect())
        }
        Probe::SniffAudioFormat { headers_hex } => {
            assert_eq!(
                case.expected.len(),
                headers_hex.len(),
                "{name} sniff outcome count"
            );
            let mut outcomes = Vec::with_capacity(headers_hex.len());
            for header in headers_hex {
                let bytes = decode_hex(header)?;
                outcomes.push(sniff_outcome(&bytes));
            }
            Ok(outcomes)
        }
    }
}

fn endpoint_outcome(raw: &str, allow_loopback: bool) -> Outcome {
    match validate_media_endpoint(raw, allow_loopback) {
        Ok(url) => Outcome {
            accepted: true,
            value: Some(url.as_str().to_owned()),
        },
        Err(error) => Outcome {
            accepted: false,
            value: Some(error_class(&error).to_owned()),
        },
    }
}

fn sniff_outcome(bytes: &[u8]) -> Outcome {
    match sniff_audio_format(bytes) {
        Some(detected) => Outcome {
            accepted: true,
            value: Some(detected.as_str().to_owned()),
        },
        None => Outcome {
            accepted: false,
            value: None,
        },
    }
}

fn error_class(error: &HermesError) -> &'static str {
    match error {
        HermesError::Security(_) => "security",
        HermesError::Validation(_) => "validation",
        _ => "other",
    }
}

fn decode_hex(header: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if !header.len().is_multiple_of(2) {
        return Err(format!("hex header {header:?} has an odd number of digits").into());
    }
    let mut bytes = Vec::with_capacity(header.len() / 2);
    for &[high, low] in header.as_bytes().as_chunks::<2>().0 {
        bytes.push(hex_nibble(high)? * 16 + hex_nibble(low)?);
    }
    Ok(bytes)
}

fn hex_nibble(digit: u8) -> Result<u8, Box<dyn Error>> {
    match digit {
        b'0'..=b'9' => Ok(digit - b'0'),
        b'a'..=b'f' => Ok(digit - b'a' + 10),
        b'A'..=b'F' => Ok(digit - b'A' + 10),
        _ => Err(format!("byte {digit:#04x} is not a hexadecimal digit").into()),
    }
}

#[test]
fn media_endpoint_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/media_endpoint_contract.json"
    ))?;
    assert_eq!(fixture.family, "media_endpoint_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 14);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        assert!(!case.expected.is_empty(), "{name} has expected outcomes");
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected outcomes");
    }
    Ok(())
}
