#![forbid(unsafe_code)]

//! Golden cron schedule translation, parsing, and next-occurrence checks.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_cron::{CronExpr, parse_schedule_input};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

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
    base_utc: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    input: String,
    accepted: bool,
    canonical_expr: Option<String>,
    next_utc: Option<String>,
}

#[derive(Debug, Serialize)]
struct Evaluation {
    accepted: bool,
    canonical_expr: Option<String>,
    next_utc: Option<String>,
}

fn evaluate(input: &str, base_utc: OffsetDateTime) -> Result<Evaluation, Box<dyn Error>> {
    match parse_schedule_input(input) {
        Ok(canonical_expr) => {
            let expression = CronExpr::parse(&canonical_expr)?;
            let next_utc = expression
                .next_after(base_utc)
                .map(|next| next.format(&Rfc3339))
                .transpose()?;
            Ok(Evaluation {
                accepted: true,
                canonical_expr: Some(canonical_expr),
                next_utc,
            })
        }
        Err(_) => Ok(Evaluation {
            accepted: false,
            canonical_expr: None,
            next_utc: None,
        }),
    }
}

#[test]
fn cron_schedule_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/cron_schedule_contract.json"
    ))?;
    assert_eq!(fixture.family, "cron_schedule_contract");
    assert_eq!(
        fixture.upstream_sha,
        "6f415df206dd20882f5a15e69e6466a049460d7b"
    );
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.base_utc, "2026-01-15T12:00:00Z");
    assert_eq!(fixture.cases.len(), 14);
    assert_ne!(fixture.cases.len(), 0);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let base_utc = OffsetDateTime::parse(&fixture.base_utc, &Rfc3339)?;
    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(&case.input, base_utc)?;
        let second = evaluate(&case.input, base_utc)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected = Evaluation {
            accepted: case.accepted,
            canonical_expr: case.canonical_expr.clone(),
            next_utc: case.next_utc.clone(),
        };
        let expected_bytes = serde_json::to_vec(&expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first.accepted, case.accepted, "{name} accepted");
        assert_eq!(
            first.canonical_expr.as_deref(),
            case.canonical_expr.as_deref(),
            "{name} canonical expression"
        );
        assert_eq!(
            first.next_utc.as_deref(),
            case.next_utc.as_deref(),
            "{name} next UTC occurrence"
        );
    }
    Ok(())
}
