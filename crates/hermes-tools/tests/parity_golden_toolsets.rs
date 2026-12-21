#![forbid(unsafe_code)]

//! Golden checks for upstream toolset membership, composites, and aliases.

use std::collections::BTreeSet;
use std::error::Error;

use hermes_tools::{
    canonical_toolset_name, is_known_toolset, known_toolsets, resolve_toolset_members,
};
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "5ed9f859d02d6cf711a23576700905dc7d913ae4";
const UPSTREAM_PATHS: &[&str] = &["tools/toolsets.py"];
const DERIVATION: &str = "Derived from upstream capability group definitions, composite expansions, and alias normalization rules.";
const FAMILY: &str = "toolsets_membership_contract";
const CASE_COUNT: usize = 82;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    mode: Mode,
    input: String,
    expected: Expected,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    ResolveToolset,
    CanonicalToolset,
    KnownToolsets,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct ResolveEvaluation {
    known: bool,
    members: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct CanonicalEvaluation {
    canonical: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct KnownEvaluation {
    names: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum Expected {
    Resolve(ResolveEvaluation),
    Canonical(CanonicalEvaluation),
    Known(KnownEvaluation),
}

fn evaluate(case: &ContractCase) -> Expected {
    match case.mode {
        Mode::ResolveToolset => {
            let (known, members) = resolve_toolset_members(&case.input)
                .map_or((false, Vec::new()), |members| (true, members));
            Expected::Resolve(ResolveEvaluation { known, members })
        }
        Mode::CanonicalToolset => Expected::Canonical(CanonicalEvaluation {
            canonical: canonical_toolset_name(&case.input),
        }),
        Mode::KnownToolsets => Expected::Known(KnownEvaluation {
            names: known_toolsets().into_iter().map(str::to_owned).collect(),
        }),
    }
}

fn sorted_known_toolsets() -> Vec<String> {
    known_toolsets().into_iter().map(str::to_owned).collect()
}

#[test]
fn toolsets_membership_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/toolsets_membership_contract.json"
    ))?;

    assert_eq!(fixture.family, FAMILY);
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.upstream_paths,
        UPSTREAM_PATHS
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>()
    );
    assert_eq!(fixture.derivation, DERIVATION);
    assert_ne!(fixture.description, "");
    assert_eq!(fixture.description.trim(), fixture.description);
    assert_eq!(fixture.cases.len(), CASE_COUNT);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let resolve_inputs: BTreeSet<String> = fixture
        .cases
        .iter()
        .filter(|case| case.mode == Mode::ResolveToolset)
        .map(|case| case.input.trim().to_ascii_lowercase())
        .collect();
    for toolset in known_toolsets() {
        assert!(
            resolve_inputs.contains(toolset),
            "fixture must resolve upstream toolset '{toolset}'"
        );
    }

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case);
        let second = evaluate(case);
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;

        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected evaluation");

        match case.mode {
            Mode::ResolveToolset => {
                let Expected::Resolve(evaluation) = first else {
                    panic!("{name} expected a resolve evaluation");
                };
                let resolved = resolve_toolset_members(&case.input);
                let resolved_known = resolved.is_some();
                let resolved_members = resolved.unwrap_or_default();
                assert_eq!(evaluation.known, resolved_known, "{name} known flag");
                assert_eq!(
                    evaluation.members, resolved_members,
                    "{name} resolved members"
                );
                assert_eq!(
                    evaluation.known,
                    is_known_toolset(&case.input),
                    "{name} known helper"
                );
            }
            Mode::CanonicalToolset => {
                let Expected::Canonical(evaluation) = first else {
                    panic!("{name} expected a canonical evaluation");
                };
                assert_eq!(
                    evaluation.canonical,
                    canonical_toolset_name(&case.input),
                    "{name} canonical toolset name"
                );
            }
            Mode::KnownToolsets => {
                let Expected::Known(evaluation) = first else {
                    panic!("{name} expected a known-toolsets evaluation");
                };
                assert_eq!(
                    evaluation.names,
                    sorted_known_toolsets(),
                    "{name} known toolsets"
                );
            }
        }
    }

    Ok(())
}
