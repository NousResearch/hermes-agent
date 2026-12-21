//! Golden checks for the CLI parent/subcommand contract.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::ErrorKind;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "5ed9f859d02d6cf711a23576700905dc7d913ae4";
const FIXTURE_FAMILY: &str = "cli_commands_contract";
const FIXTURE_DERIVATION: &str =
    "Derived from upstream command-line parser parent and subcommand hierarchy.";

#[derive(Debug, Deserialize)]
struct Fixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    classification_legend: BTreeMap<String, String>,
    local_command_tree: BTreeMap<String, Vec<String>>,
    local_command_paths: Vec<Vec<String>>,
    upstream_command_paths: Vec<Vec<String>>,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    path: Vec<String>,
    classification: String,
}

fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    Box::new(std::io::Error::new(ErrorKind::InvalidData, message.into()))
}

fn load_fixture() -> Result<Fixture, Box<dyn Error>> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity/cli_commands_contract.json");
    let bytes = std::fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn check_metadata(fixture: &Fixture) {
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, FIXTURE_FAMILY);
    assert_eq!(fixture.derivation, FIXTURE_DERIVATION);
    assert_eq!(
        fixture.upstream_paths,
        vec![
            "hermes_cli/main.py".to_owned(),
            "hermes_cli/_parser.py".to_owned(),
            "hermes_cli/subcommands/_registry.py".to_owned(),
        ]
    );
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.classification_legend.len(), 4);
}

fn local_paths_from_tree(tree: &BTreeMap<String, Vec<String>>) -> BTreeSet<Vec<String>> {
    let mut paths = BTreeSet::new();
    paths.insert(Vec::new());
    for (parent, children) in tree {
        let parent_path: Vec<String> = if parent == "hermes" {
            Vec::new()
        } else {
            parent.split(' ').skip(1).map(str::to_owned).collect()
        };
        if !parent_path.is_empty() {
            paths.insert(parent_path.clone());
        }
        for child in children {
            let mut path = parent_path.clone();
            path.push(child.clone());
            paths.insert(path);
        }
    }
    paths
}

fn child_sets(paths: &BTreeSet<Vec<String>>) -> BTreeMap<Vec<String>, BTreeSet<String>> {
    let mut children: BTreeMap<Vec<String>, BTreeSet<String>> = BTreeMap::new();
    for path in paths {
        if let Some((name, parent)) = path.split_last() {
            children
                .entry(parent.to_vec())
                .or_default()
                .insert(name.clone());
        }
    }
    children
}

fn path_to_text(path: &[String]) -> String {
    if path.is_empty() {
        "hermes".to_owned()
    } else {
        format!("hermes {}", path.join(" "))
    }
}

fn classify(
    path: &[String],
    local_paths: &BTreeSet<Vec<String>>,
    upstream_paths: &BTreeSet<Vec<String>>,
    local_children: &BTreeMap<Vec<String>, BTreeSet<String>>,
    upstream_children: &BTreeMap<Vec<String>, BTreeSet<String>>,
) -> &'static str {
    let owned = path.to_vec();
    if !upstream_paths.contains(&owned) {
        return "local_only";
    }
    if !local_paths.contains(&owned) {
        return "omitted";
    }
    if owned.len() == 1 && owned[0] == "import" {
        return "diverged";
    }
    if local_children.get(&owned) == upstream_children.get(&owned) {
        "present"
    } else {
        "diverged"
    }
}

fn evaluate_case(
    case: &Case,
    local_paths: &BTreeSet<Vec<String>>,
    upstream_paths: &BTreeSet<Vec<String>>,
    local_children: &BTreeMap<Vec<String>, BTreeSet<String>>,
    upstream_children: &BTreeMap<Vec<String>, BTreeSet<String>>,
) -> Value {
    let observed = classify(
        &case.path,
        local_paths,
        upstream_paths,
        local_children,
        upstream_children,
    );
    assert_eq!(
        observed,
        case.classification,
        "classification mismatch for {}",
        path_to_text(&case.path)
    );
    if case.classification == "local_only" {
        assert!(!upstream_paths.contains(&case.path));
    } else {
        assert!(upstream_paths.contains(&case.path));
    }
    json!({
        "path": case.path,
        "classification": observed,
        "local": local_paths.contains(&case.path),
        "upstream": upstream_paths.contains(&case.path),
    })
}

#[test]
fn cli_commands_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture = load_fixture()?;
    check_metadata(&fixture);
    assert_eq!(crate::cli_command_tree(), fixture.local_command_tree);
    assert_ne!(fixture.local_command_tree.len(), 0);

    let local_paths = local_paths_from_tree(&fixture.local_command_tree);
    let fixture_local_paths: BTreeSet<Vec<String>> =
        fixture.local_command_paths.iter().cloned().collect();
    assert_eq!(local_paths, fixture_local_paths);
    assert_eq!(
        fixture.local_command_paths.len(),
        fixture_local_paths.len(),
        "local command paths must be unique"
    );

    let upstream_paths: BTreeSet<Vec<String>> =
        fixture.upstream_command_paths.iter().cloned().collect();
    assert_eq!(
        fixture.upstream_command_paths.len(),
        upstream_paths.len(),
        "upstream command paths must be unique"
    );
    assert_eq!(fixture.upstream_command_paths.len(), 543);

    let local_children = child_sets(&local_paths);
    let upstream_children = child_sets(&upstream_paths);

    let mut covered = BTreeSet::new();
    let mut names = BTreeSet::new();
    for case in &fixture.cases {
        assert!(
            names.insert(case.name.as_str()),
            "duplicate CLI command case name {}",
            case.name
        );
        covered.insert(case.path.clone());
        let first = evaluate_case(
            case,
            &local_paths,
            &upstream_paths,
            &local_children,
            &upstream_children,
        );
        let second = evaluate_case(
            case,
            &local_paths,
            &upstream_paths,
            &local_children,
            &upstream_children,
        );
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        assert_eq!(
            first_bytes, second_bytes,
            "CLI command case {} is not byte-stable",
            case.name
        );
    }

    let mut expected_coverage = local_paths.clone();
    expected_coverage.extend(upstream_paths);
    expected_coverage.remove(&Vec::new());
    assert_eq!(covered, expected_coverage);
    assert_eq!(fixture.cases.len(), expected_coverage.len());

    let mut present = 0;
    let mut diverged = 0;
    let mut omitted = 0;
    let mut local_only = 0;
    for case in &fixture.cases {
        match case.classification.as_str() {
            "present" => present += 1,
            "diverged" => diverged += 1,
            "omitted" => omitted += 1,
            "local_only" => local_only += 1,
            other => return Err(invalid(format!("unknown classification {other:?}"))),
        }
    }
    assert_eq!(
        present + diverged + omitted + local_only,
        fixture.cases.len()
    );
    assert!(present > 0);
    assert!(diverged > 0);
    assert!(omitted > 0);
    assert!(local_only > 0);
    Ok(())
}
