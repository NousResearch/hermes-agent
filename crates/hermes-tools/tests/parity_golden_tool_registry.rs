#![forbid(unsafe_code)]

//! Golden checks for canonical tool aliases, toolset name normalization, and
//! upstream toolset selection.

use std::collections::BTreeSet;
use std::error::Error;
use std::sync::Arc;

use hermes_core::ToolsetsConfig;
use hermes_tools::{
    Tool, ToolContext, ToolRegistry, ToolResult, canonical_tool_name, canonical_toolset_name,
    is_tool_alias, unmatched_toolset_names, upstream_toolset_members,
};
use serde::{Deserialize, Serialize};

const UPSTREAM_SHA: &str = "37ed0a66f956e69c7d05689d7cdaa23feedd1cee";
const UPSTREAM_PATHS: &[&str] = &[
    "tools/toolsets.py",
    "tools/browser_cdp_tool.py",
    "tools/browser_dialog_tool.py",
];

const UPSTREAM_SELECTION_CASES: &[(&str, &[&str])] = &[
    ("cronjob", &["cronjob"]),
    ("todo", &["todo"]),
    ("clarify", &["clarify"]),
    ("tts", &["speak"]),
    ("image_gen", &["image_generation"]),
    ("vision", &["vision_analyze"]),
    ("video_gen", &["video_generation"]),
    ("session_search", &["session_search"]),
    ("search", &["web_search"]),
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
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
    mode: Mode,
    input: String,
    expected: Expected,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    ToolAlias,
    ToolsetName,
    UpstreamToolset,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    canonical: String,
    is_alias: Option<bool>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolsetMembers {
    tools: Vec<String>,
}

#[derive(Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(untagged)]
enum Expected {
    Evaluation(Evaluation),
    ToolsetMembers(ToolsetMembers),
}

fn owned_names(names: &[&str]) -> Vec<String> {
    names.iter().copied().map(str::to_owned).collect()
}

fn evaluate(case: &ContractCase) -> Expected {
    match case.mode {
        Mode::ToolAlias => Expected::Evaluation(Evaluation {
            canonical: canonical_tool_name(case.input.as_str()).to_owned(),
            is_alias: Some(is_tool_alias(case.input.as_str())),
        }),
        Mode::ToolsetName => Expected::Evaluation(Evaluation {
            canonical: canonical_toolset_name(case.input.as_str()),
            is_alias: None,
        }),
        Mode::UpstreamToolset => Expected::ToolsetMembers(ToolsetMembers {
            tools: upstream_toolset_members(case.input.as_str()).map_or_else(Vec::new, owned_names),
        }),
    }
}

#[test]
fn tool_registry_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/tool_registry_contract.json"
    ))?;
    assert_eq!(fixture.family, "tool_registry_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.upstream_paths, owned_names(UPSTREAM_PATHS));
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 24);
    assert_ne!(fixture.cases.len(), 0);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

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
            Mode::ToolAlias => {
                let Expected::Evaluation(evaluation) = &first else {
                    panic!("{name} expected an alias evaluation");
                };
                assert_eq!(
                    evaluation.canonical,
                    canonical_tool_name(case.input.as_str()),
                    "{name} canonical tool name"
                );
                assert_eq!(
                    evaluation.is_alias,
                    Some(is_tool_alias(case.input.as_str())),
                    "{name} alias detection"
                );
            }
            Mode::ToolsetName => {
                let Expected::Evaluation(evaluation) = &first else {
                    panic!("{name} expected a toolset name evaluation");
                };
                assert_eq!(
                    evaluation.canonical,
                    canonical_toolset_name(case.input.as_str()),
                    "{name} canonical toolset name"
                );
                assert_eq!(
                    evaluation.is_alias, None,
                    "{name} toolset alias flag absent"
                );
            }
            Mode::UpstreamToolset => {
                let Some(members) = upstream_toolset_members(case.input.as_str()) else {
                    panic!("{name} names an unknown upstream toolset");
                };
                assert_eq!(
                    first,
                    Expected::ToolsetMembers(ToolsetMembers {
                        tools: owned_names(members),
                    }),
                    "{name} upstream toolset members"
                );
            }
        }
    }
    Ok(())
}

struct ProbeTool {
    name: &'static str,
    description: &'static str,
    toolset: &'static str,
}

#[async_trait::async_trait]
impl Tool for ProbeTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        self.description
    }

    fn toolset(&self) -> &str {
        self.toolset
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> hermes_core::HermesResult<ToolResult> {
        Ok(ToolResult::ok("ok"))
    }
}

fn selection_registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    for (name, toolset) in [
        ("browser", "browser"),
        ("browser_dialog", "browser-cdp"),
        ("browser_exec", "browser"),
        ("browser_vault", "browser"),
        ("clarify", "core"),
        ("code_execution", "code_execution"),
        ("computer_use", "computer_use"),
        ("cronjob", "cron"),
        ("delegate_task", "delegation"),
        ("image_generation", "media"),
        ("memory", "memory"),
        ("patch_file", "filesystem"),
        ("process_manage", "terminal"),
        ("read_file", "filesystem"),
        ("search_files", "filesystem"),
        ("session_search", "memory"),
        ("skill_view", "skills"),
        ("skills", "skills"),
        ("speak", "speech"),
        ("terminal", "terminal"),
        ("todo", "planning"),
        ("transcribe", "speech"),
        ("video_generation", "media"),
        ("vision_analyze", "vision"),
        ("web_fetch", "web"),
        ("web_search", "web"),
        ("write_file", "filesystem"),
    ] {
        registry.register(Arc::new(ProbeTool {
            name,
            description: "Toolset selection probe.",
            toolset,
        }));
    }
    registry
}

#[test]
fn upstream_toolset_name_enables_only_its_members() {
    let registry = selection_registry();
    for &(configured, expected) in UPSTREAM_SELECTION_CASES {
        let cfg = ToolsetsConfig {
            enabled: vec![configured.to_owned()],
            disabled: Vec::new(),
        };
        let expected_names = owned_names(expected);
        assert_eq!(
            registry.filtered(&cfg).names(),
            expected_names,
            "{configured} enables only its members"
        );
    }
}

#[test]
fn upstream_toolset_name_in_disabled_list_disables_only_its_members() {
    let registry = selection_registry();
    let all_names = registry.names();
    for &(configured, members) in UPSTREAM_SELECTION_CASES {
        let cfg = ToolsetsConfig {
            enabled: Vec::new(),
            disabled: vec![configured.to_owned()],
        };
        let expected: Vec<String> = all_names
            .iter()
            .filter(|name| !members.contains(&name.as_str()))
            .cloned()
            .collect();
        assert_eq!(
            registry.filtered(&cfg).names(),
            expected,
            "{configured} disables only its members"
        );
    }
}

#[test]
fn browser_cdp_enables_only_browser_and_dialog() {
    let Some(browser_cdp_members) = upstream_toolset_members("browser-cdp") else {
        panic!("browser-cdp members are required");
    };
    assert_eq!(browser_cdp_members, &["browser_cdp", "browser_dialog"]);
    let registry = selection_registry();
    let cfg = ToolsetsConfig {
        enabled: vec!["browser-cdp".to_owned()],
        disabled: Vec::new(),
    };
    assert_eq!(
        registry.filtered(&cfg).names(),
        vec!["browser".to_owned(), "browser_dialog".to_owned()]
    );

    let cfg = ToolsetsConfig {
        enabled: Vec::new(),
        disabled: vec!["browser".to_owned()],
    };
    let names = registry.filtered(&cfg).names();
    for absent in ["browser", "browser_dialog", "browser_exec"] {
        assert!(
            !names.iter().any(|name| name == absent),
            "'{absent}' survived disabled browser toolset: {names:?}"
        );
    }
    assert!(names.iter().any(|name| name == "clarify"));
}

#[test]
fn unknown_toolset_name_is_reported() {
    let registry = selection_registry();
    let cfg = ToolsetsConfig {
        enabled: vec![
            "clarify".to_owned(),
            "missing_one".to_owned(),
            "MISSING_ONE".to_owned(),
            "missing_two".to_owned(),
        ],
        disabled: vec!["missing_two".to_owned(), "also_missing".to_owned()],
    };
    let expected = vec![
        "also_missing".to_owned(),
        "missing_one".to_owned(),
        "missing_two".to_owned(),
    ];
    assert_eq!(registry.unmatched_toolset_names(&cfg), expected);
    assert_eq!(unmatched_toolset_names(&registry, &cfg), expected);
}
