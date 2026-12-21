#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden prompt-caching breakpoint placement checks.

use std::collections::BTreeSet;

use hermes_providers::prompt_caching::{
    CacheControlOptions, MAX_CACHE_BREAKPOINTS, build_prompt_cache_plan, count_cache_markers,
    is_one_shot_request, normalize_cache_ttl,
};
use serde::Deserialize;
use serde_json::Value;

const UPSTREAM_SHA: &str = "5ed9f859d02d6cf711a23576700905dc7d913ae4";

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
    cases: Vec<PlanCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanCase {
    name: String,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    options: CaseOptions,
    #[serde(default)]
    expected_one_shot: Option<bool>,
    expected: ExpectedPlan,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
struct CaseOptions {
    #[serde(default)]
    cache_ttl: Option<String>,
    #[serde(default)]
    native_anthropic: bool,
    #[serde(default)]
    static_system_prefix: Option<String>,
    #[serde(default = "default_true")]
    tool_part_markers: bool,
    #[serde(default)]
    direct_native_tool_cache: bool,
    #[serde(default = "default_true")]
    enabled: bool,
}

impl Default for CaseOptions {
    fn default() -> Self {
        Self {
            cache_ttl: None,
            native_anthropic: false,
            static_system_prefix: None,
            tool_part_markers: true,
            direct_native_tool_cache: false,
            enabled: true,
        }
    }
}

impl CaseOptions {
    fn plan_options(&self) -> CacheControlOptions<'_> {
        CacheControlOptions {
            cache_ttl: normalize_cache_ttl(self.cache_ttl.as_deref()),
            native_anthropic: self.native_anthropic,
            static_system_prefix: self.static_system_prefix.as_deref(),
            tool_part_markers: self.tool_part_markers,
            direct_native_tool_cache: self.direct_native_tool_cache,
            enabled: self.enabled,
        }
    }
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExpectedPlan {
    messages: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
}

fn load_fixture() -> GoldenFixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/prompt_caching_contract.json");
    let bytes = std::fs::read(path).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[test]
fn prompt_cache_plan_matches_every_golden_case_twice() {
    let fixture = load_fixture();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "prompt_caching_contract");
    assert_ne!(fixture.description.trim(), "");
    assert!(fixture.cases.len() >= 12);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let options = case.options.plan_options();
        let first = build_prompt_cache_plan(&case.messages, &case.tools, &options);
        let second = build_prompt_cache_plan(&case.messages, &case.tools, &options);
        assert_eq!(
            serde_json::to_string(&(&first.messages, &first.tools))
                .unwrap()
                .as_bytes(),
            serde_json::to_string(&(&second.messages, &second.tools))
                .unwrap()
                .as_bytes(),
            "{}",
            case.name
        );
        assert_eq!(first.messages, case.expected.messages, "{}", case.name);
        assert_eq!(first.tools, case.expected.tools, "{}", case.name);
        assert!(
            count_cache_markers(&first.messages, &first.tools) <= MAX_CACHE_BREAKPOINTS,
            "{}",
            case.name
        );
        if let Some(expected_one_shot) = case.expected_one_shot {
            assert_eq!(
                is_one_shot_request(&case.messages, &case.tools),
                expected_one_shot,
                "{}",
                case.name
            );
        }
    }
}
