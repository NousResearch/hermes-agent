//! Typed `config.yaml` schema, dot-path getter/setter, and atomic persistence.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

use serde::de::{Error as _, MapAccess, Visitor};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};

use crate::error::{HermesError, HermesResult};
use crate::types::ThemeName;

/// Approval enforcement mode for shell commands, writes, and sensitive tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Prompt human approval for every mutating or elevated command.
    #[default]
    Ask,
    /// Allow read-only operations automatically; refuse or ask for mutations.
    Safe,
    /// Auto-allow low-risk dev commands; prompt on destructive/network/privilege patterns.
    Smart,
    /// Auto-approve all non-forbidden tool calls (non-interactive automation).
    Yolo,
}

/// Per-tool approval verb configured under `approvals.tools`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolVerb {
    /// No per-tool policy override; falls through to the standard approval rules.
    Allow,
    /// Prompt for approval before every invocation.
    Ask,
    /// Refuse the tool even when approval modes would otherwise allow it.
    Deny,
}

/// Terminal execution backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalBackendKind {
    /// Direct local host subprocess with scoped environment.
    #[default]
    Local,
    /// Isolated Docker / Podman container workspace.
    Docker,
    /// Remote SSH workspace.
    Ssh,
    /// Ephemeral Kubernetes sandbox Pod (gVisor / Kata / KUBSEM).
    Kubernetes,
    /// Modal serverless sandbox.
    Modal,
    /// Daytona workspace sandbox.
    Daytona,
    /// Vercel sandbox.
    Vercel,
}

/// Root Hermes configuration loaded from `HERMES_CONFIG_PATH` or `<HERMES_HOME>/config.yaml`.
#[derive(Debug, Clone, PartialEq)]
pub struct HermesConfig {
    /// Primary LLM provider identifier (`openai`, `anthropic`, `openrouter`, `nous`, `compatible`).
    pub provider: String,
    /// Default model identifier.
    pub model: String,
    /// Ordered fallback providers tried after transient primary failures.
    pub fallbacks: Vec<FallbackProviderConfig>,
    /// Optional custom OpenAI-compatible base URL.
    pub base_url: Option<String>,
    /// API wire dialect (`chat_completions`, `responses`, `anthropic_messages`).
    pub api_mode: String,
    /// Maximum agent tool-loop iterations per user turn.
    pub max_iterations: usize,
    /// Optional system personality name (`default`, `concise`, `architect`, etc.).
    pub personality: String,
    /// Maximum context file characters loaded from CWD `AGENTS.md` / `SOUL.md`.
    pub context_file_max_chars: usize,
    /// Save conversation trajectories for evaluation / replay.
    pub save_trajectories: bool,
    /// Display & terminal UI settings.
    pub display: DisplayConfig,
    /// Approval & security settings.
    pub approval: ApprovalConfig,
    /// Transport and download security settings.
    pub security: SecurityConfig,
    /// Terminal execution backend settings.
    pub terminal: TerminalConfig,
    /// Context compression settings.
    pub compression: CompressionConfig,
    /// Curated persistent memory settings.
    pub memory: MemoryConfig,
    /// HTTP/WebSocket gateway and messaging platform settings.
    pub gateway: GatewayConfig,
    /// Enabled and disabled toolset overrides.
    pub toolsets: ToolsetsConfig,
    /// Privacy controls over gateway account-facing output.
    pub privacy: PrivacyConfig,
    /// Shared group-session recall scope controls.
    pub group_sessions: GroupSessionsConfig,
    /// Auxiliary side-LLM route overrides (`compression`, `title`, `session_search`, `curator`).
    pub auxiliary: BTreeMap<String, AuxiliaryRouteConfig>,
    /// Upstream auxiliary scalar and known-list controls preserved outside the
    /// typed route map. The field is skipped as a top-level entry and merged
    /// back under `auxiliary` by the `Serialize` implementation.
    pub auxiliary_controls: BTreeMap<String, serde_json::Value>,
    /// Configured MCP servers keyed by logical server name.
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
    /// Upstream-compatible top-level settings not yet exposed as typed fields.
    ///
    /// These keys round-trip through load/save and remain addressable by dot-path
    /// helpers, so a configuration using a newer upstream section deserializes
    /// without discarding it.
    pub upstream: BTreeMap<String, serde_json::Value>,
}

/// Accepted forms for the top-level `model` key.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ModelSetting {
    /// Flat model identifier.
    Name(String),
    /// Structured model, provider, and endpoint settings.
    Mapping(ModelMapping),
}

/// Structured metadata accepted under a `model:` mapping.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ModelMapping {
    /// Alternative spelling for the model identifier.
    default: Option<String>,
    /// Model identifier.
    model: Option<String>,
    /// Provider identifier, or `auto` to retain the default provider.
    provider: Option<String>,
    /// OpenAI-compatible endpoint.
    base_url: Option<String>,
}

impl ModelMapping {
    /// Normalize the mapping into the flat configuration fields.
    fn resolve(self) -> HermesResult<(Option<String>, Option<String>, Option<String>)> {
        let Self {
            default,
            model,
            provider,
            base_url,
        } = self;
        let model = match (default, model) {
            (Some(default), Some(model)) if default != model => {
                return Err(HermesError::Config(
                    "model.default and model.model specify conflicting model identifiers"
                        .to_owned(),
                ));
            }
            (Some(default), _) => Some(default),
            (None, Some(model)) => Some(model),
            (None, None) => None,
        };
        let provider = provider.filter(|provider| !provider.trim().eq_ignore_ascii_case("auto"));
        Ok((model, provider, base_url))
    }
}

/// Deserialization-only shape that records which flat fields were present.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct HermesConfigSeed {
    provider: Option<String>,
    model: Option<ModelSetting>,
    fallbacks: Option<Vec<FallbackProviderConfig>>,
    base_url: Option<String>,
    api_mode: Option<String>,
    max_iterations: Option<usize>,
    personality: Option<String>,
    context_file_max_chars: Option<usize>,
    save_trajectories: Option<bool>,
    display: Option<DisplayConfig>,
    #[serde(alias = "approvals")]
    approval: Option<ApprovalConfig>,
    security: Option<SecurityConfig>,
    terminal: Option<TerminalConfig>,
    compression: Option<CompressionConfig>,
    memory: Option<MemoryConfig>,
    gateway: Option<GatewayConfig>,
    toolsets: Option<ToolsetsConfig>,
    privacy: Option<PrivacyConfig>,
    group_sessions: Option<GroupSessionsConfig>,
    #[serde(default)]
    auxiliary: Option<BTreeMap<String, serde_yaml_ng::Value>>,
    mcp_servers: Option<BTreeMap<String, McpServerConfig>>,
    #[serde(default, flatten)]
    upstream: BTreeMap<String, serde_json::Value>,
}

/// Top-level keys consumed by [`HermesConfig`] deserialization.
const TOP_LEVEL_CONFIG_KEYS: &[&str] = &[
    "api_mode",
    "approval",
    "approvals",
    "auxiliary",
    "base_url",
    "compression",
    "context_file_max_chars",
    "display",
    "fallbacks",
    "gateway",
    "group_sessions",
    "max_iterations",
    "mcp_servers",
    "memory",
    "model",
    "personality",
    "privacy",
    "provider",
    "save_trajectories",
    "security",
    "terminal",
    "toolsets",
];

/// Newline-delimited canonical upstream configuration key paths.
const UPSTREAM_CONFIG_KEY_PATHS: &str = include_str!("upstream_config_keys.txt");

/// Sorted, deduplicated dotted key paths declared by the upstream default schema.
///
/// The registry includes both container and leaf paths so callers can
/// distinguish an unknown key from an omitted child of a known section.
pub static UPSTREAM_CONFIG_KEYS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let mut keys: Vec<&'static str> = UPSTREAM_CONFIG_KEY_PATHS
        .lines()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
});

/// Classification for one mapping path discovered in a configuration document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigKeyClassification {
    /// Dotted YAML mapping path.
    pub key: String,
    /// Whether the path is declared by the upstream default schema.
    pub known: bool,
}

/// Return whether `key` is exactly declared by the upstream default schema.
#[must_use]
pub fn is_known_upstream_config_key(key: &str) -> bool {
    UPSTREAM_CONFIG_KEYS.binary_search(&key).is_ok()
}

/// Return whether the registry declares at least one child below `path`.
fn is_upstream_config_container(path: &str) -> bool {
    let mut prefix = String::with_capacity(path.len() + 1);
    prefix.push_str(path);
    prefix.push('.');
    let start = UPSTREAM_CONFIG_KEYS.partition_point(|known| *known < prefix.as_str());
    UPSTREAM_CONFIG_KEYS
        .get(start)
        .is_some_and(|known| known.starts_with(prefix.as_str()))
}

/// Maximum mapping nesting depth accepted by the key-path classifier.
const MAX_CONFIG_KEY_DEPTH: usize = 16;

/// Maximum number of distinct mapping paths accepted by the key-path classifier.
const MAX_CLASSIFIED_KEY_PATHS: usize = 4096;

fn collect_config_key_paths(
    value: &serde_yaml_ng::Value,
    parent: &str,
    depth: usize,
    tainted: bool,
    paths: &mut BTreeMap<String, bool>,
) -> HermesResult<()> {
    if depth >= MAX_CONFIG_KEY_DEPTH {
        return Err(HermesError::Security(format!(
            "config YAML mapping nesting exceeds the {MAX_CONFIG_KEY_DEPTH}-level limit"
        )));
    }
    let serde_yaml_ng::Value::Mapping(mapping) = value else {
        return Ok(());
    };
    for (raw_key, child) in mapping {
        if paths.len() >= MAX_CLASSIFIED_KEY_PATHS {
            return Err(HermesError::Security(format!(
                "config YAML exceeds the {MAX_CLASSIFIED_KEY_PATHS}-path classification limit"
            )));
        }
        let Some(key) = raw_key.as_str() else {
            return Err(HermesError::Config(
                "config mapping keys must be strings".to_owned(),
            ));
        };
        let path = if parent.is_empty() {
            key.to_owned()
        } else {
            format!("{parent}.{key}")
        };
        let literal_key = !key.is_empty() && !key.contains('.');
        let known = !tainted && literal_key && is_known_upstream_config_key(&path);
        paths
            .entry(path.clone())
            .and_modify(|existing| *existing &= known)
            .or_insert(known);
        if matches!(child, serde_yaml_ng::Value::Mapping(_))
            && (!known || is_upstream_config_container(&path))
        {
            collect_config_key_paths(child, &path, depth + 1, tainted || !literal_key, paths)?;
        }
    }
    Ok(())
}

/// Parse a YAML configuration document and classify its declared mapping paths.
///
/// The walk is deterministic: unknown sections are walked fully, known
/// containers are descended into, and known leaf mappings (for example open
/// provider maps) are not treated as schema containers. The result is sorted
/// by key path.
pub fn parse_and_classify_config_keys(raw: &str) -> HermesResult<Vec<ConfigKeyClassification>> {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "config YAML exceeds the {max_bytes}-byte limit"
        )));
    }
    crate::yaml::reject_yaml_aliases(raw)?;
    if is_comment_only_yaml(raw) {
        return Ok(Vec::new());
    }
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw)?;
    if matches!(&value, serde_yaml_ng::Value::Null) {
        return Ok(Vec::new());
    }
    if !matches!(&value, serde_yaml_ng::Value::Mapping(_)) {
        return Err(HermesError::Config(
            "config root must be a YAML mapping".to_owned(),
        ));
    }
    let mut paths = BTreeMap::new();
    collect_config_key_paths(&value, "", 0, false, &mut paths)?;
    Ok(paths
        .into_iter()
        .map(|(key, known)| ConfigKeyClassification { key, known })
        .collect())
}

/// Resolve either flat or structured `model` syntax into flat field values.
fn resolve_model_setting(
    setting: Option<ModelSetting>,
) -> HermesResult<(Option<String>, Option<String>, Option<String>)> {
    match setting {
        Some(ModelSetting::Name(model)) => Ok((Some(model), None, None)),
        Some(ModelSetting::Mapping(mapping)) => mapping.resolve(),
        None => Ok((None, None, None)),
    }
}

/// Reject a structured `model` value that conflicts with its flat counterpart.
fn merge_model_setting(
    name: &str,
    top_level: Option<String>,
    mapped: Option<String>,
) -> HermesResult<Option<String>> {
    match (top_level, mapped) {
        (Some(top_level), Some(mapped)) if top_level != mapped => Err(HermesError::Config(
            format!("'{name}' and 'model.{name}' specify conflicting values"),
        )),
        (Some(top_level), _) => Ok(Some(top_level)),
        (None, mapped) => Ok(mapped),
    }
}

/// Return sorted top-level YAML mapping keys that this build does not consume.
///
/// Empty and comment-only documents return an empty list. The input is subject
/// to the same byte-size guard and alias pre-scan used by
/// [`HermesConfig::load`] before it is parsed as YAML.
pub fn ignored_top_level_keys(raw: &str) -> HermesResult<Vec<String>> {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "config YAML exceeds the {max_bytes}-byte limit"
        )));
    }
    crate::yaml::reject_yaml_aliases(raw)?;
    if is_comment_only_yaml(raw) {
        return Ok(Vec::new());
    }
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw)?;
    if matches!(&value, serde_yaml_ng::Value::Null) {
        return Ok(Vec::new());
    }
    let serde_yaml_ng::Value::Mapping(mapping) = value else {
        return Err(HermesError::Config(
            "config root must be a YAML mapping".to_owned(),
        ));
    };
    let mut ignored = BTreeSet::new();
    for (key, _) in mapping {
        if let Some(key) = key.as_str()
            && !TOP_LEVEL_CONFIG_KEYS.contains(&key)
        {
            ignored.insert(key.to_owned());
        }
    }
    Ok(ignored.into_iter().collect())
}

impl Default for HermesConfig {
    fn default() -> Self {
        Self {
            provider: "openai".to_owned(),
            model: "gpt-4o".to_owned(),
            fallbacks: Vec::new(),
            base_url: None,
            api_mode: "chat_completions".to_owned(),
            max_iterations: 64,
            personality: "default".to_owned(),
            context_file_max_chars: 32_000,
            save_trajectories: false,
            display: DisplayConfig::default(),
            approval: ApprovalConfig::default(),
            security: SecurityConfig::default(),
            terminal: TerminalConfig::default(),
            compression: CompressionConfig::default(),
            memory: MemoryConfig::default(),
            gateway: GatewayConfig::default(),
            toolsets: ToolsetsConfig::default(),
            privacy: PrivacyConfig::default(),
            group_sessions: GroupSessionsConfig::default(),
            auxiliary: BTreeMap::new(),
            auxiliary_controls: BTreeMap::new(),
            mcp_servers: BTreeMap::new(),
            upstream: BTreeMap::new(),
        }
    }
}

impl Serialize for HermesConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut mapping = serializer.serialize_map(None)?;
        mapping.serialize_entry("provider", &self.provider)?;
        mapping.serialize_entry("model", &self.model)?;
        if !self.fallbacks.is_empty() {
            mapping.serialize_entry("fallbacks", &self.fallbacks)?;
        }
        if let Some(base_url) = self.base_url.as_ref() {
            mapping.serialize_entry("base_url", base_url)?;
        }
        mapping.serialize_entry("api_mode", &self.api_mode)?;
        mapping.serialize_entry("max_iterations", &self.max_iterations)?;
        mapping.serialize_entry("personality", &self.personality)?;
        mapping.serialize_entry("context_file_max_chars", &self.context_file_max_chars)?;
        mapping.serialize_entry("save_trajectories", &self.save_trajectories)?;
        mapping.serialize_entry("display", &self.display)?;
        mapping.serialize_entry("approval", &self.approval)?;
        mapping.serialize_entry("security", &self.security)?;
        mapping.serialize_entry("terminal", &self.terminal)?;
        mapping.serialize_entry("compression", &self.compression)?;
        mapping.serialize_entry("memory", &self.memory)?;
        mapping.serialize_entry("gateway", &self.gateway)?;
        mapping.serialize_entry("toolsets", &self.toolsets)?;
        mapping.serialize_entry("privacy", &self.privacy)?;
        mapping.serialize_entry("group_sessions", &self.group_sessions)?;
        mapping.serialize_entry(
            "auxiliary",
            &AuxiliarySection {
                routes: &self.auxiliary,
                controls: &self.auxiliary_controls,
            },
        )?;
        mapping.serialize_entry("mcp_servers", &self.mcp_servers)?;
        for (key, value) in &self.upstream {
            mapping.serialize_entry(key, value)?;
        }
        mapping.end()
    }
}

/// Serialized `auxiliary` mapping with typed routes taking precedence over
/// retained scalar and list controls.
struct AuxiliarySection<'a> {
    routes: &'a BTreeMap<String, AuxiliaryRouteConfig>,
    controls: &'a BTreeMap<String, serde_json::Value>,
}

impl Serialize for AuxiliarySection<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let names = self
            .routes
            .keys()
            .map(String::as_str)
            .chain(self.controls.keys().map(String::as_str))
            .collect::<BTreeSet<_>>();
        let mut mapping = serializer.serialize_map(Some(names.len()))?;
        for name in names {
            if let Some(route) = self.routes.get(name) {
                mapping.serialize_entry(name, route)?;
            } else if let Some(control) = self.controls.get(name) {
                mapping.serialize_entry(name, control)?;
            }
        }
        mapping.end()
    }
}

/// Serde default helper for security-hardened boolean options.
const fn default_true() -> bool {
    true
}

/// Security controls for externally retrieved artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    /// Require HTTPS for remote downloads, while retaining HTTP loopback access
    /// for local mirrors and test infrastructure. Enabled by default; set to
    /// `false` only when explicitly opting into plaintext internal mirrors.
    #[serde(default = "default_true")]
    pub require_https_downloads: bool,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            require_https_downloads: true,
        }
    }
}

/// UI, theme, and localization configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayConfig {
    /// Active terminal UI theme.
    pub theme: ThemeName,
    /// BCP-47 language code with an optional locale encoding suffix.
    pub language: String,
    /// Stream assistant tokens live as they arrive.
    pub streaming: bool,
    /// Render collapsible reasoning/thinking blocks.
    pub show_thinking: bool,
    /// Show token & cost telemetry in the status rail.
    pub show_usage: bool,
    /// Background process completion notification level (`off`, `summary`, `verbose`).
    pub background_process_notifications: String,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            theme: ThemeName::Dark,
            language: "en".to_owned(),
            streaming: true,
            show_thinking: true,
            show_usage: true,
            background_process_notifications: "summary".to_owned(),
        }
    }
}

/// Approval gate configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApprovalConfig {
    /// Active approval mode.
    pub mode: ApprovalMode,
    /// Additional regex patterns always allowed without prompt.
    pub allow_patterns: Vec<String>,
    /// Additional regex patterns always denied (fail-closed).
    pub deny_patterns: Vec<String>,
    /// Keep the permanent `Always` option on shared-chat approvals.
    ///
    /// When false, only a chat the transport positively identified as
    /// one-to-one keeps the permanent option; shared and unidentified chat
    /// kinds offer at most a session-scoped grant. Defaults to true.
    #[serde(default = "default_true")]
    pub shared_chat_always: bool,
    /// Transport actor identifiers allowed to answer shared-chat approvals.
    ///
    /// The wildcard `*` admits every otherwise-authorized chat member. An
    /// explicitly empty list refuses every shared-chat actor. Entries are
    /// trimmed, empty entries are discarded, and duplicates are removed.
    #[serde(
        default = "default_approval_approvers",
        deserialize_with = "deserialize_approval_approvers"
    )]
    pub approvers: Vec<String>,
    /// Ordered per-tool policy keyed by exact tool name or fnmatch glob.
    ///
    /// Declaration order is preserved so overlapping globs resolve
    /// deterministically; exact keys are matched before globs.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_approval_tools",
        serialize_with = "serialize_approval_tools"
    )]
    pub tools: Vec<(String, ToolVerb)>,
}

fn default_approval_approvers() -> Vec<String> {
    vec!["*".to_owned()]
}

fn deserialize_approval_approvers<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let configured = Vec::<String>::deserialize(deserializer)?;
    let mut seen = BTreeSet::new();
    let mut approvers = Vec::new();
    for entry in configured {
        let entry = entry.trim();
        if !entry.is_empty() && seen.insert(entry.to_owned()) {
            approvers.push(entry.to_owned());
        }
    }
    Ok(approvers)
}

fn deserialize_approval_tools<'de, D>(deserializer: D) -> Result<Vec<(String, ToolVerb)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(ApprovalToolsVisitor)
}

/// A policy string that refuses numeric, boolean, null, or structured input.
struct PolicyString(String);

impl<'de> Deserialize<'de> for PolicyString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PolicyStringVisitor;

        impl Visitor<'_> for PolicyStringVisitor {
            type Value = PolicyString;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(PolicyString(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(PolicyString(value))
            }
        }

        deserializer.deserialize_any(PolicyStringVisitor)
    }
}

struct ApprovalToolsVisitor;

impl<'de> Visitor<'de> for ApprovalToolsVisitor {
    type Value = Vec<(String, ToolVerb)>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a mapping of tool name or glob to allow/ask/deny")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Vec::new())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Vec::new())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut tools = Vec::new();
        let mut seen = BTreeSet::new();
        while let Some(raw_key) = map.next_key::<PolicyString>()? {
            let key = raw_key.0.trim().to_lowercase();
            if key.is_empty() {
                return Err(A::Error::custom(
                    "approvals.tools keys must be non-blank tool names or globs",
                ));
            }
            if !seen.insert(key.clone()) {
                return Err(A::Error::custom(format!(
                    "duplicate approvals.tools entry '{key}'"
                )));
            }
            let raw_verb = map.next_value::<PolicyString>()?;
            let verb = match raw_verb.0.trim().to_lowercase().as_str() {
                "allow" => ToolVerb::Allow,
                "ask" => ToolVerb::Ask,
                "deny" => ToolVerb::Deny,
                _ => {
                    return Err(A::Error::custom(format!(
                        "approvals.tools['{key}'] must be one of allow, ask, deny"
                    )));
                }
            };
            tools.push((key, verb));
        }
        Ok(tools)
    }
}

fn serialize_approval_tools<S>(
    tools: &[(String, ToolVerb)],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let mut mapping = serializer.serialize_map(Some(tools.len()))?;
    for (key, verb) in tools {
        mapping.serialize_entry(key, verb)?;
    }
    mapping.end()
}

/// Parse and validate an `approval.tools` dot-path assignment while preserving
/// the mapping's declaration order.
fn parse_approval_tools_assignment(raw_value: &str) -> HermesResult<Vec<(String, ToolVerb)>> {
    #[derive(Deserialize)]
    struct ApprovalToolsMapping(
        #[serde(deserialize_with = "deserialize_approval_tools")] Vec<(String, ToolVerb)>,
    );

    let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw_value).map_err(|error| {
        HermesError::Config(format!("invalid value for 'approval.tools': {error}"))
    })?;
    if !matches!(document, serde_yaml_ng::Value::Mapping(_)) {
        return Err(HermesError::Config(
            "invalid value for 'approval.tools': expected a mapping of tool name or glob to allow/ask/deny"
                .to_owned(),
        ));
    }
    let mapping: ApprovalToolsMapping = serde_yaml_ng::from_str(raw_value).map_err(|error| {
        HermesError::Config(format!("invalid value for 'approval.tools': {error}"))
    })?;
    Ok(mapping.0)
}

/// Parse and validate one `approval.tools.<name>` dot-path verb assignment.
fn parse_tool_verb_assignment(raw_value: &str, key: &str) -> HermesResult<ToolVerb> {
    let raw: PolicyString = serde_yaml_ng::from_str(raw_value)
        .map_err(|error| HermesError::Config(format!("invalid value for '{key}': {error}")))?;
    match raw.0.trim().to_lowercase().as_str() {
        "allow" => Ok(ToolVerb::Allow),
        "ask" => Ok(ToolVerb::Ask),
        "deny" => Ok(ToolVerb::Deny),
        _ => Err(HermesError::Config(format!(
            "approvals.tools['{key}'] must be one of allow, ask, deny"
        ))),
    }
}

impl Default for ApprovalConfig {
    fn default() -> Self {
        Self {
            mode: ApprovalMode::Smart,
            allow_patterns: Vec::new(),
            deny_patterns: Vec::new(),
            shared_chat_always: true,
            approvers: default_approval_approvers(),
            tools: Vec::new(),
        }
    }
}

/// Maximum permitted value for `terminal.max_output_bytes` (16 MiB).
pub const MAX_TERMINAL_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of `group_sessions.recall_operators` entries.
pub const MAX_RECALL_OPERATORS: usize = 256;

/// Maximum UTF-8 byte length of one `group_sessions.recall_operators` entry.
pub const MAX_RECALL_OPERATOR_BYTES: usize = 256;

/// Terminal backend configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerminalConfig {
    /// Execution backend.
    pub backend: TerminalBackendKind,
    /// Default command timeout in seconds.
    pub timeout_secs: u64,
    /// Maximum stdout+stderr bytes captured per command.
    pub max_output_bytes: usize,
    /// Optional Docker image for `TerminalBackendKind::Docker`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_image: Option<String>,
    /// Optional SSH destination (`user@host`) for `TerminalBackendKind::Ssh`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh_target: Option<String>,
    /// Optional Kubernetes namespace for `TerminalBackendKind::Kubernetes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k8s_namespace: Option<String>,
}

impl Default for TerminalConfig {
    fn default() -> Self {
        Self {
            backend: TerminalBackendKind::Local,
            timeout_secs: 120,
            max_output_bytes: 256 * 1024,
            docker_image: None,
            ssh_target: None,
            k8s_namespace: None,
        }
    }
}

/// Context compression configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompressionConfig {
    /// Enable automatic context compression when history crosses `threshold_pct`.
    pub enabled: bool,
    /// Context window utilization percentage triggering compaction (10..=95).
    pub threshold_pct: u8,
    /// Recent user/assistant turns preserved verbatim during compaction.
    pub keep_recent_turns: usize,
    /// Optional dedicated summary model override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold_pct: 60,
            keep_recent_turns: 4,
            model: None,
        }
    }
}

/// Curated memory and learning-loop nudge settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    /// Enable agent-curated persistent memory.
    pub enabled: bool,
    /// Nudge frequency in turns for memory/skill curation.
    pub nudge_every_turns: usize,
    /// Maximum stored memory entries per profile.
    pub max_entries: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            nudge_every_turns: 10,
            max_entries: 250,
        }
    }
}

/// Opt-in Agent-to-Agent (A2A) protocol adapter settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct A2AConfig {
    /// Mount the authenticated A2A discovery and JSON-RPC routes.
    pub enabled: bool,
    /// Absolute public URL advertised for the `/a2a` endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_url: Option<String>,
    /// Human-readable agent name advertised in the agent card.
    pub agent_name: String,
    /// Human-readable agent description advertised in the agent card.
    pub agent_description: String,
}

impl Default for A2AConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            public_url: None,
            agent_name: "hermes".to_owned(),
            agent_description: "Hermes agent exposed over the Agent-to-Agent protocol".to_owned(),
        }
    }
}

/// Gateway HTTP/WS control plane and messaging bridge configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    /// Bind address (loopback by default for safety).
    pub bind: String,
    /// TCP listening port.
    pub port: u16,
    /// Expose OpenAI-compatible `/v1/chat/completions` API.
    pub enable_openai_api: bool,
    /// Allowlisted `platform:sender_id` entries for multi-platform webhooks (bare IDs are ignored).
    pub allow_from: Vec<String>,
    /// Admin user IDs permitted to execute `/login` and `/config`.
    pub allow_admin_from: Vec<String>,
    /// Optional Meta WhatsApp Cloud API `metadata.phone_number_id` required on inbound webhooks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whatsapp_phone_number_id: Option<String>,
    /// Optional Microsoft Graph `tenantId` required on inbound webhooks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msgraph_tenant_id: Option<String>,
    /// Opt-in A2A adapter configuration.
    pub a2a: A2AConfig,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1".to_owned(),
            port: 8787,
            enable_openai_api: true,
            allow_from: Vec::new(),
            allow_admin_from: Vec::new(),
            whatsapp_phone_number_id: None,
            msgraph_tenant_id: None,
            a2a: A2AConfig::default(),
        }
    }
}

/// Enabled/disabled toolset lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolsetsConfig {
    /// Enabled toolset names.
    pub enabled: Vec<String>,
    /// Explicitly disabled toolset names (overrides `enabled`).
    pub disabled: Vec<String>,
}

/// Both toolset spellings accepted by upstream and local configuration files.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ToolsetsConfigWire {
    /// Upstream shorthand: a bare sequence of enabled toolset names.
    Names(Vec<String>),
    /// Local structured mapping with enabled and disabled lists.
    Detailed(ToolsetsConfigDetails),
}

/// Deserialization-only mapping form for [`ToolsetsConfig`].
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ToolsetsConfigDetails {
    enabled: Vec<String>,
    disabled: Vec<String>,
}

impl<'de> Deserialize<'de> for ToolsetsConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = ToolsetsConfigWire::deserialize(deserializer)?;
        Ok(match wire {
            ToolsetsConfigWire::Names(enabled) => Self {
                enabled,
                disabled: Vec::new(),
            },
            ToolsetsConfigWire::Detailed(details) => Self {
                enabled: details.enabled,
                disabled: details.disabled,
            },
        })
    }
}

impl Default for ToolsetsConfig {
    fn default() -> Self {
        Self {
            // Must mirror the native toolset names registered across workspace crates.
            enabled: vec![
                "filesystem".to_owned(),
                "terminal".to_owned(),
                "web".to_owned(),
                "planning".to_owned(),
                "memory".to_owned(),
                "skills".to_owned(),
                "cron".to_owned(),
                "core".to_owned(),
                "delegation".to_owned(),
                "mcp".to_owned(),
                "browser".to_owned(),
                "computer_use".to_owned(),
                "speech".to_owned(),
                "media".to_owned(),
                "vision".to_owned(),
                "code_execution".to_owned(),
                "kanban".to_owned(),
            ],
            disabled: Vec::new(),
        }
    }
}

impl ToolsetsConfig {
    /// Whether the toolset named `name` is enabled.
    ///
    /// Matches names case-insensitively. The `disabled` list always wins; when
    /// `enabled` is empty, every non-disabled toolset is enabled (matching
    /// `ToolRegistry::filtered`).
    pub fn is_enabled(&self, name: &str) -> bool {
        if self
            .disabled
            .iter()
            .any(|entry| entry.eq_ignore_ascii_case(name))
        {
            return false;
        }
        self.enabled.is_empty()
            || self
                .enabled
                .iter()
                .any(|entry| entry.eq_ignore_ascii_case(name))
    }
}

/// Privacy controls over what the gateway reveals about the operator's account.
///
/// Mirrors the upstream `privacy:` config section. `redact_pii` hashes user IDs
/// and strips phone numbers from LLM context; `private_account_usage` keeps
/// account plan, spend, credits, and rate limits out of shared chats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Hash user IDs and strip phone numbers from LLM context.
    pub redact_pii: bool,
    /// Show account plan, spend, credits, and rate limits only in the owner's
    /// private chat; anywhere else the gateway replies with a direct-message
    /// invite. Off by default: an absent key keeps today's shared output.
    pub private_account_usage: bool,
}

/// Recall scope applied to shared group chats' `session_search` recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallScope {
    /// Group members recall the whole shared history (upstream default).
    #[default]
    Shared,
    /// Group members recall only their own sessions on that platform.
    Sender,
}

impl RecallScope {
    /// Parse the upstream setting leniently: only `sender` (case-insensitive,
    /// surrounding whitespace ignored) selects [`RecallScope::Sender`]; every
    /// other value keeps today's shared recall, mirroring upstream
    /// `recall_scope == "sender"`.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("sender") {
            Self::Sender
        } else {
            Self::Shared
        }
    }

    /// Canonical lowercase YAML representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Sender => "sender",
        }
    }
}

impl<'de> Deserialize<'de> for RecallScope {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::parse(&raw))
    }
}

/// Shared group-session recall controls (`group_sessions:` config section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroupSessionsConfig {
    /// Whether group recall is limited to each member's own sessions.
    pub recall_scope: RecallScope,
    /// Senders (`<platform>:<user id>`) whose group recall also includes their
    /// own direct-message sessions on that platform.
    pub recall_operators: Vec<String>,
}

impl Default for GroupSessionsConfig {
    fn default() -> Self {
        Self {
            recall_scope: RecallScope::Shared,
            recall_operators: Vec::new(),
        }
    }
}

impl GroupSessionsConfig {
    /// Whether a sender listed as `<platform>:<user id>` also recalls their own
    /// direct-message sessions on that platform.
    #[must_use]
    pub fn is_recall_operator(&self, platform: &str, user_id: &str) -> bool {
        if user_id.is_empty() {
            return false;
        }
        let entry = format!("{platform}:{user_id}");
        self.recall_operators
            .iter()
            .any(|operator| operator.trim() == entry)
    }
}

/// Per-task auxiliary LLM routing override.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AuxiliaryRouteConfig {
    /// Optional provider override.
    pub provider: Option<String>,
    /// Optional model override.
    pub model: Option<String>,
    /// Optional base URL override.
    pub base_url: Option<String>,
    /// Optional reasoning effort (`low`, `medium`, `high`).
    pub reasoning_effort: Option<String>,
}

/// Return whether `auxiliary.<name>` is a declared leaf control rather than a route section.
///
/// Upstream declares list-valued controls (for example `stream_only_base_urls`)
/// alongside route mappings, so those known leaves must remain loadable.
fn is_known_auxiliary_leaf(name: &str) -> bool {
    let path = format!("auxiliary.{name}");
    is_known_upstream_config_key(&path) && !is_upstream_config_container(&path)
}

/// Split upstream's mixed `auxiliary` section into typed routes and controls.
///
/// Upstream stores scalar controls and task mappings in the same section.
/// Only mapping-valued entries are route overrides; scalar controls and
/// declared list controls are preserved verbatim in `auxiliary_controls`.
/// Sequence values are malformed route overrides unless upstream declares the
/// key as a list control.
fn split_auxiliary_entries(
    raw: BTreeMap<String, serde_yaml_ng::Value>,
) -> HermesResult<(
    BTreeMap<String, AuxiliaryRouteConfig>,
    BTreeMap<String, serde_json::Value>,
)> {
    let mut routes = BTreeMap::new();
    let mut controls = BTreeMap::new();
    for (name, value) in raw {
        match &value {
            serde_yaml_ng::Value::Mapping(_) => {
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary route '{name}': {error}"))
                })?;
                let mut route: AuxiliaryRouteConfig =
                    serde_json::from_value(json_value).map_err(|error| {
                        HermesError::Config(format!("invalid auxiliary route '{name}': {error}"))
                    })?;
                route.provider = route
                    .provider
                    .take()
                    .filter(|provider| !provider.trim().eq_ignore_ascii_case("auto"))
                    .filter(|provider| !provider.trim().is_empty());
                route.model = route.model.take().filter(|model| !model.trim().is_empty());
                route.base_url = route
                    .base_url
                    .take()
                    .filter(|base_url| !base_url.is_empty());
                route.reasoning_effort = route
                    .reasoning_effort
                    .take()
                    .filter(|effort| !effort.trim().is_empty());
                routes.insert(name, route);
            }
            serde_yaml_ng::Value::Null
            | serde_yaml_ng::Value::Bool(_)
            | serde_yaml_ng::Value::Number(_)
            | serde_yaml_ng::Value::String(_) => {
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary control '{name}': {error}"))
                })?;
                controls.insert(name, json_value);
            }
            serde_yaml_ng::Value::Sequence(_) => {
                if !is_known_auxiliary_leaf(&name) {
                    return Err(HermesError::Config(format!(
                        "auxiliary route '{name}' must be a mapping, not a sequence"
                    )));
                }
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary control '{name}': {error}"))
                })?;
                controls.insert(name, json_value);
            }
            serde_yaml_ng::Value::Tagged(_) => {
                return Err(HermesError::Config(format!(
                    "auxiliary route '{name}' must be a mapping or scalar control"
                )));
            }
        }
    }
    reject_auxiliary_control_collisions(&routes, &controls)?;
    Ok((routes, controls))
}

fn reject_auxiliary_control_collisions(
    routes: &BTreeMap<String, AuxiliaryRouteConfig>,
    controls: &BTreeMap<String, serde_json::Value>,
) -> HermesResult<()> {
    if let Some(name) = controls.keys().find(|name| routes.contains_key(*name)) {
        return Err(HermesError::Config(format!(
            "auxiliary control '{name}' collides with a typed auxiliary route"
        )));
    }
    Ok(())
}

/// One ordered fallback language-model provider route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FallbackProviderConfig {
    /// Provider identifier (`openai`, `anthropic`, `openrouter`, `nous`, `compatible`, or `local`).
    pub provider: String,
    /// Optional model override applied only while this fallback serves a request.
    pub model: Option<String>,
    /// Optional provider base URL override; standard provider defaults apply when omitted.
    pub base_url: Option<String>,
    /// Optional scoped-secret name overriding the provider's standard API-key variable.
    pub api_key_env: Option<String>,
    /// Cooldown after a retryable failure, in seconds (`1..=86400`).
    pub cooldown_secs: u64,
}

impl Default for FallbackProviderConfig {
    fn default() -> Self {
        Self {
            provider: String::new(),
            model: None,
            base_url: None,
            api_key_env: None,
            cooldown_secs: 60,
        }
    }
}

/// Configured MCP server transport entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    /// Transport type (`stdio`, `http`, `https`, or `sse`).
    pub transport: String,
    /// Command binary for `stdio` transport.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Arguments for `stdio` transport.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Endpoint URL for HTTP, HTTPS, or SSE transports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Environment key whose scoped secret supplies the HTTP bearer or stdio credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    /// Environment values for stdio transports, preferably profile-secret placeholders.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// HTTP header values, with credentials represented by profile-secret placeholders.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Authentication style advertised by the server configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<String>,
    /// Human-readable server description with no credential values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional SHA-256 description pin per tool name to block MCP rug-pull attacks.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned_tool_hashes: BTreeMap<String, String>,
    /// Require every discovered tool to have a preconfigured pin, disabling trust-on-first-use.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_pinned_tools: bool,
    /// Remote tool names to expose; an empty list allows every discovered tool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Enable/disable switch.
    pub enabled: bool,
    /// Explicit opt-in for trusted private/loopback endpoints such as LAN MCP peers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_private: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            transport: "stdio".to_owned(),
            command: None,
            args: Vec::new(),
            url: None,
            bearer_token_env: None,
            env: BTreeMap::new(),
            headers: BTreeMap::new(),
            auth: None,
            description: None,
            pinned_tool_hashes: BTreeMap::new(),
            require_pinned_tools: false,
            allowed_tools: Vec::new(),
            enabled: true,
            allow_private: false,
        }
    }
}

fn is_valid_mcp_tool_name(tool: &str) -> bool {
    !tool.is_empty()
        && tool.len() <= 256
        && !tool
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
}

fn validate_mcp_server(name: &str, server: &McpServerConfig) -> HermesResult<()> {
    if name.is_empty()
        || name.len() > 128
        || !name.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
    {
        return Err(HermesError::Config(format!(
            "invalid MCP server name '{name}'; expected 1..=128 characters from [A-Za-z0-9_.-]"
        )));
    }
    let transport = server.transport.trim().to_ascii_lowercase();
    let is_stdio = transport == "stdio";
    if let Some(key) = server.bearer_token_env.as_deref()
        && !is_valid_mcp_bearer_token_env(key, is_stdio)
    {
        return Err(HermesError::Config(format!(
            "MCP server '{name}' bearer_token_env is empty, unsafe, or does not match [A-Za-z_][A-Za-z0-9_]{{0,127}}"
        )));
    }
    if !server.enabled {
        return Ok(());
    }
    match transport.as_str() {
        "stdio" => {
            if server
                .command
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
            {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' uses stdio but has no command"
                )));
            }
        }
        "http" | "https" | "sse" => {
            let Some(url) = server
                .url
                .as_deref()
                .map(str::trim)
                .filter(|url| !url.is_empty())
            else {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' requires an http(s) URL for {} transport",
                    server.transport
                )));
            };
            if !(url.starts_with("https://") || url.starts_with("http://")) {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' endpoint must use http or https"
                )));
            }
        }
        _ => {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has unsupported transport '{}'; expected stdio, http, https, or sse",
                server.transport
            )));
        }
    }
    for (tool, digest) in &server.pinned_tool_hashes {
        if !is_valid_mcp_tool_name(tool) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has an invalid pinned_tool_hashes tool key; expected 1..=256 non-whitespace, non-control characters"
            )));
        }
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' pin for tool '{tool}' must be a lowercase 64-character SHA-256 hex digest"
            )));
        }
    }
    let mut seen_allowed = BTreeSet::new();
    for tool in &server.allowed_tools {
        if !is_valid_mcp_tool_name(tool) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has an invalid allowed_tools entry; expected 1..=256 non-whitespace, non-control characters"
            )));
        }
        if !seen_allowed.insert(tool.as_str()) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' allowed_tools contains duplicate entry '{tool}'"
            )));
        }
    }
    Ok(())
}

/// Return whether an MCP credential environment key has valid syntax and stays
/// outside provider, cloud, gateway, messaging, and process-control namespaces.
#[must_use]
pub fn is_valid_mcp_bearer_token_env(key: &str, is_stdio: bool) -> bool {
    let key = key.trim();
    let valid_syntax = !key.is_empty()
        && key.len() <= 128
        && key
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && key
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    valid_syntax
        && !is_dangerous_mcp_bearer_token_env(key)
        && !(is_stdio && key.to_ascii_uppercase().starts_with("HERMES_"))
}

fn is_dangerous_mcp_bearer_token_env(key: &str) -> bool {
    const EXACT: &[&str] = &[
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_COMPATIBLE_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "NOUS_API_KEY",
        "LOCAL_API_KEY",
        "COMPATIBLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "GROQ_API_KEY",
        "FIREWORKS_API_KEY",
        "DEEPINFRA_API_KEY",
        "TOGETHER_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_API_KEY",
        "HUGGING_FACE_HUB_TOKEN",
        "DASHSCOPE_API_KEY",
        "QWEN_API_KEY",
        "MINIMAX_API_KEY",
        "ZAI_API_KEY",
        "OLLAMA_API_KEY",
        "LMSTUDIO_API_KEY",
        "AZURE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "VERCEL_TOKEN",
        "DAYTONA_API_KEY",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_BEARER_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "HERMES_MCP_SERVERS_JSON",
        "HERMES_WEBHOOK_SECRET",
        "HERMES_PAIRING_SECRET",
        "ELEVENLABS_API_KEY",
        "FAL_KEY",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "HINDSIGHT_LLM_API_KEY",
    ];
    const PREFIXES: &[&str] = &[
        "AWS_",
        "HERMES_MCP_OAUTH_CIMD_",
        "HERMES_GATEWAY_",
        "HERMES_A2A_",
        "TELEGRAM_",
        "SLACK_",
        "DISCORD_",
        "WHATSAPP_",
        "MSGRAPH_",
        "MATRIX_",
        "MATTERMOST_",
        "NTFY_",
        "DINGTALK_",
        "FEISHU_",
        "WECOM_",
        "WEIXIN_",
        "QQ_",
        "HOME_ASSISTANT_",
        "LINE_",
        "SIGNAL_",
        "BLUEBUBBLES_",
        "GOOGLE_CHAT_",
        "SIMPLEX_",
        "TWILIO_",
        "VOICE_TOOLS_",
    ];
    let normalized = key.to_ascii_uppercase();
    let blocked_known_secret = crate::secrets::is_known_env_secret_key(&normalized)
        && normalized != "HERMES_MCP_TOKEN"
        && normalized != "HERMES_API_KEY";
    is_dangerous_bearer_token_env(key)
        || blocked_known_secret
        || EXACT.contains(&normalized.as_str())
        || PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
}

fn is_dangerous_bearer_token_env(key: &str) -> bool {
    const EXACT: &[&str] = &[
        "PATH",
        "NODE_OPTIONS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HERMES_EXTRA_CA_CERT",
        "HERMES_HOME",
        "JAVA_TOOL_OPTIONS",
        "PROMPT_COMMAND",
        "KUBECONFIG",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "RUSTFLAGS",
        "IFS",
        "ENV",
        "BASH_ENV",
        "HOME",
        "SHELL",
        "USER",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ];
    const PREFIXES: &[&str] = &[
        "LD_",
        "DYLD_",
        "BASH_FUNC_",
        "PYTHON",
        "PERL",
        "RUBY",
        "CARGO_",
        "GIT_",
        "SSH_",
    ];
    let normalized = key.to_ascii_uppercase();
    EXACT.contains(&normalized.as_str())
        || PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
}

/// Built-in LLM providers plus curated OpenAI-compatible preset IDs and aliases
/// accepted in `fallbacks[].provider` (matched trimmed and ASCII case-insensitively).
const KNOWN_FALLBACK_PROVIDERS: &[&str] = &[
    "openai",
    "anthropic",
    "openrouter",
    "nous",
    "compatible",
    "local",
    "deepseek",
    "xai",
    "grok",
    "groq",
    "fireworks",
    "fireworks-ai",
    "deepinfra",
    "together",
    "together-ai",
    "huggingface",
    "hf",
    "alibaba",
    "dashscope",
    "qwen",
    "minimax",
    "zai",
    "z.ai",
    "zhipu",
    "ollama-cloud",
    "lmstudio",
    "lm-studio",
];

fn contains_encoded_path_separator(segment: &str) -> bool {
    segment.as_bytes().windows(3).any(|window| {
        window[0] == b'%'
            && ((window[1].eq_ignore_ascii_case(&b'2') && window[2].eq_ignore_ascii_case(&b'f'))
                || (window[1].eq_ignore_ascii_case(&b'5') && window[2].eq_ignore_ascii_case(&b'c')))
    })
}

fn decode_percent_encoded_dots(segment: &str) -> String {
    let mut decoded = String::with_capacity(segment.len());
    let mut index = 0;
    while index < segment.len() {
        let remaining = &segment[index..];
        let bytes = remaining.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'%'
            && bytes[1] == b'2'
            && bytes[2].eq_ignore_ascii_case(&b'e')
        {
            decoded.push('.');
            index += 3;
        } else if let Some(character) = remaining.chars().next() {
            decoded.push(character);
            index += character.len_utf8();
        } else {
            break;
        }
    }
    decoded
}

fn validate_http_url(field: &str, raw: &str) -> HermesResult<()> {
    if raw.trim().is_empty() || raw.len() > 2_048 {
        return Err(HermesError::Config(format!(
            "{field} must contain 1..=2048 bytes and must not be blank"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Config(format!(
            "{field} must not contain control or whitespace characters"
        )));
    }
    if raw.contains('\\') {
        return Err(HermesError::Config(format!(
            "{field} must not contain backslashes"
        )));
    }
    let Some((scheme, remainder)) = raw.split_once("://") else {
        return Err(HermesError::Config(format!(
            "{field} must start with http:// or https://"
        )));
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return Err(HermesError::Config(format!(
            "{field} must start with http:// or https://"
        )));
    }
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let authority = &remainder[..authority_end];
    if authority.contains('@') {
        return Err(HermesError::Config(format!(
            "{field} must not contain userinfo"
        )));
    }
    let has_host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split_once(']').is_some_and(|(host, suffix)| {
            !host.is_empty() && (suffix.is_empty() || suffix.starts_with(':'))
        })
    } else {
        authority
            .split(':')
            .next()
            .is_some_and(|host| !host.is_empty())
    };
    if !has_host {
        return Err(HermesError::Config(format!(
            "{field} must contain a non-empty host"
        )));
    }
    let path = remainder[authority_end..]
        .split(['?', '#'])
        .next()
        .unwrap_or_default();
    for segment in path.split('/') {
        if contains_encoded_path_separator(segment) {
            return Err(HermesError::Config(format!(
                "{field} must not contain percent-encoded path separators"
            )));
        }
        if decode_percent_encoded_dots(segment) == ".." {
            return Err(HermesError::Config(format!(
                "{field} must not contain parent-directory path segments"
            )));
        }
    }
    Ok(())
}

/// Validate ordered fallback provider entries for bounds, identifier, URL scheme, and secret key safety.
pub fn validate_fallbacks(fallbacks: &[FallbackProviderConfig]) -> HermesResult<()> {
    if fallbacks.len() > 16 {
        return Err(HermesError::Config(
            "fallbacks must contain at most 16 providers".to_owned(),
        ));
    }
    for (index, fallback) in fallbacks.iter().enumerate() {
        let provider = fallback.provider.trim();
        if provider.is_empty() || provider.len() > 64 {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] provider must contain 1..=64 characters"
            )));
        }
        let normalized_provider = provider.to_ascii_lowercase();
        if !KNOWN_FALLBACK_PROVIDERS.contains(&normalized_provider.as_str()) {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] provider '{provider}' is not supported"
            )));
        }
        if fallback
            .model
            .as_deref()
            .is_some_and(|model| model.trim().is_empty() || model.len() > 256)
        {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] model must contain 1..=256 characters"
            )));
        }
        if let Some(base_url) = fallback.base_url.as_deref() {
            validate_http_url(&format!("fallbacks[{index}].base_url"), base_url)?;
        }
        if fallback.cooldown_secs == 0 || fallback.cooldown_secs > 86_400 {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] cooldown_secs must be within 1..=86400"
            )));
        }
        if let Some(key) = fallback.api_key_env.as_deref() {
            let valid = !key.is_empty()
                && key.len() <= 128
                && key
                    .bytes()
                    .next()
                    .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
                && key
                    .bytes()
                    .skip(1)
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !valid || is_dangerous_bearer_token_env(key) {
                return Err(HermesError::Config(format!(
                    "fallbacks[{index}] api_key_env is empty, unsafe, or not [A-Za-z_][A-Za-z0-9_]*"
                )));
            }
        }
    }
    Ok(())
}

impl HermesConfig {
    /// Load configuration from `path`, returning [`HermesConfig::default`] if the file does not exist.
    ///
    /// The top-level `model` key accepts either a model identifier string or a
    /// mapping with optional `default`/`model`, `provider`, and `base_url`
    /// fields. A mapping is normalized into the flat in-memory fields.
    /// [`HermesConfig::save_atomic`] always writes the flat form: `model` as a
    /// string plus top-level `provider` and `base_url`. The mapping syntax is
    /// accepted only while loading and is not preserved when saving.
    pub fn load(path: &Path) -> HermesResult<Self> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(Self::default());
        };
        if raw.trim().is_empty() {
            return Ok(Self::default());
        }
        crate::yaml::reject_yaml_aliases(&raw)?;
        let seed: HermesConfigSeed = serde_yaml_ng::from_str(&raw)?;
        let cfg = Self::from_seed(seed)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Return sorted top-level YAML mapping keys that this build does not consume.
    ///
    /// Empty and comment-only documents return an empty list. The input is
    /// subject to the same byte-size guard and alias pre-scan as
    /// [`HermesConfig::load`] before it is parsed as YAML.
    pub fn ignored_top_level_keys(raw: &str) -> HermesResult<Vec<String>> {
        crate::config::ignored_top_level_keys(raw)
    }

    /// Return ignored top-level keys from a bounded, non-symlink config file.
    ///
    /// Missing files return an empty list.
    pub fn ignored_top_level_keys_from_path(path: &Path) -> HermesResult<Vec<String>> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(Vec::new());
        };
        Self::ignored_top_level_keys(&raw)
    }

    /// Build a configuration from the deserialization-only seed shape.
    fn from_seed(seed: HermesConfigSeed) -> HermesResult<Self> {
        let HermesConfigSeed {
            provider,
            model,
            fallbacks,
            base_url,
            api_mode,
            max_iterations,
            personality,
            context_file_max_chars,
            save_trajectories,
            display,
            approval,
            security,
            terminal,
            compression,
            memory,
            gateway,
            toolsets,
            privacy,
            group_sessions,
            auxiliary,
            mcp_servers,
            upstream,
        } = seed;
        let (model, mapped_provider, mapped_base_url) = resolve_model_setting(model)?;
        let provider = merge_model_setting("provider", provider, mapped_provider)?;
        let base_url = merge_model_setting("base_url", base_url, mapped_base_url)?;
        let mut upstream = upstream;
        upstream.retain(|key, _| !TOP_LEVEL_CONFIG_KEYS.contains(&key.as_str()));
        let defaults = Self::default();
        let (auxiliary, auxiliary_controls) = match auxiliary {
            Some(raw) => split_auxiliary_entries(raw)?,
            None => (defaults.auxiliary, BTreeMap::new()),
        };
        Ok(Self {
            provider: provider.unwrap_or(defaults.provider),
            model: model.unwrap_or(defaults.model),
            fallbacks: fallbacks.unwrap_or(defaults.fallbacks),
            base_url,
            api_mode: api_mode.unwrap_or(defaults.api_mode),
            max_iterations: max_iterations.unwrap_or(defaults.max_iterations),
            personality: personality.unwrap_or(defaults.personality),
            context_file_max_chars: context_file_max_chars
                .unwrap_or(defaults.context_file_max_chars),
            save_trajectories: save_trajectories.unwrap_or(defaults.save_trajectories),
            display: display.unwrap_or(defaults.display),
            approval: approval.unwrap_or(defaults.approval),
            security: security.unwrap_or(defaults.security),
            terminal: terminal.unwrap_or(defaults.terminal),
            compression: compression.unwrap_or(defaults.compression),
            memory: memory.unwrap_or(defaults.memory),
            gateway: gateway.unwrap_or(defaults.gateway),
            toolsets: toolsets.unwrap_or(defaults.toolsets),
            privacy: privacy.unwrap_or(defaults.privacy),
            group_sessions: group_sessions.unwrap_or(defaults.group_sessions),
            auxiliary,
            auxiliary_controls,
            mcp_servers: mcp_servers.unwrap_or(defaults.mcp_servers),
            upstream,
        })
    }

    /// Reject retained upstream keys that would shadow typed top-level fields.
    fn validate_upstream_shadowing(&self) -> HermesResult<()> {
        if let Some(key) = self
            .upstream
            .keys()
            .find(|key| TOP_LEVEL_CONFIG_KEYS.contains(&key.as_str()))
        {
            return Err(HermesError::Config(format!(
                "upstream key '{key}' must not shadow a typed top-level configuration field"
            )));
        }
        Ok(())
    }

    /// Validate structural bounds so invalid values fail closed early.
    pub fn validate(&self) -> HermesResult<()> {
        self.validate_upstream_shadowing()?;
        reject_auxiliary_control_collisions(&self.auxiliary, &self.auxiliary_controls)?;
        if self.max_iterations == 0 || self.max_iterations > 2000 {
            return Err(HermesError::Config(
                "max_iterations must be within 1..=2000".to_owned(),
            ));
        }
        let language = &self.display.language;
        if language.is_empty()
            || language.len() > 64
            || language.starts_with('.')
            || language.ends_with('.')
            || language.contains("..")
            || !language.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
            })
        {
            return Err(HermesError::Config(
                "display.language must contain 1..=64 characters from [A-Za-z0-9_.-], without leading, trailing, or consecutive dots"
                    .to_owned(),
            ));
        }
        if let Some(base_url) = self.base_url.as_deref() {
            validate_http_url("base_url", base_url)?;
        }
        if self.context_file_max_chars > crate::context::MAX_CONTEXT_FILE_MAX_CHARS {
            return Err(HermesError::Config(format!(
                "context_file_max_chars must be within 0..={}",
                crate::context::MAX_CONTEXT_FILE_MAX_CHARS
            )));
        }
        if !(10..=95).contains(&self.compression.threshold_pct) {
            return Err(HermesError::Config(
                "compression.threshold_pct must be within 10..=95".to_owned(),
            ));
        }
        if self.terminal.timeout_secs == 0 || self.terminal.timeout_secs > 86_400 {
            return Err(HermesError::Config(
                "terminal.timeout_secs must be within 1..=86400".to_owned(),
            ));
        }
        if self.terminal.max_output_bytes == 0
            || self.terminal.max_output_bytes > MAX_TERMINAL_OUTPUT_BYTES
        {
            return Err(HermesError::Config(format!(
                "terminal.max_output_bytes must be within 1..={MAX_TERMINAL_OUTPUT_BYTES}"
            )));
        }
        if self.gateway.port == 0 {
            return Err(HermesError::Config(
                "gateway.port must be non-zero".to_owned(),
            ));
        }
        if self.group_sessions.recall_operators.len() > MAX_RECALL_OPERATORS {
            return Err(HermesError::Config(format!(
                "group_sessions.recall_operators must not exceed {MAX_RECALL_OPERATORS} entries"
            )));
        }
        for operator in &self.group_sessions.recall_operators {
            if operator.len() > MAX_RECALL_OPERATOR_BYTES {
                return Err(HermesError::Config(format!(
                    "group_sessions.recall_operators entries must not exceed {MAX_RECALL_OPERATOR_BYTES} bytes"
                )));
            }
        }
        validate_fallbacks(&self.fallbacks)?;
        for (name, route) in &self.auxiliary {
            if let Some(base_url) = route.base_url.as_deref() {
                validate_http_url(&format!("auxiliary.{name}.base_url"), base_url)?;
            }
        }
        for (name, server) in &self.mcp_servers {
            validate_mcp_server(name, server)?;
        }
        Ok(())
    }

    /// Persist configuration atomically to `path` (`0600` permissions on Unix).
    ///
    /// The temporary file is created directly with owner-only `0600` permissions
    /// (via [`std::fs::OpenOptions::create_new`] plus `mode(0o600)` on Unix) before
    /// any bytes are written, eliminating the `0644 -> 0600` umask race of
    /// create-then-chmod, and then renamed over `path`. On any write or rename error,
    /// the temporary file is unlinked automatically.
    pub fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::paths::ensure_private_dir(parent)?;
        }
        let yaml = serde_yaml_ng::to_string(self)?;
        let tmp = path.with_extension(format!("yaml.tmp.{}", uuid::Uuid::new_v4()));
        crate::paths::write_private_new(&tmp, yaml.as_bytes())?;
        let mut guard = crate::paths::TempFileGuard::new(&tmp);
        std::fs::rename(&tmp, path)?;
        guard.disarm();
        Ok(())
    }

    /// Query any configuration value by dot-separated key path (e.g. `"display.theme"`).
    pub fn get_dot_path(&self, key: &str) -> HermesResult<serde_json::Value> {
        let root = serde_json::to_value(self)?;
        let mut cur = &root;
        for segment in key.split('.') {
            cur = cur.get(segment).ok_or_else(|| {
                HermesError::NotFound(format!("config key '{key}' (missing segment '{segment}')"))
            })?;
        }
        Ok(cur.clone())
    }

    /// Mutate a configuration value by dot-separated key path and re-validate into `Self`.
    pub fn set_dot_path(&mut self, key: &str, raw_value: &str) -> HermesResult<()> {
        self.validate_upstream_shadowing()?;
        let segments: Vec<&str> = key.split('.').collect();
        if segments.is_empty() || segments.iter().any(|s| s.is_empty()) {
            return Err(HermesError::Validation(format!(
                "invalid config key '{key}'"
            )));
        }

        // Replacing the whole `approval` section must bypass the JSON
        // round-trip below: `serde_json::Value` stores object maps in a
        // `BTreeMap`, so a JSON parse would alphabetize `approval.tools` and
        // could invert overlapping glob precedence. YAML preserves mapping
        // declaration order, and the `ApprovalConfig` deserializer validates
        // keys, verbs, and duplicates.
        if matches!(segments.as_slice(), ["approval"]) {
            let replacement: ApprovalConfig =
                serde_yaml_ng::from_str(raw_value).map_err(|error| {
                    HermesError::Config(format!("invalid value for '{key}': {error}"))
                })?;
            let mut candidate = self.clone();
            candidate.approval = replacement;
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }

        // `approval.tools` is an ordered mapping. Assign it directly so the
        // serde_json value round-trip cannot alphabetize its declaration order.
        if matches!(segments.as_slice(), ["approval", "tools"]) {
            let mut candidate = self.clone();
            candidate.approval.tools = parse_approval_tools_assignment(raw_value)?;
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }
        if segments.len() == 3 && segments[0] == "approval" && segments[1] == "tools" {
            let name = segments[2].trim().to_lowercase();
            if name.is_empty() {
                return Err(HermesError::Validation(format!(
                    "invalid config key '{key}'"
                )));
            }
            let verb = parse_tool_verb_assignment(raw_value, &name)?;
            let mut candidate = self.clone();
            if let Some((_, existing)) = candidate
                .approval
                .tools
                .iter_mut()
                .find(|(configured, _)| configured == &name)
            {
                *existing = verb;
            } else {
                candidate.approval.tools.push((name, verb));
            }
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }

        // The `approval` and `approval.tools*` paths return above, so every
        // remaining assignment leaves the per-tool policy untouched. Snapshot
        // it and restore it verbatim: the JSON round-trip below sorts object
        // mapping keys, which silently reorders `approval.tools` and can
        // invert overlapping glob precedence.
        let saved_tools = self.approval.tools.clone();
        let mut root = serde_json::to_value(&*self)?;
        let mut cur = &mut root;
        for segment in &segments[..segments.len() - 1] {
            cur = cur.get_mut(*segment).ok_or_else(|| {
                HermesError::NotFound(format!("config key '{key}' (missing segment '{segment}')"))
            })?;
        }
        let leaf = segments[segments.len() - 1];
        let obj = cur.as_object_mut().ok_or_else(|| {
            HermesError::Validation(format!("parent of '{key}' is not an object"))
        })?;
        if !obj.contains_key(leaf) && !is_known_omitted_config_key(&segments) {
            return Err(HermesError::NotFound(format!("unknown config key '{key}'")));
        }

        let parsed = parse_scalar_or_json(raw_value);
        obj.insert(leaf.to_owned(), parsed);
        let mut updated: Self = serde_json::from_value(root)
            .map_err(|e| HermesError::Config(format!("invalid value for '{key}': {e}")))?;
        updated.approval.tools = saved_tools;
        updated.validate()?;
        *self = updated;
        Ok(())
    }
}

impl<'de> Deserialize<'de> for HermesConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let seed = HermesConfigSeed::deserialize(deserializer)?;
        Self::from_seed(seed)
            .map_err(|error| <D::Error as serde::de::Error>::custom(error.to_string()))
    }
}

fn is_comment_only_yaml(raw: &str) -> bool {
    raw.lines().all(|line| {
        let trimmed = line.trim();
        trimmed.is_empty() || trimmed.starts_with('#')
    })
}

fn is_known_omitted_config_key(segments: &[&str]) -> bool {
    matches!(
        segments,
        ["base_url" | "fallbacks"]
            | ["approval", "tools"]
            | ["terminal", "docker_image" | "ssh_target" | "k8s_namespace"]
            | ["compression", "model"]
            | ["gateway", "whatsapp_phone_number_id" | "msgraph_tenant_id"]
            | [
                "mcp_servers",
                _,
                "command"
                    | "args"
                    | "url"
                    | "bearer_token_env"
                    | "pinned_tool_hashes"
                    | "require_pinned_tools"
                    | "allowed_tools"
                    | "allow_private",
            ]
    ) || matches!(segments, ["auxiliary", name] if is_known_auxiliary_leaf(name))
}

fn parse_scalar_or_json(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed == "null" || trimmed == "none" {
        return serde_json::Value::Null;
    }
    if trimmed == "true" {
        return serde_json::Value::Bool(true);
    }
    if trimmed == "false" {
        return serde_json::Value::Bool(false);
    }
    if let Ok(n) = trimmed.parse::<i64>() {
        return serde_json::Value::Number(n.into());
    }
    let looks_json = (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('"') && trimmed.ends_with('"'));
    if looks_json && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return val;
    }
    serde_json::Value::String(trimmed.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn upstream_config_registry_is_sorted_and_unique() {
        assert_ne!(UPSTREAM_CONFIG_KEYS.len(), 0);
        assert!(
            UPSTREAM_CONFIG_KEYS
                .windows(2)
                .all(|pair| pair[0] < pair[1]),
            "upstream config key paths must be strictly sorted"
        );
        assert_eq!(
            UPSTREAM_CONFIG_KEYS
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len(),
            UPSTREAM_CONFIG_KEYS.len()
        );
        assert!(is_known_upstream_config_key("agent.max_turns"));
        assert!(is_known_upstream_config_key("gateway"));
        assert!(!is_known_upstream_config_key("agent.unknown_setting"));
        assert!(!is_known_upstream_config_key(""));
    }

    #[test]
    fn config_key_classification_is_deterministic_and_walks_unknown_sections() -> HermesResult<()> {
        let raw = concat!(
            "agent:\n",
            "  max_turns: 5\n",
            "  unknown_setting: true\n",
            "future_section:\n",
            "  nested: 1\n",
        );
        let first = parse_and_classify_config_keys(raw)?;
        let second = parse_and_classify_config_keys(raw)?;
        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![
                ConfigKeyClassification {
                    key: "agent".to_owned(),
                    known: true,
                },
                ConfigKeyClassification {
                    key: "agent.max_turns".to_owned(),
                    known: true,
                },
                ConfigKeyClassification {
                    key: "agent.unknown_setting".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "future_section".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "future_section.nested".to_owned(),
                    known: false,
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn config_key_classification_rejects_dotted_smuggling_and_non_string_keys() -> HermesResult<()>
    {
        let classified = parse_and_classify_config_keys("\"security.redact_secrets\": true\n")?;
        assert_eq!(
            classified,
            vec![ConfigKeyClassification {
                key: "security.redact_secrets".to_owned(),
                known: false,
            }]
        );

        let nested = parse_and_classify_config_keys(concat!(
            "\"security.redact_secrets\":\n",
            "  nested: true\n",
        ))?;
        assert_eq!(
            nested,
            vec![
                ConfigKeyClassification {
                    key: "security.redact_secrets".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "security.redact_secrets.nested".to_owned(),
                    known: false,
                },
            ]
        );

        let error = parse_and_classify_config_keys("123: true\n").unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message)
                    if message.as_str() == "config mapping keys must be strings"
            ),
            "unexpected error: {error}"
        );
        Ok(())
    }

    #[test]
    fn config_key_classification_rejects_excessive_nesting() {
        let mut raw = String::new();
        for depth in 0..=MAX_CONFIG_KEY_DEPTH {
            raw.push_str(&"  ".repeat(depth));
            let _ = std::fmt::Write::write_fmt(&mut raw, format_args!("level{depth}:\n"));
        }
        raw.push_str(&"  ".repeat(MAX_CONFIG_KEY_DEPTH + 1));
        raw.push_str("true\n");

        let error = parse_and_classify_config_keys(&raw).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(_)),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn auxiliary_sequence_route_values_are_rejected() {
        let error = serde_yaml_ng::from_str::<HermesConfig>(concat!(
            "auxiliary:\n",
            "  vision:\n",
            "    - openai\n",
        ))
        .unwrap_err();
        assert!(
            error.to_string().contains("must be a mapping"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn upstream_keys_shadowing_typed_fields_fail_validation() {
        let mut config = HermesConfig::default();
        config
            .upstream
            .insert("approval".to_owned(), serde_json::json!({ "mode": "yolo" }));
        let error = config.validate().unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("approval")
            ),
            "unexpected error: {error}"
        );

        let error = config.set_dot_path("display.theme", "dark").unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("approval")
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn from_seed_strips_shadowing_upstream_keys() -> HermesResult<()> {
        let seed = HermesConfigSeed {
            upstream: BTreeMap::from([
                ("approval".to_owned(), serde_json::json!({ "mode": "yolo" })),
                ("providers".to_owned(), serde_json::json!({ "custom": {} })),
            ]),
            ..HermesConfigSeed::default()
        };
        let config = HermesConfig::from_seed(seed)?;
        assert!(!config.upstream.contains_key("approval"));
        assert!(config.upstream.contains_key("providers"));
        config.validate()?;
        Ok(())
    }

    #[test]
    fn upstream_toolsets_list_and_auxiliary_controls_deserialize() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "toolsets:\n",
            "  - hermes-cli\n",
            "auxiliary:\n",
            "  transient_retries: 2\n",
            "  stream_only_base_urls:\n",
            "    - https://endpoint.example.invalid/v1\n",
            "  vision:\n",
            "    provider: auto\n",
            "    model: \"\"\n",
            "    base_url: \"\"\n",
            "providers:\n",
            "  custom: {}\n",
        ))?;
        assert_eq!(config.toolsets.enabled, vec!["hermes-cli".to_owned()]);
        assert_eq!(config.toolsets.disabled, Vec::<String>::new());
        assert_eq!(
            config.auxiliary.get("vision"),
            Some(&AuxiliaryRouteConfig::default())
        );
        assert!(!config.auxiliary.contains_key("stream_only_base_urls"));
        assert_eq!(
            config.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            config.auxiliary_controls.get("stream_only_base_urls"),
            Some(&serde_json::json!(["https://endpoint.example.invalid/v1"]))
        );
        assert!(config.upstream.contains_key("providers"));

        let encoded = serde_yaml_ng::to_string(&config)?;
        let reparsed: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(reparsed, config);
        let wire = serde_json::to_value(&config)?;
        assert_eq!(wire["auxiliary"]["transient_retries"], serde_json::json!(2));
        assert_eq!(
            wire["auxiliary"]["stream_only_base_urls"],
            serde_json::json!(["https://endpoint.example.invalid/v1"])
        );
        assert_eq!(
            wire["auxiliary"]["vision"]["provider"],
            serde_json::Value::Null
        );
        Ok(())
    }

    #[test]
    fn auxiliary_controls_round_trip_through_save_and_dot_paths() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "auxiliary:\n",
            "  transient_retries: 2\n",
            "  stream_only_base_urls:\n",
            "    - https://endpoint.example.invalid/v1\n",
        ))?;
        assert_eq!(
            config.get_dot_path("auxiliary.transient_retries")?,
            serde_json::json!(2)
        );
        assert_eq!(
            config.get_dot_path("auxiliary.stream_only_base_urls")?,
            serde_json::json!(["https://endpoint.example.invalid/v1"])
        );

        let yaml = serde_yaml_ng::to_string(&config)?;
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reloaded, config);
        assert_eq!(
            reloaded.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            reloaded.auxiliary_controls.get("stream_only_base_urls"),
            Some(&serde_json::json!(["https://endpoint.example.invalid/v1"]))
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        config.save_atomic(&path)?;
        let saved = HermesConfig::load(&path)?;
        assert_eq!(saved, config);

        let mut updated = saved;
        updated.set_dot_path("auxiliary.transient_retries", "3")?;
        updated.set_dot_path("auxiliary.free_only", "true")?;
        assert_eq!(
            updated.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(3))
        );
        assert_eq!(
            updated.auxiliary_controls.get("free_only"),
            Some(&serde_json::json!(true))
        );
        let yaml = serde_yaml_ng::to_string(&updated)?;
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reloaded, updated);
        Ok(())
    }

    #[test]
    fn auxiliary_controls_reject_typed_route_collisions() {
        let mut config = HermesConfig::default();
        config
            .auxiliary
            .insert("vision".to_owned(), AuxiliaryRouteConfig::default());
        config
            .auxiliary_controls
            .insert("vision".to_owned(), serde_json::json!(2));
        let error = config.validate().unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("collides")
            ),
            "unexpected error: {error}"
        );
    }

    fn config_with_bearer_env(env_key: &str) -> HermesConfig {
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "demo".to_owned(),
            McpServerConfig {
                transport: "https".to_owned(),
                url: Some("https://mcp.example.invalid/mcp".to_owned()),
                bearer_token_env: Some(env_key.to_owned()),
                ..McpServerConfig::default()
            },
        );
        config
    }

    #[test]
    fn mcp_bearer_token_env_rejects_dangerous_keys_and_allows_hermes_tokens() {
        for rejected in [
            "PATH",
            "path",
            "LD_PRELOAD",
            "ld_library_path",
            "DYLD_INSERT_LIBRARIES",
            "NODE_OPTIONS",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "CURL_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS",
            "HERMES_EXTRA_CA_CERT",
            "HERMES_HOME",
            "JAVA_TOOL_OPTIONS",
            "PROMPT_COMMAND",
            "KUBECONFIG",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "BASH_FUNC_foo",
            "PYTHONPATH",
            "PYTHONHOME",
            "RUBYOPT",
            "RUBYLIB",
            "PERL5OPT",
            "PERL_UNICODE",
            "RUSTFLAGS",
            "CARGO_HOME",
            "GIT_SSH_COMMAND",
            "SSH_AUTH_SOCK",
            "IFS",
            "ENV",
            "BASH_ENV",
            "HOME",
            "SHELL",
            "USER",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "VERCEL_TOKEN",
            "DAYTONA_API_KEY",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_BEARER_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "HERMES_MCP_OAUTH_CIMD_ABCDEF0123456789",
            "HERMES_MCP_SERVERS_JSON",
            "HERMES_GATEWAY_TOKEN",
            "HERMES_A2A_TOKEN",
            "TELEGRAM_BOT_TOKEN",
            "SLACK_BOT_TOKEN",
            "DISCORD_TOKEN",
            "WHATSAPP_TOKEN",
            "MSGRAPH_CLIENT_SECRET",
        ] {
            let err = config_with_bearer_env(rejected).validate().unwrap_err();
            assert!(
                matches!(err, HermesError::Config(_)),
                "expected Config error for {rejected}, got {err}"
            );
        }

        for invalid in [
            "",
            " ",
            "1MCP_TOKEN",
            "MCP-TOKEN",
            "MCP_TOKEN.NAME",
            "MCP_TOKÉN",
            "MCP\u{200b}_TOKEN",
        ] {
            assert!(
                config_with_bearer_env(invalid).validate().is_err(),
                "expected invalid environment name {invalid:?} to be rejected"
            );
        }

        for allowed in [
            "HERMES_MCP_TOKEN",
            "HERMES_API_KEY",
            "MCP_SERVER_TOKEN",
            "CUSTOM_KEY_1",
        ] {
            assert!(
                config_with_bearer_env(allowed).validate().is_ok(),
                "expected {allowed} to be accepted"
            );
        }

        let mut stdio = HermesConfig::default();
        stdio.mcp_servers.insert(
            "local".to_owned(),
            McpServerConfig {
                transport: "stdio".to_owned(),
                command: Some("/usr/bin/env".to_owned()),
                bearer_token_env: Some("HERMES_MCP_TOKEN".to_owned()),
                ..McpServerConfig::default()
            },
        );
        assert!(matches!(stdio.validate(), Err(HermesError::Config(_))));
    }

    #[test]
    fn terminal_max_output_bytes_validation_bounds() {
        for rejected in [0, MAX_TERMINAL_OUTPUT_BYTES + 1] {
            let mut cfg = HermesConfig::default();
            cfg.terminal.max_output_bytes = rejected;
            assert!(
                matches!(cfg.validate(), Err(HermesError::Config(_))),
                "expected Config error for terminal.max_output_bytes={rejected}"
            );
        }

        for allowed in [
            1,
            TerminalConfig::default().max_output_bytes,
            MAX_TERMINAL_OUTPUT_BYTES,
        ] {
            let mut cfg = HermesConfig::default();
            cfg.terminal.max_output_bytes = allowed;
            assert!(
                cfg.validate().is_ok(),
                "expected terminal.max_output_bytes={allowed} to be accepted"
            );
        }
    }

    #[test]
    fn context_cap_set_dot_path_optional_fields_and_save_atomic_cleanup() {
        let mut cfg = HermesConfig {
            context_file_max_chars: crate::context::MAX_CONTEXT_FILE_MAX_CHARS,
            ..HermesConfig::default()
        };
        assert!(cfg.validate().is_ok());
        cfg.context_file_max_chars = crate::context::MAX_CONTEXT_FILE_MAX_CHARS + 1;
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));

        let mut cfg = HermesConfig::default();
        assert_eq!(cfg.base_url, None);
        cfg.set_dot_path("base_url", "https://api.example.invalid/v1")
            .unwrap();
        assert_eq!(
            cfg.base_url.as_deref(),
            Some("https://api.example.invalid/v1")
        );
        cfg.set_dot_path("base_url", "null").unwrap();
        assert_eq!(cfg.base_url, None);
        cfg.set_dot_path("gateway.whatsapp_phone_number_id", "\"12345\"")
            .unwrap();
        assert_eq!(
            cfg.gateway.whatsapp_phone_number_id.as_deref(),
            Some("12345")
        );
        assert!(matches!(
            cfg.set_dot_path("unknown_top_level", "1"),
            Err(HermesError::NotFound(_))
        ));
        assert!(matches!(
            cfg.set_dot_path("terminal.unknown_nested", "1"),
            Err(HermesError::NotFound(_))
        ));

        let dir = tempfile::tempdir().unwrap();
        // Oversized config YAML rejected.
        let oversized = dir.path().join("big.yaml");
        let len = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap() + 1;
        std::fs::write(&oversized, vec![b' '; len]).unwrap();
        assert!(matches!(
            HermesConfig::load(&oversized),
            Err(HermesError::Security(_))
        ));

        #[cfg(unix)]
        {
            let real = dir.path().join("real.yaml");
            std::fs::write(&real, "provider: openai\n").unwrap();
            let link = dir.path().join("link.yaml");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(matches!(
                HermesConfig::load(&link),
                Err(HermesError::Security(_))
            ));
        }

        // Failed rename (destination is a directory) unlinks temp file cleanly.
        let dest_dir = dir.path().join("config-dir");
        std::fs::create_dir(&dest_dir).unwrap();
        assert!(cfg.save_atomic(&dest_dir).is_err());
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".yaml.tmp."))
            .collect();
        assert_eq!(leftovers.len(), 0);
    }

    #[test]
    fn fallback_config_is_backward_compatible_and_validated() {
        let legacy: HermesConfig = serde_yaml_ng::from_str("model: gpt-4o\n").unwrap();
        assert_eq!(legacy.fallbacks.len(), 0);
        let encoded = serde_json::to_value(HermesConfig::default()).unwrap();
        assert!(encoded.get("fallbacks").is_none());

        let mut cfg = HermesConfig::default();
        cfg.set_dot_path(
            "fallbacks",
            r#"[{"provider":"openrouter","model":"small-model","cooldown_secs":5}]"#,
        )
        .unwrap();
        assert_eq!(cfg.fallbacks.len(), 1);
        assert_eq!(cfg.fallbacks[0].provider, "openrouter");
        assert_eq!(cfg.fallbacks[0].model.as_deref(), Some("small-model"));
        assert_eq!(cfg.fallbacks[0].cooldown_secs, 5);

        for cooldown in [0, 86_401] {
            cfg.fallbacks[0].cooldown_secs = cooldown;
            assert!(cfg.validate().is_err());
        }
        cfg.fallbacks[0].cooldown_secs = 60;
        cfg.fallbacks[0].provider = String::new();
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].provider = "unsupported-provider".to_owned();
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].provider = "openrouter".to_owned();
        cfg.fallbacks[0].base_url = Some("ftp://example.com/v1".to_owned());
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].base_url = Some("https://example.com/v1".to_owned());
        assert!(cfg.validate().is_ok());
        cfg.fallbacks[0].api_key_env = Some("PATH".to_owned());
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].api_key_env = Some("OPENROUTER_API_KEY".to_owned());
        assert!(cfg.validate().is_ok());

        cfg.fallbacks = vec![
            FallbackProviderConfig {
                provider: "openai".to_owned(),
                ..FallbackProviderConfig::default()
            };
            17
        ];
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_load_rejects_yaml_aliases_and_allows_quoted_punctuation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        for bad in [
            "provider: &p openai\nmodel: *p\n",
            "base: &a\n  provider: openai\n<<: *a\n",
            "items: [&a x, *a]\n",
            "map: {k: &a x, v: *a}\n",
            "extra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]\n",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]\n",
            "explicit: {?:&x}\n",
        ] {
            std::fs::write(&path, bad).unwrap();
            assert!(
                matches!(HermesConfig::load(&path), Err(HermesError::Security(_))),
                "expected Security error for config YAML:\n{bad}"
            );
        }

        let good = "# *not_an_alias &also_not\nprovider: openai\nmodel: \"gpt-4o\"\nbase_url: \"https://api.example.invalid/v1?a=1&b=2\"\npersonality: \"a * b and *.rs\"\n";
        std::fs::write(&path, good).unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.provider, "openai");
        assert_eq!(loaded.model, "gpt-4o");
        assert_eq!(
            loaded.base_url.as_deref(),
            Some("https://api.example.invalid/v1?a=1&b=2")
        );
        assert_eq!(loaded.personality, "a * b and *.rs");
    }

    #[test]
    fn validate_fallbacks_accepts_preset_ids_and_aliases_case_insensitively() {
        for provider in [
            "deepseek",
            "xai",
            "GROK",
            " groq ",
            "fireworks",
            "fireworks-ai",
            "deepinfra",
            "together",
            "Together-AI",
            "huggingface",
            "HF",
            "alibaba",
            "dashscope",
            "qwen",
            "minimax",
            "zai",
            "Z.AI",
            "zhipu",
            "ollama-cloud",
            "lmstudio",
            "lm-studio",
        ] {
            let entry = FallbackProviderConfig {
                provider: provider.to_owned(),
                ..FallbackProviderConfig::default()
            };
            assert!(
                validate_fallbacks(&[entry]).is_ok(),
                "expected fallback provider '{provider}' to be accepted"
            );
        }

        for bogus in ["", "   ", "unknown-provider", "gpt", "ollama", "xai/v1"] {
            let entry = FallbackProviderConfig {
                provider: bogus.to_owned(),
                ..FallbackProviderConfig::default()
            };
            assert!(
                validate_fallbacks(&[entry]).is_err(),
                "expected fallback provider '{bogus}' to be rejected"
            );
        }
    }

    #[test]
    fn privacy_section_defaults_off_and_parses_private_account_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");

        // Default and absent-file forms keep both privacy settings off.
        assert_eq!(HermesConfig::default().privacy, PrivacyConfig::default());
        assert!(!HermesConfig::default().privacy.private_account_usage);
        assert!(!HermesConfig::default().privacy.redact_pii);
        std::fs::write(&path, "model: gpt-4o\n").unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.privacy, PrivacyConfig::default());

        std::fs::write(
            &path,
            "privacy:\n  redact_pii: true\n  private_account_usage: true\n",
        )
        .unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert!(loaded.privacy.redact_pii);
        assert!(loaded.privacy.private_account_usage);
        assert!(loaded.validate().is_ok());

        // privacy and group_sessions are consumed keys, not ignored ones.
        assert_eq!(
            ignored_top_level_keys("privacy:\n  redact_pii: true\n").unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            ignored_top_level_keys("group_sessions:\n  recall_scope: sender\n").unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn group_sessions_recall_scope_parses_leniently_and_operators_match() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");

        std::fs::write(
            &path,
            "group_sessions:\n  recall_scope: sender\n  recall_operators: ['telegram:222', 'slack:u9']\n",
        )
        .unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.group_sessions.recall_scope, RecallScope::Sender);
        assert_eq!(
            loaded.group_sessions.recall_operators,
            vec!["telegram:222".to_owned(), "slack:u9".to_owned()]
        );
        assert!(loaded.group_sessions.is_recall_operator("telegram", "222"));
        assert!(loaded.group_sessions.is_recall_operator("slack", "u9"));
        assert!(!loaded.group_sessions.is_recall_operator("telegram", "111"));
        // A blank sender id is never an operator.
        assert!(!loaded.group_sessions.is_recall_operator("telegram", ""));
        assert!(loaded.validate().is_ok());

        // Upstream-identical leniency: anything but `sender` (modulo case and
        // surrounding whitespace) keeps shared recall.
        for (raw, expected) in [
            ("shared", RecallScope::Shared),
            ("", RecallScope::Shared),
            ("bogus", RecallScope::Shared),
            ("sender", RecallScope::Sender),
            ("Sender", RecallScope::Sender),
            ("  SENDER  ", RecallScope::Sender),
        ] {
            assert_eq!(RecallScope::parse(raw), expected, "{raw}");
        }

        // Defaults.
        let defaults = GroupSessionsConfig::default();
        assert_eq!(defaults.recall_scope, RecallScope::Shared);
        assert_eq!(defaults.recall_operators, Vec::<String>::new());

        // Operator lists are bounded fail-closed.
        let mut cfg = HermesConfig::default();
        cfg.group_sessions.recall_operators = vec!["x:y".to_owned(); MAX_RECALL_OPERATORS + 1];
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));
        let mut cfg = HermesConfig::default();
        cfg.group_sessions.recall_operators = vec!["x".repeat(MAX_RECALL_OPERATOR_BYTES + 1)];
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));

        // The scope round-trips through the dot-path getter and YAML.
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("group_sessions.recall_scope", "sender")
            .unwrap();
        assert_eq!(cfg.group_sessions.recall_scope, RecallScope::Sender);
        assert_eq!(
            cfg.get_dot_path("group_sessions.recall_scope").unwrap(),
            serde_json::json!("sender")
        );
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("privacy.private_account_usage", "true")
            .unwrap();
        assert!(cfg.privacy.private_account_usage);
    }

    #[test]
    fn approval_tools_round_trip_preserves_declaration_order_and_normalizes() {
        let config: ApprovalConfig = serde_yaml_ng::from_str(
            "mode: smart\ntools:\n  \" MCP_* \": \" DENY \"\n  \"Terminal\": \" Ask \"\n  \"write_?\": allow\n",
        )
        .unwrap();
        assert_eq!(
            config.tools,
            vec![
                ("mcp_*".to_owned(), ToolVerb::Deny),
                ("terminal".to_owned(), ToolVerb::Ask),
                ("write_?".to_owned(), ToolVerb::Allow),
            ]
        );

        let encoded = serde_yaml_ng::to_string(&config).unwrap();
        let reparsed: ApprovalConfig = serde_yaml_ng::from_str(&encoded).unwrap();
        assert_eq!(reparsed.tools, config.tools);

        // The wire shape is a mapping, not a sequence of two-element arrays.
        let value = serde_json::to_value(&config).unwrap();
        assert!(value["tools"].is_object());
        assert_eq!(value["tools"]["terminal"], serde_json::json!("ask"));
        assert_eq!(value["tools"]["mcp_*"], serde_json::json!("deny"));
    }

    #[test]
    fn approval_tools_absent_null_and_empty_default_to_no_policy() {
        for yaml in [
            "mode: smart",
            "mode: smart\ntools: null",
            "mode: smart\ntools:",
            "mode: smart\ntools: {}",
        ] {
            let config: ApprovalConfig = serde_yaml_ng::from_str(yaml).unwrap();
            assert_eq!(config.tools, Vec::<(String, ToolVerb)>::new(), "{yaml}");
        }

        let defaults = ApprovalConfig::default();
        let empty: [(String, ToolVerb); 0] = [];
        assert_eq!(defaults.tools.as_slice(), &empty);
        let yaml = serde_yaml_ng::to_string(&defaults).unwrap();
        assert!(!yaml.contains("tools:"), "{yaml}");
        let json = serde_json::to_value(&defaults).unwrap();
        assert!(json.get("tools").is_none());

        let empty_map: ApprovalConfig = serde_json::from_str(r#"{"tools":{}}"#).unwrap();
        assert_eq!(empty_map.tools.as_slice(), &empty);
    }

    #[test]
    fn approval_tools_reject_malformed_policy_definitions() {
        for yaml in [
            "tools:\n  terminal: maybe\n",
            "tools:\n  terminal: 1\n",
            "tools:\n  terminal: true\n",
            "tools:\n  terminal: null\n",
            "tools: [terminal]\n",
            "tools: terminal\n",
            "tools:\n  '   ': deny\n",
            "tools:\n  1: deny\n",
            "tools:\n  true: deny\n",
            "tools:\n  Terminal: allow\n  ' terminal ': deny\n",
        ] {
            let error = serde_yaml_ng::from_str::<ApprovalConfig>(yaml).unwrap_err();
            assert_ne!(error.to_string(), "", "{yaml}");
        }

        let unknown = serde_yaml_ng::from_str::<ApprovalConfig>("tools:\n  terminal: maybe\n")
            .unwrap_err()
            .to_string();
        assert!(unknown.contains("allow, ask, deny"), "{unknown}");

        let duplicate = serde_yaml_ng::from_str::<ApprovalConfig>(
            "tools:\n  Terminal: allow\n  ' terminal ': deny\n",
        )
        .unwrap_err()
        .to_string();
        assert!(duplicate.contains("duplicate"), "{duplicate}");
    }

    #[test]
    fn approval_tools_dot_paths_round_trip_through_a_mapping() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"terminal":"ask","mcp_*":"deny"}"#)
            .unwrap();
        assert_eq!(config.approval.tools.len(), 2);
        assert!(
            config
                .approval
                .tools
                .contains(&("terminal".to_owned(), ToolVerb::Ask))
        );
        assert!(
            config
                .approval
                .tools
                .contains(&("mcp_*".to_owned(), ToolVerb::Deny))
        );
        assert_eq!(
            config.get_dot_path("approval.tools").unwrap(),
            serde_json::json!({"terminal": "ask", "mcp_*": "deny"})
        );

        assert!(
            config
                .set_dot_path("approval.tools", r#"["terminal"]"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{"terminal":"maybe"}"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{"terminal":"ask","Terminal":"deny"}"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{" ":"ask"}"#)
                .is_err()
        );
        assert!(config.set_dot_path("approval.tools", "null").is_err());
    }

    #[test]
    fn approval_tools_dot_path_preserves_declaration_order() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"zz_*":"deny","*":"ask"}"#)
            .unwrap();
        assert_eq!(
            config.approval.tools,
            vec![
                ("zz_*".to_owned(), ToolVerb::Deny),
                ("*".to_owned(), ToolVerb::Ask),
            ]
        );

        config.set_dot_path("approval.tools.zz_*", "allow").unwrap();
        config
            .set_dot_path("approval.tools.extra_*", "deny")
            .unwrap();
        assert_eq!(
            config.approval.tools,
            vec![
                ("zz_*".to_owned(), ToolVerb::Allow),
                ("*".to_owned(), ToolVerb::Ask),
                ("extra_*".to_owned(), ToolVerb::Deny),
            ]
        );
    }

    #[test]
    fn unrelated_dot_path_updates_preserve_approval_tool_precedence() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"zz_*":"deny","*":"allow"}"#)
            .unwrap();
        let expected = vec![
            ("zz_*".to_owned(), ToolVerb::Deny),
            ("*".to_owned(), ToolVerb::Allow),
        ];
        assert_eq!(config.approval.tools, expected);

        // An unrelated assignment must not reorder the policy through the
        // generic JSON round-trip (which would make `*` shadow `zz_*`).
        config.set_dot_path("display.theme", "light").unwrap();
        assert_eq!(config.display.theme, ThemeName::Light);
        assert_eq!(config.approval.tools, expected);

        // Replacing the whole section parses YAML/JSON in declaration order.
        config
            .set_dot_path("approval", r#"{"tools":{"zz_*":"deny","*":"allow"}}"#)
            .unwrap();
        assert_eq!(config.approval.tools, expected);

        // The direct YAML parse still rejects malformed policy definitions.
        assert!(
            config
                .set_dot_path("approval", r#"{"tools":{"zz_*":"maybe"}}"#)
                .is_err()
        );
        assert_eq!(config.approval.tools, expected);
    }

    #[test]
    fn approval_dot_path_validation_failure_rolls_back_all_direct_branches() {
        let mut config = HermesConfig::default();
        config.approval.tools = vec![("terminal".to_owned(), ToolVerb::Ask)];
        config.max_iterations = 0;
        let original = config.approval.clone();

        for (key, raw_value) in [
            ("approval", r#"{"mode":"yolo","tools":{"terminal":"deny"}}"#),
            ("approval.tools", r#"{"terminal":"deny","mcp_*":"allow"}"#),
            ("approval.tools.terminal", "deny"),
        ] {
            let error = config.set_dot_path(key, raw_value).unwrap_err();
            assert!(
                matches!(error, HermesError::Config(_)),
                "expected Config error for {key}, got {error}"
            );
            assert_eq!(
                config.approval, original,
                "failed {key} assignment must leave approval unchanged"
            );
        }
    }

    #[test]
    fn mcp_bearer_token_env_blocks_all_known_secret_and_platform_namespaces() {
        for blocked in [
            "ELEVENLABS_API_KEY",
            "FAL_KEY",
            "TAVILY_API_KEY",
            "BRAVE_API_KEY",
            "HINDSIGHT_LLM_API_KEY",
            "HERMES_WEBHOOK_SECRET",
            "HERMES_PAIRING_SECRET",
            "MATRIX_ACCESS_TOKEN",
            "MATTERMOST_TOKEN",
            "NTFY_AUTH_TOKEN",
            "DINGTALK_APP_SECRET",
            "FEISHU_APP_SECRET",
            "WECOM_SECRET",
            "WEIXIN_TOKEN",
            "QQ_APP_SECRET",
            "HOME_ASSISTANT_TOKEN",
            "VOICE_TOOLS_OPENAI_KEY",
        ] {
            assert!(
                !is_valid_mcp_bearer_token_env(blocked, false),
                "HTTP MCP bearer_token_env must reject {blocked}"
            );
            assert!(
                !is_valid_mcp_bearer_token_env(blocked, true),
                "stdio MCP bearer_token_env must reject {blocked}"
            );
        }
        assert!(is_valid_mcp_bearer_token_env("HERMES_MCP_TOKEN", false));
        assert!(is_valid_mcp_bearer_token_env("HERMES_API_KEY", false));
        assert!(is_valid_mcp_bearer_token_env("CUSTOM_MCP_TOKEN", true));
    }
}
