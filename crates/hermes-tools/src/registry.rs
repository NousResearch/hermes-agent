//! Deterministic registry, toolset filtering, and guarded tool execution.
//!
//! [`ToolRegistry`] stores tools by their stable names, exposes definitions in
//! sorted order for prompt-stable model calls, and applies the session approval
//! policy and secret redaction around every invocation.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hermes_core::{HermesResult, SecretScope, ToolsetsConfig};
use hermes_security::{ApprovalDecision, Redactor};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Canonical upstream tool-name aliases mapped to Rust builtin names.
///
/// Upstream providers and prompts sometimes refer to builtin tools by
/// translated names (for example `execute_code` for `code_execution`). Every
/// lookup path resolves these aliases to the registered Rust builtin name so
/// approval policy, session approvals, and interceptors always evaluate the
/// same canonical tool. Aliases never shadow a directly registered tool.
pub const CANONICAL_TOOL_ALIASES: &[(&str, &str)] = &[
    ("patch", "patch_file"),
    ("web_extract", "web_fetch"),
    ("execute_code", "code_execution"),
    ("image_generate", "image_generation"),
    ("video_generate", "video_generation"),
    ("text_to_speech", "speak"),
    ("todo_list", "todo"),
    ("cronjob_manage", "cronjob"),
    ("skills_list", "skills"),
    ("skill_manage", "skills"),
    ("browser_cdp", "browser"),
    ("browser_dialog", "browser"),
    ("browser_vault", "browser"),
    ("kanban_attach", "kanban"),
    ("kanban_attach_url", "kanban"),
    ("kanban_attachments", "kanban"),
    ("kanban_block", "kanban"),
    ("kanban_comment", "kanban"),
    ("kanban_complete", "kanban"),
    ("kanban_create", "kanban"),
    ("kanban_heartbeat", "kanban"),
    ("kanban_link", "kanban"),
    ("kanban_list", "kanban"),
    ("kanban_request_changes", "kanban"),
    ("kanban_request_review", "kanban"),
    ("kanban_show", "kanban"),
    ("kanban_unblock", "kanban"),
];

// Upstream bundles repeat the same resolved member sets, so each set is
// declared once and shared by every toolset name that carries it.
const UPSTREAM_CORE_BUNDLE_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "clarify",
    "computer_use",
    "cronjob_manage",
    "delegate_task",
    "execute_code",
    "image_generate",
    "kanban_attach",
    "kanban_attach_url",
    "kanban_attachments",
    "kanban_block",
    "kanban_comment",
    "kanban_complete",
    "kanban_create",
    "kanban_heartbeat",
    "kanban_link",
    "kanban_list",
    "kanban_request_changes",
    "kanban_request_review",
    "kanban_show",
    "kanban_unblock",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "text_to_speech",
    "todo_list",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_DISCORD_BUNDLE_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "clarify",
    "computer_use",
    "cronjob_manage",
    "delegate_task",
    "discord",
    "discord_admin",
    "execute_code",
    "image_generate",
    "kanban_attach",
    "kanban_attach_url",
    "kanban_attachments",
    "kanban_block",
    "kanban_comment",
    "kanban_complete",
    "kanban_create",
    "kanban_heartbeat",
    "kanban_link",
    "kanban_list",
    "kanban_request_changes",
    "kanban_request_review",
    "kanban_show",
    "kanban_unblock",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "text_to_speech",
    "todo_list",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_CODING_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "clarify",
    "delegate_task",
    "execute_code",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "todo_list",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_ACP_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "delegate_task",
    "execute_code",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "todo_list",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_API_SERVER_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
    "cronjob_manage",
    "delegate_task",
    "execute_code",
    "image_generate",
    "manage_connections",
    "memory",
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "session_search",
    "skill_manage",
    "skill_view",
    "skills_list",
    "terminal",
    "todo_list",
    "vision_analyze",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_DEBUGGING_TOOLS: &[&str] = &[
    "patch",
    "process_manage",
    "read_file",
    "search_files",
    "terminal",
    "web_extract",
    "web_search",
    "write_file",
];

const UPSTREAM_SAFE_TOOLS: &[&str] = &[
    "image_generate",
    "vision_analyze",
    "web_extract",
    "web_search",
];

const UPSTREAM_WEBHOOK_TOOLS: &[&str] = &["clarify", "vision_analyze", "web_extract", "web_search"];

/// Upstream toolset names mapped to the upstream tool names each enables.
///
/// Lists include tools reached through upstream `includes` and are sorted, so
/// membership checks do not walk nested toolsets. Only upstream toolsets with
/// at least one member implemented by this workspace are present.
pub const UPSTREAM_TOOLSETS: &[(&str, &[&str])] = &[
    ("web", &["web_extract", "web_search"]),
    ("search", &["web_search"]),
    ("image_gen", &["image_generate"]),
    ("vision", &["vision_analyze"]),
    ("video", &["video_analyze"]),
    (
        "video_gen",
        &["video_generate", "xai_video_edit", "xai_video_extend"],
    ),
    ("computer_use", &["computer_use"]),
    ("terminal", &["process_manage", "terminal"]),
    ("skills", &["skill_manage", "skill_view", "skills_list"]),
    (
        "browser",
        &[
            "browser_cdp",
            "browser_dialog",
            "browser_exec",
            "browser_vault",
        ],
    ),
    ("browser-cdp", &["browser_cdp", "browser_dialog"]),
    ("cronjob", &["cronjob_manage"]),
    (
        "file",
        &["patch", "read_file", "search_files", "write_file"],
    ),
    ("tts", &["text_to_speech"]),
    ("todo", &["todo_list"]),
    ("memory", &["memory"]),
    ("session_search", &["session_search"]),
    ("clarify", &["clarify"]),
    ("code_execution", &["execute_code"]),
    ("delegation", &["delegate_task"]),
    ("debugging", UPSTREAM_DEBUGGING_TOOLS),
    ("safe", UPSTREAM_SAFE_TOOLS),
    ("coding", UPSTREAM_CODING_TOOLS),
    ("hermes-acp", UPSTREAM_ACP_TOOLS),
    ("hermes-api-server", UPSTREAM_API_SERVER_TOOLS),
    ("hermes-cli", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-cron", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-telegram", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-discord", UPSTREAM_DISCORD_BUNDLE_TOOLS),
    ("hermes-whatsapp", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-slack", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-signal", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-bluebubbles", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-email", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-mattermost", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-matrix", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-sms", UPSTREAM_CORE_BUNDLE_TOOLS),
    ("hermes-webhook", UPSTREAM_WEBHOOK_TOOLS),
    ("hermes-gateway", UPSTREAM_DISCORD_BUNDLE_TOOLS),
];

const UPSTREAM_BROWSER_TOOLS: &[&str] = &[
    "browser_cdp",
    "browser_dialog",
    "browser_exec",
    "browser_vault",
];

const UPSTREAM_FILE_TOOLS: &[&str] = &["patch", "read_file", "search_files", "write_file"];

const UPSTREAM_KANBAN_TOOLS: &[&str] = &[
    "kanban_attach",
    "kanban_attach_url",
    "kanban_attachments",
    "kanban_block",
    "kanban_comment",
    "kanban_complete",
    "kanban_create",
    "kanban_heartbeat",
    "kanban_link",
    "kanban_list",
    "kanban_request_changes",
    "kanban_request_review",
    "kanban_show",
    "kanban_unblock",
];

const UPSTREAM_DESKTOP_UI_TOOLS: &[&str] = &[
    "annotate_preview",
    "close_terminal",
    "desktop_preview",
    "drive_preview",
    "focus_pane",
    "gui_tour",
    "react_to_message",
    "read_terminal",
    "read_window_below",
    "set_theme",
    "show_tip",
];

/// One static upstream toolset definition.
///
/// `direct_tools` and `includes` mirror the upstream `TOOLSETS` entry at the
/// pinned parity commit. Member lists are stored in ascending name order; the
/// resolver always returns a deduplicated, sorted view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ToolsetDefinition {
    /// Canonical lowercase toolset name.
    pub name: &'static str,
    /// Tool names directly owned by this toolset.
    pub direct_tools: &'static [&'static str],
    /// Toolset names whose resolved members are folded into this toolset.
    pub includes: &'static [&'static str],
    /// Session platforms this toolset exists for; empty when unrestricted.
    pub session_platforms: &'static [&'static str],
    /// Upstream `posture=True`: a per-session posture that re-lists shared core
    /// tools without owning them. Subtract-only selection must therefore use
    /// [`bundle_non_core_tools`] for posture toolsets.
    pub posture: bool,
}

const fn toolset(
    name: &'static str,
    direct_tools: &'static [&'static str],
    includes: &'static [&'static str],
    session_platforms: &'static [&'static str],
) -> ToolsetDefinition {
    ToolsetDefinition {
        name,
        direct_tools,
        includes,
        session_platforms,
        posture: false,
    }
}

/// Define an upstream `_ts(..., posture=True)` toolset.
///
/// Upstream marks only `coding` as a posture; it is auto-selected per session
/// and never recovered into platform tool configuration.
const fn posture_toolset(
    name: &'static str,
    direct_tools: &'static [&'static str],
    includes: &'static [&'static str],
    session_platforms: &'static [&'static str],
) -> ToolsetDefinition {
    ToolsetDefinition {
        name,
        direct_tools,
        includes,
        session_platforms,
        posture: true,
    }
}

/// The 49 static upstream toolset definitions.
///
/// Composite entries keep their authored `includes` lists so resolution walks
/// the same graph as upstream `resolve_toolset`. `onboarding` and `catalog`
/// retain their desktop-only platform restriction, which excludes them from
/// the `all`/`*` expansion just as upstream does.
pub const UPSTREAM_TOOLSET_DEFINITIONS: &[ToolsetDefinition] = &[
    toolset("web", &["web_extract", "web_search"], &[], &[]),
    toolset("search", &["web_search"], &[], &[]),
    toolset("x_search", &["x_search"], &[], &[]),
    toolset("vision", &["vision_analyze"], &[], &[]),
    toolset("video", &["video_analyze"], &[], &[]),
    toolset("image_gen", &["image_generate"], &[], &[]),
    toolset(
        "video_gen",
        &["video_generate", "xai_video_edit", "xai_video_extend"],
        &[],
        &[],
    ),
    toolset("computer_use", &["computer_use"], &[], &[]),
    toolset("terminal", &["process_manage", "terminal"], &[], &[]),
    toolset(
        "skills",
        &["skill_manage", "skill_view", "skills_list"],
        &[],
        &[],
    ),
    toolset("browser", UPSTREAM_BROWSER_TOOLS, &[], &[]),
    toolset("cronjob", &["cronjob_manage"], &[], &[]),
    toolset("file", UPSTREAM_FILE_TOOLS, &[], &[]),
    toolset("tts", &["text_to_speech"], &[], &[]),
    toolset("todo", &["todo_list"], &[], &[]),
    toolset("memory", &["memory"], &[], &[]),
    toolset("context_engine", &[], &[], &[]),
    toolset("session_search", &["session_search"], &[], &[]),
    toolset("connections", &["manage_connections"], &[], &[]),
    toolset("project", &["desktop_project"], &[], &[]),
    toolset("bot_room", &[], &[], &[]),
    toolset("desktop_ui", UPSTREAM_DESKTOP_UI_TOOLS, &[], &[]),
    toolset("onboarding", &["setup_beat"], &[], &["desktop"]),
    toolset("catalog", &["manage_catalog"], &[], &["desktop"]),
    toolset("clarify", &["clarify"], &[], &[]),
    toolset("code_execution", &["execute_code"], &[], &[]),
    toolset("delegation", &["delegate_task"], &[], &[]),
    toolset("kanban", UPSTREAM_KANBAN_TOOLS, &[], &[]),
    toolset("discord", &["discord"], &[], &[]),
    toolset("discord_admin", &["discord_admin"], &[], &[]),
    toolset(
        "debugging",
        &["process_manage", "terminal"],
        &["file", "web"],
        &[],
    ),
    toolset("safe", &[], &["image_gen", "vision", "web"], &[]),
    posture_toolset("coding", UPSTREAM_CODING_TOOLS, &[], &[]),
    toolset("hermes-acp", UPSTREAM_ACP_TOOLS, &[], &[]),
    toolset("hermes-api-server", UPSTREAM_API_SERVER_TOOLS, &[], &[]),
    toolset("hermes-cli", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-cron", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-telegram", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-discord", UPSTREAM_DISCORD_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-whatsapp", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-slack", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-signal", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-bluebubbles", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-email", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-mattermost", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-matrix", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-sms", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-webhook", UPSTREAM_WEBHOOK_TOOLS, &[], &[]),
    toolset(
        "hermes-gateway",
        &[],
        &[
            "hermes-telegram",
            "hermes-discord",
            "hermes-whatsapp",
            "hermes-slack",
            "hermes-signal",
            "hermes-bluebubbles",
            "hermes-email",
            "hermes-sms",
            "hermes-mattermost",
            "hermes-matrix",
            "hermes-webhook",
        ],
        &[],
    ),
];

/// Core-tool bundles for platforms that upstream retired from static listing.
///
/// Saved selections may still name these bundles, so they resolve for
/// compatibility without appearing in [`known_toolsets`].
pub const RETIRED_UPSTREAM_TOOLSET_DEFINITIONS: &[ToolsetDefinition] = &[
    toolset("hermes-qqbot", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
    toolset("hermes-weixin", UPSTREAM_CORE_BUNDLE_TOOLS, &[], &[]),
];

/// Toolsets registered by upstream tool modules rather than the static table.
///
/// `browser-cdp` is the registry-declared subset carried by the CDP and dialog
/// tools; it is intentionally narrower than the static `browser` toolset.
pub const REGISTERED_UPSTREAM_TOOLSET_DEFINITIONS: &[ToolsetDefinition] = &[toolset(
    "browser-cdp",
    &["browser_cdp", "browser_dialog"],
    &[],
    &[],
)];

/// Legacy aliases that expand to one or more canonical toolset definitions.
pub const LEGACY_TOOLSET_ALIAS_TARGETS: &[(&str, &[&str])] = &[
    ("hermes", &["hermes-api-server", "hermes-cli"]),
    ("filesystem", &["file"]),
    ("fs", &["file"]),
];

/// Legacy toolset names that stand directly for a fixed member list.
pub const LEGACY_TOOLSET_MEMBERS: &[(&str, &[&str])] = &[
    ("cronjob_tools", &["cronjob_manage"]),
    ("file_tools", UPSTREAM_FILE_TOOLS),
    ("image_tools", &["image_generate"]),
    (
        "skills_tools",
        &["skill_manage", "skill_view", "skills_list"],
    ),
    ("terminal_tools", &["terminal"]),
    ("tts_tools", &["text_to_speech"]),
    ("vision_tools", &["vision_analyze"]),
    ("web_tools", &["web_extract", "web_search"]),
];

/// Maximum include depth accepted by [`resolve_toolset_members`].
///
/// Upstream definitions are shallow, but the bound makes resolution fail
/// closed for malformed or adversarial include graphs instead of recursing
/// without limit.
pub const MAX_TOOLSET_RESOLUTION_DEPTH: usize = 32;

/// Return the upstream tool names enabled by upstream toolset `name`.
///
/// Lookup ignores surrounding whitespace and ASCII case. `None` means the
/// name is not in the compatibility subset of upstream toolsets with an
/// implemented member. Use [`resolve_toolset_members`] for the complete
/// 49-toolset view, including composites, aliases, and empty toolsets.
#[must_use]
pub fn upstream_toolset_members(name: &str) -> Option<&'static [&'static str]> {
    let normalized = name.trim().to_ascii_lowercase();
    UPSTREAM_TOOLSETS
        .iter()
        .find(|(toolset, _)| *toolset == normalized.as_str())
        .map(|(_, members)| *members)
}

/// Return the 49 canonical upstream toolset names in sorted order.
#[must_use]
pub fn known_toolsets() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = UPSTREAM_TOOLSET_DEFINITIONS
        .iter()
        .map(|definition| definition.name)
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// Resolve `name` to its deduplicated, sorted upstream member names.
///
/// Resolution ignores surrounding whitespace and ASCII case, expands
/// composites and legacy aliases, and treats `all`/`*` as the union of every
/// non-platform-restricted static toolset. Unknown, blank, and malformed names
/// return `None`; callers that need a fail-closed list can use
/// `resolve_toolset_members(name).unwrap_or_default()`.
#[must_use]
pub fn resolve_toolset_members(name: &str) -> Option<Vec<String>> {
    let normalized = name.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return None;
    }

    let mut visited = BTreeSet::new();
    let mut members = BTreeSet::new();
    let known = resolve_toolset_into(
        &upstream_definition_tables(),
        &normalized,
        &mut visited,
        &mut members,
        0,
    );
    known.then(|| members.into_iter().collect())
}

/// Return `true` when `name` resolves through a definition, alias, or `all`.
#[must_use]
pub fn is_known_toolset(name: &str) -> bool {
    resolve_toolset_members(name).is_some()
}

fn upstream_definition_tables() -> [&'static [ToolsetDefinition]; 3] {
    [
        UPSTREAM_TOOLSET_DEFINITIONS,
        RETIRED_UPSTREAM_TOOLSET_DEFINITIONS,
        REGISTERED_UPSTREAM_TOOLSET_DEFINITIONS,
    ]
}

fn resolve_toolset_into(
    tables: &[&[ToolsetDefinition]],
    name: &str,
    visited: &mut BTreeSet<String>,
    members: &mut BTreeSet<String>,
    depth: usize,
) -> bool {
    if depth > MAX_TOOLSET_RESOLUTION_DEPTH {
        return false;
    }

    let normalized = name.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    if !visited.insert(normalized.clone()) {
        // A diamond include or cycle contributes nothing further; members
        // reached through the first visit are already collected.
        return true;
    }

    if normalized == "all" || normalized == "*" {
        let Some(static_definitions) = tables.first() else {
            return false;
        };
        let mut known = false;
        for definition in *static_definitions {
            if !definition.session_platforms.is_empty() {
                continue;
            }
            let mut branch_visited = visited.clone();
            known |= resolve_toolset_into(
                tables,
                definition.name,
                &mut branch_visited,
                members,
                depth + 1,
            );
        }
        return known;
    }

    if let Some(definition) = find_toolset_definition(tables, &normalized) {
        members.extend(
            definition
                .direct_tools
                .iter()
                .map(|tool| (*tool).to_owned()),
        );
        for include in definition.includes {
            let _ = resolve_toolset_into(tables, include, visited, members, depth + 1);
        }
        return true;
    }

    if let Some((_, targets)) = LEGACY_TOOLSET_ALIAS_TARGETS
        .iter()
        .find(|(alias, _)| *alias == normalized.as_str())
    {
        let mut known = false;
        for target in *targets {
            known |= resolve_toolset_into(tables, target, visited, members, depth + 1);
        }
        return known;
    }

    if let Some((_, legacy_members)) = LEGACY_TOOLSET_MEMBERS
        .iter()
        .find(|(alias, _)| *alias == normalized.as_str())
    {
        members.extend(legacy_members.iter().map(|tool| (*tool).to_owned()));
        return true;
    }

    false
}

fn find_toolset_definition<'definitions>(
    tables: &[&'definitions [ToolsetDefinition]],
    name: &str,
) -> Option<&'definitions ToolsetDefinition> {
    tables.iter().find_map(|definitions| {
        definitions
            .iter()
            .find(|definition| definition.name == name)
    })
}

/// Return a bundle's non-core tools.
///
/// Mirrors upstream `bundle_non_core_tools`: a definition's direct tools plus
/// the direct tools of its one-level `includes`, minus the shared core tool
/// list. Platform bundles re-list those core tools without owning them, so
/// subtract-only selection must use this delta to avoid stripping every shared
/// tool. Unknown names fall back to full resolution minus core; blank names
/// return an empty list.
#[must_use]
pub fn bundle_non_core_tools(name: &str) -> Vec<String> {
    let normalized = name.trim().to_ascii_lowercase();
    if normalized.is_empty() {
        return Vec::new();
    }

    let tables = upstream_definition_tables();
    let mut tools = BTreeSet::new();
    if let Some(definition) = find_toolset_definition(&tables, &normalized) {
        tools.extend(
            definition
                .direct_tools
                .iter()
                .map(|tool| (*tool).to_owned()),
        );
        for include in definition.includes {
            if let Some(included) = find_toolset_definition(&tables, include) {
                tools.extend(included.direct_tools.iter().map(|tool| (*tool).to_owned()));
            }
        }
    } else {
        tools.extend(resolve_toolset_members(&normalized).unwrap_or_default());
    }

    tools.retain(|tool| !UPSTREAM_CORE_BUNDLE_TOOLS.contains(&tool.as_str()));
    tools.into_iter().collect()
}

/// Return the canonical builtin name for `name`, or `name` itself when it is
/// not a known upstream alias.
#[must_use]
pub fn canonical_tool_name(name: &str) -> &str {
    CANONICAL_TOOL_ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map_or(name, |(_, canonical)| *canonical)
}

/// Return `true` when `name` exactly matches a canonical upstream alias.
#[must_use]
pub fn is_tool_alias(name: &str) -> bool {
    CANONICAL_TOOL_ALIASES
        .iter()
        .any(|(alias, _)| *alias == name)
}

/// A name-indexed collection of object-safe tools.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace `tool`, keyed by its stable name.
    ///
    /// Callers must not bind untrusted or custom tools to names listed in
    /// [`CANONICAL_TOOL_ALIASES`]: interceptors without a registry reference
    /// (such as `PlanModeInterceptor`) map aliases unconditionally, and
    /// `try_register` rejects alias names to prevent shadowing.
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_owned(), tool);
    }

    /// Insert `tool` only when its stable name is not already registered and is
    /// not a reserved upstream alias.
    ///
    /// Returns `true` when inserted. Existing entries are never overwritten,
    /// and any name in [`CANONICAL_TOOL_ALIASES`] (for example `patch`) is
    /// refused unconditionally — even before its canonical builtin
    /// (`patch_file`) is registered — so callers cannot shadow alias
    /// resolution.
    pub fn try_register(&mut self, tool: Arc<dyn Tool>) -> bool {
        if self.tools.contains_key(tool.name()) || is_tool_alias(tool.name()) {
            return false;
        }
        self.tools.insert(tool.name().to_owned(), tool);
        true
    }

    /// Return the name that policy, approval, and interceptors should evaluate
    /// for a call to `name` against this registry.
    ///
    /// A tool registered directly under `name` retains its registered name;
    /// otherwise known upstream aliases resolve via [`canonical_tool_name`].
    #[must_use]
    pub fn policy_name<'a>(&self, name: &'a str) -> &'a str {
        if self.tools.contains_key(name) {
            name
        } else {
            canonical_tool_name(name)
        }
    }

    /// Return the tool registered under `name`, if any.
    ///
    /// When `name` is not itself registered but is a canonical upstream alias
    /// (for example `patch`), the tool registered under the alias's canonical
    /// target (`patch_file`) is returned instead. A tool registered directly
    /// under the alias name always wins.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        let canonical = canonical_tool_name(name);
        if canonical == name {
            return self.tools.get(name).cloned();
        }
        self.tools
            .get(name)
            .or_else(|| self.tools.get(canonical))
            .cloned()
    }

    /// List registered tool names in deterministic sorted order.
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Return the number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Return `true` when no tools are registered.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Clone the registry while retaining only toolsets enabled by `cfg`.
    ///
    /// A tool is removed when its toolset appears in `disabled`. When `enabled`
    /// is non-empty, the toolset must also appear there. A configured name
    /// matches either the tool's Rust toolset or an upstream toolset whose
    /// resolved members include the tool's upstream name. Disabled `hermes-*`
    /// platform bundles and `posture` toolsets subtract only their non-core
    /// delta, and the legacy `hermes` alias is ignored when disabled, mirroring
    /// upstream `_apply_toolset_selection`. The `filesystem` toolset accepts the
    /// legacy `file` and `fs` aliases used by profile configuration.
    pub fn filtered(&self, cfg: &ToolsetsConfig) -> Self {
        let mut filtered = Self::new();
        for (name, tool) in &self.tools {
            if toolset_is_enabled(cfg, tool.name(), tool.toolset()) {
                filtered.tools.insert(name.clone(), Arc::clone(tool));
            }
        }
        filtered
    }

    /// List configured toolset names that match no registered tool.
    ///
    /// Both `enabled` and `disabled` names are considered. Reported names are
    /// trimmed, lowercased, deduplicated, and sorted ascending.
    #[must_use]
    pub fn unmatched_toolset_names(&self, cfg: &ToolsetsConfig) -> Vec<String> {
        unmatched_toolset_names(self, cfg)
    }

    /// Group registered tool names by their canonical lowercase toolset name.
    ///
    /// Tools with a blank toolset name are omitted. Both the outer toolset
    /// list and each toolset's tool list are deduplicated and sorted ascending.
    #[must_use]
    pub fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        let mut grouped: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for tool in self.tools.values() {
            let toolset = canonical_toolset_name(tool.toolset());
            if toolset.is_empty() {
                continue;
            }
            grouped
                .entry(toolset)
                .or_default()
                .insert(tool.name().to_owned());
        }
        grouped
            .into_iter()
            .map(|(toolset, tools)| (toolset, tools.into_iter().collect()))
            .collect()
    }

    /// Return `(name, description, parameters)` tuples in sorted name order.
    pub fn definitions(&self) -> Vec<(String, String, serde_json::Value)> {
        self.tools
            .values()
            .map(|tool| {
                (
                    tool.name().to_owned(),
                    tool.description().to_owned(),
                    tool.parameters_schema(),
                )
            })
            .collect()
    }

    /// Execute a registered tool after approval screening and with redaction
    /// applied to returned errors, [`ToolResult::output`], and [`ToolResult::metadata`].
    ///
    /// An [`ApprovalDecision::Deny`] short-circuits with [`ToolError::Denied`].
    /// [`ApprovalDecision::RequireApproval`] is left for the interactive caller
    /// to resolve before invoking the registry; the registry itself has no
    /// prompt channel and therefore proceeds only for non-denied decisions.
    ///
    /// Approval policy always sees the registered builtin name: a call made
    /// through an upstream alias (for example `execute_code`) is evaluated,
    /// logged, and denied under its canonical target (`code_execution`),
    /// while a tool registered directly under the called name keeps that name.
    pub async fn execute(
        &self,
        name: &str,
        args: serde_json::Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::UnknownTool(name.to_owned()))?;
        let policy_name = self.policy_name(name);

        if let ApprovalDecision::Deny { reason, risk } =
            ctx.approval.evaluate_tool(policy_name, &args)
        {
            tracing::warn!(
                tool = policy_name,
                ?risk,
                reason = %reason,
                "tool execution denied by approval policy"
            );
            let denied_name = if policy_name == name {
                name.to_owned()
            } else {
                format!("{policy_name} (called as '{name}')")
            };
            return Err(ToolError::Denied(format!(
                "tool '{denied_name}' denied at {risk:?} risk: {reason}"
            ))
            .into());
        }

        let secrets = Some(ctx.secrets.as_ref());
        let mut result = tool
            .execute(args, ctx)
            .await
            .map_err(|error| redact_hermes_error(error, secrets))?;
        let serialized_metadata = (policy_name == "delegate_task")
            .then(|| serde_json::to_string_pretty(&result.metadata))
            .transpose()?;
        redact_json_value(&mut result.metadata, secrets);
        if serialized_metadata.as_deref() == Some(result.output.as_str()) {
            result.output = serde_json::to_string_pretty(&result.metadata)?;
        } else {
            result.output = Redactor::redact_text(&result.output, secrets);
        }
        Ok(result)
    }
}

fn redact_hermes_error(
    error: hermes_core::HermesError,
    secrets: Option<&SecretScope>,
) -> hermes_core::HermesError {
    use hermes_core::HermesError;

    match error {
        HermesError::Config(message) => {
            HermesError::Config(Redactor::redact_text(&message, secrets))
        }
        HermesError::Io(error) => {
            let kind = error.kind();
            let message = Redactor::redact_text(&error.to_string(), secrets);
            HermesError::Io(std::io::Error::new(kind, message))
        }
        HermesError::Serialization(message) => {
            HermesError::Serialization(Redactor::redact_text(&message, secrets))
        }
        HermesError::NotFound(message) => {
            HermesError::NotFound(Redactor::redact_text(&message, secrets))
        }
        HermesError::Security(message) => {
            HermesError::Security(Redactor::redact_text(&message, secrets))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(Redactor::redact_text(&message, secrets))
        }
        HermesError::Tool(message) => HermesError::Tool(Redactor::redact_text(&message, secrets)),
        HermesError::Storage(message) => {
            HermesError::Storage(Redactor::redact_text(&message, secrets))
        }
        HermesError::Conflict(message) => {
            HermesError::Conflict(Redactor::redact_text(&message, secrets))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(Redactor::redact_text(&message, secrets))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(Redactor::redact_text(&message, secrets))
        }
        HermesError::Cancelled(message) => {
            HermesError::Cancelled(Redactor::redact_text(&message, secrets))
        }
        HermesError::Timeout(message) => {
            HermesError::Timeout(Redactor::redact_text(&message, secrets))
        }
    }
}

/// Iteratively redact sensitive values and every string leaf and object key
/// inside `root` without risking stack overflow on deeply nested JSON values.
pub(crate) fn redact_json_value(root: &mut serde_json::Value, secrets: Option<&SecretScope>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            serde_json::Value::String(text) => {
                *text = Redactor::redact_text(text, secrets);
            }
            serde_json::Value::Array(items) => {
                for item in items.iter_mut() {
                    stack.push(item);
                }
            }
            serde_json::Value::Object(map) => {
                let original = std::mem::take(map);
                let mut redacted = serde_json::Map::with_capacity(original.len());
                for (key, mut value) in original {
                    if is_sensitive_json_key(&key)
                        && let serde_json::Value::String(ref mut text) = value
                        && !text.is_empty()
                    {
                        "[REDACTED]".clone_into(text);
                    }
                    redacted.insert(Redactor::redact_text(&key, secrets), value);
                }
                *map = redacted;
                for value in map.values_mut() {
                    stack.push(value);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
}

/// Match JSON object keys carrying generic credential assignments aligned with
/// `hermes_security::redact::ASSIGNMENT_KEYWORDS` while preserving counters
/// such as `token_count` and `max_tokens`.
fn is_sensitive_json_key(key: &str) -> bool {
    const KEYWORDS: &[&str] = &["password", "secret", "token", "api_key", "api-key"];
    let trimmed = key.trim();
    let lower = trimmed.to_ascii_lowercase();
    KEYWORDS.iter().any(|keyword| {
        lower.strip_suffix(keyword).is_some_and(|prefix| {
            if prefix.is_empty() {
                return true;
            }
            let Some(prev) = prefix.chars().next_back() else {
                return true;
            };
            if !prev.is_alphanumeric() {
                return true;
            }
            trimmed
                .get(prefix.len()..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|first| prev.is_ascii_lowercase() && first.is_ascii_uppercase())
        })
    })
}

/// Return `true` when the tool named `tool_name` in `actual` is enabled and not
/// disabled by `cfg`.
fn toolset_is_enabled(cfg: &ToolsetsConfig, tool_name: &str, actual: &str) -> bool {
    if cfg
        .disabled
        .iter()
        .any(|configured| toolset_disables(configured, tool_name, actual))
    {
        return false;
    }
    cfg.enabled.is_empty()
        || cfg
            .enabled
            .iter()
            .any(|configured| toolset_matches(configured, tool_name, actual))
}

/// Return `true` when a `disabled` entry subtracts the tool named `tool_name`.
///
/// Mirrors upstream `_apply_toolset_selection` with `disable=True`: `hermes-*`
/// platform bundles and `posture` toolsets subtract only their non-core delta
/// because they re-list the shared core tools without owning them, and the
/// legacy `hermes` platform alias is unknown on the subtract side (it only
/// expands when enabling). Every other name subtracts its full resolved member
/// set.
fn toolset_disables(configured: &str, tool_name: &str, actual: &str) -> bool {
    let normalized = configured.trim().to_ascii_lowercase();
    if normalized.is_empty() || normalized == "hermes" {
        return false;
    }
    if normalized.starts_with("hermes-") || is_posture_toolset(&normalized) {
        let delta = bundle_non_core_tools(&normalized);
        return toolset_members_include(delta.iter().map(String::as_str), tool_name);
    }
    toolset_matches(configured, tool_name, actual)
}

/// Return `true` when `name` is an upstream `posture=True` toolset.
fn is_posture_toolset(name: &str) -> bool {
    let tables = upstream_definition_tables();
    find_toolset_definition(&tables, name).is_some_and(|definition| definition.posture)
}

/// Normalize a configured or tool-declared toolset name to its canonical
/// lowercase identifier, mapping legacy `file` and `fs` aliases to
/// `filesystem`.
#[must_use]
pub fn canonical_toolset_name(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "file" | "fs" => "filesystem".to_owned(),
        _ => lower,
    }
}

/// Match a configured toolset name against a tool's Rust toolset and upstream
/// name, including legacy aliases for the filesystem toolset.
fn toolset_matches(configured: &str, tool_name: &str, actual: &str) -> bool {
    let actual_canon = canonical_toolset_name(actual);
    if !actual_canon.is_empty() && canonical_toolset_name(configured) == actual_canon {
        return true;
    }
    if let Some(members) = upstream_toolset_members(configured) {
        return toolset_members_include(members.iter().copied(), tool_name);
    }
    resolve_toolset_members(configured).is_some_and(|members| {
        toolset_members_include(members.iter().map(String::as_str), tool_name)
    })
}

fn toolset_members_include<'a>(
    mut members: impl Iterator<Item = &'a str>,
    tool_name: &str,
) -> bool {
    members.any(|member| member == tool_name || canonical_tool_name(member) == tool_name)
}

/// List configured toolset names that match no registered tool.
///
/// Both `cfg.enabled` and `cfg.disabled` are inspected. Reported names are
/// trimmed, lowercased, deduplicated, and sorted ascending.
#[must_use]
pub fn unmatched_toolset_names(registry: &ToolRegistry, cfg: &ToolsetsConfig) -> Vec<String> {
    let mut unmatched = BTreeSet::new();
    for configured in cfg.enabled.iter().chain(&cfg.disabled) {
        let normalized = configured.trim().to_ascii_lowercase();
        if normalized.is_empty() {
            continue;
        }
        let matched = registry
            .tools
            .values()
            .any(|tool| toolset_matches(configured, tool.name(), tool.toolset()));
        if !matched {
            unmatched.insert(normalized);
        }
    }
    unmatched.into_iter().collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod error_redaction_tests {
    use std::path::Path;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::*;

    const TEST_SECRET: &str = "synthetic-registry-secret-123456";

    #[derive(Clone, Copy)]
    enum FailureKind {
        Validation,
        Tool,
    }

    struct FailingTool {
        kind: FailureKind,
    }

    #[async_trait::async_trait]
    impl Tool for FailingTool {
        fn name(&self) -> &str {
            "failing"
        }

        fn description(&self) -> &str {
            "Returns an error containing a scoped secret."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            let message = format!("backend failed with {TEST_SECRET}");
            match self.kind {
                FailureKind::Validation => Err(hermes_core::HermesError::Validation(message)),
                FailureKind::Tool => Err(hermes_core::HermesError::Tool(message)),
            }
        }
    }

    fn test_context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    #[tokio::test]
    async fn execute_redacts_errors_and_preserves_variants() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let mut secrets = SecretScope::in_memory();
        secrets.set("REGISTRY_TEST_SECRET", TEST_SECRET).unwrap();
        ctx.secrets = Arc::new(secrets);

        for kind in [FailureKind::Validation, FailureKind::Tool] {
            let mut registry = ToolRegistry::new();
            registry.register(Arc::new(FailingTool { kind }));
            let error = registry
                .execute("failing", json!({}), &ctx)
                .await
                .unwrap_err();

            match kind {
                FailureKind::Validation => {
                    assert!(matches!(&error, hermes_core::HermesError::Validation(_)));
                }
                FailureKind::Tool => {
                    assert!(matches!(&error, hermes_core::HermesError::Tool(_)));
                }
            }
            assert!(!error.to_string().contains(TEST_SECRET));
            assert!(error.to_string().contains("[REDACTED]"));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod canonical_alias_tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::ApprovalMode;
    use serde_json::{Value, json};

    use super::*;

    struct ProbeTool {
        tool_name: &'static str,
        invocations: AtomicUsize,
    }

    impl ProbeTool {
        fn new(tool_name: &'static str) -> Arc<Self> {
            Arc::new(Self {
                tool_name,
                invocations: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait::async_trait]
    impl Tool for ProbeTool {
        fn name(&self) -> &str {
            self.tool_name
        }

        fn description(&self) -> &str {
            "Counts invocations for canonical alias tests."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.invocations.fetch_add(1, Ordering::SeqCst);
            Ok(ToolResult::ok("probe"))
        }
    }

    fn context(root: &Path, mode: ApprovalMode) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    #[test]
    fn canonical_helpers_map_aliases_and_pass_through_unknown_names() {
        assert_eq!(canonical_tool_name("patch"), "patch_file");
        assert_eq!(canonical_tool_name("execute_code"), "code_execution");
        assert_eq!(canonical_tool_name("skill_manage"), "skills");
        assert_eq!(canonical_tool_name("read_file"), "read_file");
        assert_eq!(canonical_tool_name("patch_file"), "patch_file");
        assert_eq!(canonical_tool_name("custom_tool"), "custom_tool");
        assert_eq!(canonical_tool_name(""), "");
        assert!(is_tool_alias("patch"));
        assert!(is_tool_alias("skill_manage"));
        assert!(!is_tool_alias("patch_file"));
        assert!(!is_tool_alias("Patch"));
        assert!(!is_tool_alias("custom_tool"));
    }

    #[test]
    fn canonical_aliases_are_unique_acyclic_and_never_self_referential() {
        let mut aliases = Vec::new();
        for (alias, target) in CANONICAL_TOOL_ALIASES {
            assert_ne!(alias, target, "self-alias '{alias}'");
            assert!(!is_tool_alias(target), "alias chain via '{target}'");
            aliases.push(*alias);
        }
        aliases.sort_unstable();
        let mut unique = aliases.clone();
        unique.dedup();
        assert_eq!(aliases.len(), unique.len(), "duplicate alias names");
    }

    #[test]
    fn get_resolves_aliases_to_registered_builtins() {
        let mut registry = ToolRegistry::new();
        registry.register(ProbeTool::new("patch_file"));
        assert_eq!(
            registry.get("patch").as_ref().map(|tool| tool.name()),
            Some("patch_file")
        );
        assert_eq!(
            registry.get("patch_file").as_ref().map(|tool| tool.name()),
            Some("patch_file")
        );
        assert!(registry.get("web_extract").is_none());
        assert!(registry.get("custom_tool").is_none());

        // A tool registered directly under the alias name wins over the
        // canonical fallback.
        registry.register(ProbeTool::new("patch"));
        assert_eq!(
            registry.get("patch").as_ref().map(|tool| tool.name()),
            Some("patch")
        );
    }

    #[test]
    fn try_register_refuses_alias_unconditionally() {
        let mut registry = ToolRegistry::new();
        // Even on an empty registry (before `patch_file` is registered), an
        // upstream alias name must be rejected by `try_register`.
        assert!(!registry.try_register(ProbeTool::new("patch")));
        assert_eq!(registry.len(), 0);
        assert_eq!(registry.policy_name("patch"), "patch_file");

        registry.register(ProbeTool::new("patch_file"));
        assert!(!registry.try_register(ProbeTool::new("patch")));
        assert_eq!(registry.len(), 1);
        assert!(!registry.names().iter().any(|name| name == "patch"));
        assert_eq!(registry.policy_name("patch"), "patch_file");
        assert_eq!(
            registry.get("patch").as_ref().map(|tool| tool.name()),
            Some("patch_file")
        );

        // A tool bound directly via `register` keeps its own policy name.
        registry.register(ProbeTool::new("patch"));
        assert_eq!(registry.policy_name("patch"), "patch");
    }

    #[tokio::test]
    async fn execute_screens_aliases_under_their_canonical_name() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = ToolRegistry::new();
        let probe = ProbeTool::new("code_execution");
        registry.register(Arc::clone(&probe) as Arc<dyn Tool>);

        // Safe mode denies the canonical `code_execution` screening of a
        // malformed high-risk call; the raw alias name would only be an
        // unrecognized medium-risk tool and fall through to execution.
        let ctx = context(directory.path(), ApprovalMode::Safe);
        let error = registry
            .execute("execute_code", json!({}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("code_execution"), "{error}");
        assert!(error.to_string().contains("execute_code"), "{error}");
        assert_eq!(probe.invocations.load(Ordering::SeqCst), 0);

        let error = registry
            .execute("code_execution", json!({}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("code_execution"), "{error}");
        assert_eq!(probe.invocations.load(Ordering::SeqCst), 0);

        // Yolo mode allows the call and the alias resolves to the builtin.
        let yolo = context(directory.path(), ApprovalMode::Yolo);
        let result = registry
            .execute("execute_code", json!({}), &yolo)
            .await
            .unwrap();
        assert_eq!(result.output, "probe");
        assert_eq!(probe.invocations.load(Ordering::SeqCst), 1);
    }

    struct ToolsetTool {
        name: &'static str,
        toolset: &'static str,
    }

    #[async_trait::async_trait]
    impl Tool for ToolsetTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "Toolset catalog probe."
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("ok"))
        }
    }

    #[test]
    fn toolset_catalog_groups_sorts_skips_empty_and_canonicalizes() {
        assert_eq!(canonical_toolset_name("file"), "filesystem");
        assert_eq!(canonical_toolset_name(" FS "), "filesystem");
        assert_eq!(canonical_toolset_name("Web"), "web");
        assert_eq!(canonical_toolset_name("  "), "");

        let mut registry = ToolRegistry::new();
        for (name, toolset) in [
            ("web_search", "Web"),
            ("web_fetch", " web "),
            ("write_file", "filesystem"),
            ("read_file", "fs"),
            ("list_dir", "FILE"),
            ("orphan", "   "),
        ] {
            registry.register(Arc::new(ToolsetTool { name, toolset }));
        }
        assert_eq!(
            registry.toolset_catalog(),
            vec![
                (
                    "filesystem".to_owned(),
                    vec![
                        "list_dir".to_owned(),
                        "read_file".to_owned(),
                        "write_file".to_owned(),
                    ],
                ),
                (
                    "web".to_owned(),
                    vec!["web_fetch".to_owned(), "web_search".to_owned()],
                ),
            ]
        );
    }
}

#[cfg(test)]
mod toolset_definition_tests {
    use std::collections::BTreeSet;

    use super::*;

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn definition_table_contains_exactly_the_upstream_toolset_names() {
        let expected = [
            "bot_room",
            "browser",
            "catalog",
            "clarify",
            "code_execution",
            "coding",
            "computer_use",
            "connections",
            "context_engine",
            "cronjob",
            "debugging",
            "delegation",
            "desktop_ui",
            "discord",
            "discord_admin",
            "file",
            "hermes-acp",
            "hermes-api-server",
            "hermes-bluebubbles",
            "hermes-cli",
            "hermes-cron",
            "hermes-discord",
            "hermes-email",
            "hermes-gateway",
            "hermes-matrix",
            "hermes-mattermost",
            "hermes-signal",
            "hermes-slack",
            "hermes-sms",
            "hermes-telegram",
            "hermes-webhook",
            "hermes-whatsapp",
            "image_gen",
            "kanban",
            "memory",
            "onboarding",
            "project",
            "safe",
            "search",
            "session_search",
            "skills",
            "terminal",
            "todo",
            "tts",
            "video",
            "video_gen",
            "vision",
            "web",
            "x_search",
        ];

        assert_eq!(UPSTREAM_TOOLSET_DEFINITIONS.len(), 49);
        assert_eq!(known_toolsets(), expected.to_vec());
    }

    #[test]
    fn compatibility_subset_matches_full_resolution() {
        for (name, expected) in UPSTREAM_TOOLSETS {
            assert_eq!(
                resolve_toolset_members(name),
                Some(names(expected)),
                "{name} compatibility members"
            );
        }
    }

    #[test]
    fn aliases_unknown_names_and_empty_toolsets_resolve_cleanly() {
        assert_eq!(
            resolve_toolset_members("  HERMES "),
            resolve_toolset_members("hermes-cli")
        );
        assert_eq!(
            resolve_toolset_members("fs"),
            resolve_toolset_members("file")
        );
        assert_eq!(
            resolve_toolset_members("filesystem"),
            resolve_toolset_members("file")
        );
        assert_eq!(
            resolve_toolset_members("web_tools"),
            resolve_toolset_members("web")
        );
        assert_eq!(
            resolve_toolset_members("hermes-weixin"),
            resolve_toolset_members("hermes-cli")
        );
        assert_eq!(
            resolve_toolset_members("browser-cdp"),
            Some(names(&["browser_cdp", "browser_dialog"]))
        );
        assert_eq!(resolve_toolset_members("context_engine"), Some(Vec::new()));
        assert_eq!(resolve_toolset_members("unknown_toolset"), None);
        assert_eq!(resolve_toolset_members("hermes-"), None);
        assert_eq!(resolve_toolset_members("   "), None);
        assert!(is_known_toolset("all"));
        assert!(is_known_toolset("hermes"));
        assert!(!is_known_toolset("unknown_toolset"));
    }

    #[test]
    fn all_expands_only_unrestricted_toolsets() {
        let all = resolve_toolset_members("all");
        assert_eq!(all, resolve_toolset_members("*"));
        let Some(members) = all else {
            panic!("all must resolve");
        };

        assert_eq!(members.len(), 60);
        assert!(members.contains(&"read_terminal".to_owned()));
        assert!(!members.contains(&"setup_beat".to_owned()));
        assert!(!members.contains(&"manage_catalog".to_owned()));
        assert!(
            members.windows(2).all(|pair| pair[0] < pair[1]),
            "members must be sorted and unique"
        );
    }

    #[test]
    fn cyclic_includes_terminate_and_depth_limit_fails_closed() {
        const CYCLIC: &[ToolsetDefinition] = &[
            toolset("alpha", &["a"], &["beta"], &[]),
            toolset("beta", &["b"], &["alpha"], &[]),
        ];
        const UNKNOWN_INCLUDE: &[ToolsetDefinition] =
            &[toolset("alpha", &["a"], &["missing"], &[])];

        let mut visited = BTreeSet::new();
        let mut members = BTreeSet::new();
        assert!(resolve_toolset_into(
            &[CYCLIC],
            "alpha",
            &mut visited,
            &mut members,
            0
        ));
        assert_eq!(
            members,
            ["a".to_owned(), "b".to_owned()]
                .into_iter()
                .collect::<BTreeSet<_>>()
        );

        let mut visited = BTreeSet::new();
        let mut members = BTreeSet::new();
        assert!(!resolve_toolset_into(
            &[CYCLIC],
            "alpha",
            &mut visited,
            &mut members,
            MAX_TOOLSET_RESOLUTION_DEPTH + 1,
        ));
        assert_eq!(members, BTreeSet::new());

        let mut visited = BTreeSet::new();
        let mut members = BTreeSet::new();
        assert!(resolve_toolset_into(
            &[UNKNOWN_INCLUDE],
            "alpha",
            &mut visited,
            &mut members,
            0
        ));
        assert_eq!(
            members,
            ["a".to_owned()].into_iter().collect::<BTreeSet<_>>()
        );
    }
}

#[cfg(test)]
mod toolset_selection_tests {
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::*;

    struct SelectionTool {
        name: &'static str,
        toolset: &'static str,
    }

    #[async_trait::async_trait]
    impl Tool for SelectionTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "Toolset selection probe."
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object"})
        }

        async fn execute(&self, _args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("probe"))
        }
    }

    const PROBE_TOOLS: &[(&str, &str)] = &[
        ("discord", "discord"),
        ("discord_admin", "discord_admin"),
        ("read_file", "filesystem"),
        ("terminal", "terminal"),
        ("todo_list", "planning"),
        ("web_search", "web"),
    ];

    fn probe_registry() -> ToolRegistry {
        let mut registry = ToolRegistry::new();
        for &(name, toolset) in PROBE_TOOLS {
            registry.register(Arc::new(SelectionTool { name, toolset }));
        }
        registry
    }

    fn configured(disabled: &[&str]) -> ToolsetsConfig {
        ToolsetsConfig {
            enabled: Vec::new(),
            disabled: disabled.iter().map(|name| (*name).to_owned()).collect(),
        }
    }

    fn owned(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn hermes_discord_disable_subtracts_only_the_non_core_delta() {
        assert_eq!(
            bundle_non_core_tools("hermes-discord"),
            owned(&["discord", "discord_admin"])
        );

        let filtered = probe_registry().filtered(&configured(&["hermes-discord"]));
        assert_eq!(
            filtered.names(),
            owned(&["read_file", "terminal", "todo_list", "web_search"])
        );
    }

    #[test]
    fn core_only_bundles_and_legacy_hermes_alias_preserve_core_tools() {
        let registry = probe_registry();
        for disabled in ["hermes-qqbot", "hermes-weixin", "hermes"] {
            assert_eq!(
                bundle_non_core_tools(disabled),
                Vec::<String>::new(),
                "{disabled} must carry no non-core delta"
            );
            assert_eq!(
                registry.filtered(&configured(&[disabled])).names(),
                registry.names(),
                "disabled '{disabled}' must preserve every core tool"
            );
        }
    }

    #[test]
    fn coding_posture_disable_subtracts_only_the_non_core_delta() {
        // Upstream marks `coding` posture=True and routes it through
        // bundle_non_core_tools on disable. Every coding tool is shared core,
        // so `disabled: ["coding"]` must not strip terminal, read_file, etc.
        assert_eq!(
            bundle_non_core_tools("coding"),
            Vec::<String>::new(),
            "coding must carry no non-core delta"
        );

        let registry = probe_registry();
        let filtered = registry.filtered(&configured(&["coding"]));
        for core_tool in ["terminal", "read_file", "web_search", "todo_list"] {
            assert!(
                filtered.get(core_tool).is_some(),
                "disabled 'coding' must preserve core tool '{core_tool}'"
            );
        }
        assert_eq!(
            filtered.names(),
            registry.names(),
            "disabled 'coding' must preserve every core tool"
        );
    }

    #[test]
    fn all_and_regular_toolsets_still_subtract_their_full_members() {
        let registry = probe_registry();
        assert_eq!(
            registry.filtered(&configured(&["all"])).names(),
            Vec::<String>::new()
        );
        assert_eq!(
            registry.filtered(&configured(&["web"])).names(),
            owned(&[
                "discord",
                "discord_admin",
                "read_file",
                "terminal",
                "todo_list"
            ])
        );
    }
}
