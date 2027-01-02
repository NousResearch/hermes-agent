"""Structural + convention linter for SKILL.md files.

The hard validator (``skill_manager_tool._validate_frontmatter``) blocks the
non-negotiables; this is the advisory companion encoding the CONTRIBUTING.md
"Skill authoring standards" a human reviewer would otherwise catch. Findings
never block by themselves — ``lint_skill`` returns ``LintFinding`` rows and the
caller decides. Frontmatter parsing is delegated to ``agent.skill_utils`` so
BOM handling and the prompt description budget stay in one place.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from agent.skill_utils import extract_skill_conditions, parse_frontmatter
from tools import toolsets
from tools.registry import discover_builtin_tools, registry

# v0.23.3 and earlier gateways cache agent.skill_utils at boot without get_skill_desc_limit.
_skill_utils = importlib.import_module("agent.skill_utils")


def _default_skill_desc_limit() -> int:
    return getattr(_skill_utils, "SKILL_PROMPT_DESC_LIMIT", 60)


get_skill_desc_limit = getattr(_skill_utils, "get_skill_desc_limit", _default_skill_desc_limit)
# v1.1.2 and earlier gateways cache it without condition_names: they skip the condition rules until restarted.
_condition_names = getattr(_skill_utils, "condition_names", None)

# Shell utilities already wrapped as native tools; naming them in prose steers
# the model to a raw shell call. banned token -> native tool to name instead.
_SHELL_UTIL_TO_TOOL: dict[str, str] = {
    "grep": "search_files", "rg": "search_files", "cat": "read_file", "head": "read_file",
    "tail": "read_file", "sed": "patch", "awk": "patch",
    "find": "search_files (target='files')", "ls": "search_files (target='files')"}
_MARKETING_WORDS = (
    "powerful", "comprehensive", "seamless", "advanced", "cutting-edge", "state-of-the-art",
    "revolutionary", "robust")
# POSIX-only primitives that require ``platforms:`` when a bundled script uses
# them. Detected in scripts/, not in prose.
_POSIX_PRIMITIVES = (
    "fcntl",
    "termios",
    "os.setsid",  # windows-footgun: ok  (search-pattern string, not a call)
    "signal.SIGKILL",  # windows-footgun: ok  (search-pattern string, not a call)
    "osascript",
    "/proc/",
    "apt-get",
    "systemctl")
# Scaffolding files a skill should not ship (noise, not skill content).
_FORBIDDEN_FILES = ("README.md", "CHANGELOG.md", "install.sh", ".env", ".env.example", ".gitignore")
# Presence of the load-bearing section is checked, not exact ordering, so the
# linter is not a change-detector.
_EXPECTED_SECTIONS = ("When to Use", "When to use")
# incident-log-shape: at least this many PR/issue refs AND this density (per 1k chars of prose).
_INCIDENT_REF_MIN = 4
_INCIDENT_REF_PER_KCHAR = 0.5  # the 100k incident-log SKILL.md this targets sat at ~0.7
# references-sprawl: a skill carrying more reference files than this is hoarding per-session notes.
# Calibration: a deliberately curated large workflow skill sits near 50 topical files; the hoarding
# shape this catches was 443 one-per-session files.
_MAX_REFERENCE_FILES = 60
# oversized-body: SKILL.md is loaded whole by skill_view and then rides in context for every later
# call of the session, so body size is paid per turn, not once. The authoring standard is ~200 lines;
# this budget is ~3x that (bundled skills average ~20k chars). The hard cap in skill_manager_tool
# (100k) is a safety stop, not a target — agent-authored skills grew to sit right under it.
_BODY_SOFT_BUDGET_CHARS = 24_000

ERROR = "error"
WARNING = "warning"


@dataclass
class LintFinding:
    """A single lint result. ``severity`` is advisory metadata for the caller."""

    severity: str  # ERROR | WARNING
    rule: str
    message: str


def _err(rule: str, message: str) -> LintFinding:
    return LintFinding(ERROR, rule, message)


def _warn(rule: str, message: str) -> LintFinding:
    return LintFinding(WARNING, rule, message)

def _strip_code_blocks(body: str) -> str:
    """Remove fenced code blocks so prose-only checks don't fire on examples."""
    return re.sub(r"```.*?```", "", body, flags=re.DOTALL)


def _check_frontmatter(frontmatter: dict[str, Any], skill_dir: Optional[Path]) -> Iterator[LintFinding]:
    name = str(frontmatter.get("name", "")).strip()
    if name and not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        yield _err("name-format", f"name '{name}' must be lowercase letters, digits, hyphens, "
                   f"and underscores only.")
    if skill_dir is not None and name and name != skill_dir.name:
        yield _err("name-dir-mismatch", f"frontmatter name '{name}' does not match directory "
                   f"'{skill_dir.name}'; they must be identical.")
    # Measure the raw authored value: extract_skill_description() already
    # truncates to the prompt budget, so it can never exceed the limit.
    desc = str(frontmatter.get("description", "")).strip().strip("'\"")
    limit = get_skill_desc_limit()
    if len(desc) > limit:
        yield _warn("description-length",
                    f"description is {len(desc)} chars; the skill index shows "
                    f"{limit} and clips the rest, losing routing "
                    f"signal. Keep it to one sentence.")
    hits = [w for w in _MARKETING_WORDS if re.search(rf"\b{re.escape(w)}\b", desc.lower())]
    if hits:
        yield _warn("description-marketing",
                    f"description contains marketing words {hits}; state the capability, not adjectives.")
    for key in ("version", "author", "license"):
        if key not in frontmatter:
            yield _warn("missing-metadata", f"frontmatter is missing '{key}'; every peer skill has it.")
    meta = frontmatter.get("metadata")
    hermes_meta = meta.get("hermes") if isinstance(meta, dict) else None
    if not isinstance(hermes_meta, dict):
        yield _warn("missing-metadata", "frontmatter is missing metadata.hermes.{tags, related_skills}.")
    elif "tags" not in hermes_meta:
        yield _warn("missing-metadata", "metadata.hermes.tags is missing.")
    author = str(frontmatter.get("author", ""))
    if author and author.strip().lower() in ("hermes", "agent", "hermes agent") and (
        author != "Hermes Agent"):
        yield _warn("author-caps", f"author '{author}' should be 'Hermes Agent' (proper caps) "
                    f"or a real contributor name.")
    platforms = frontmatter.get("platforms")
    if platforms:
        valid = {"linux", "macos", "windows", "darwin"}
        items = platforms if isinstance(platforms, list) else [platforms]
        bad = [p for p in items if str(p).lower() not in valid]
        if bad:
            yield _warn("platforms-value", f"platforms contains unrecognized value(s) {bad}; "
                        f"expected a subset of {sorted(valid)}.")


def _known_tool_names() -> set[str]:
    """Every registered tool, plus the static toolset table's tools whose plugin is not loaded here.

    Plugin and MCP tools are only visible once registered, which is why an unknown *tool* name is a
    warning, never an error."""
    discover_builtin_tools()  # already-imported modules are a no-op; a bare CLI registry starts empty
    names: set[str] = set()
    for toolset in toolsets.TOOLSETS:
        names.update(toolsets.resolve_toolset(toolset, include_registry=False))
    names.update(registry.get_all_tool_names())
    return names


def _owning_toolsets(name: str) -> set[str]:
    """The toolsets that the tools *name* selects are registered under (empty when none is loaded here)."""
    return {owner for tool in toolsets.resolve_toolset(name) if (owner := registry.get_toolset_for_tool(tool))}


def _prompt_toolset_names() -> set[str]:
    """Toolset names the prompt can match: the ones tools register under, which is what it compares with.

    ``TOOLSETS`` differs both ways. It lacks ``browser-use``, and it holds names that only select tools
    (``search``, ``hermes-cli``). A static name none of whose tools is loaded here (``x_search`` without
    its plugin) is kept: known but unavailable is never a finding."""
    discover_builtin_tools()
    return set(registry.get_registered_toolset_names()) | {
        name for name in toolsets.TOOLSETS if not _owning_toolsets(name)}


def _check_conditions(frontmatter: dict[str, Any]) -> Iterator[LintFinding]:
    """Conditional-activation names must be ones the prompt can match.

    ``_skill_should_show`` (prompt builder) hides a skill when a ``requires_*`` name is absent from the
    session, and it cannot tell a typo (``files``) from a toolset that is valid but unavailable on this
    box, so it stays silent for both. Lint runs where the registry is knowable: a name that only selects
    tools, or a near-miss of a registered toolset, is an author mistake (error); any other unknown name
    may come from a plugin or MCP server not loaded here (warning), as may every unknown tool name."""
    if _condition_names is None:
        return
    conditions = extract_skill_conditions(frontmatter)
    toolset_names: Optional[set[str]] = None
    tool_names: Optional[set[str]] = None
    for key in ("requires_toolsets", "fallback_for_toolsets"):
        for name in _condition_names(conditions.get(key)):
            if toolset_names is None:
                toolset_names = _prompt_toolset_names()
            if name in toolset_names:
                continue
            # An MCP server's name depends on the user's config, so another server is no near-miss.
            known = sorted(n for n in toolset_names if not n.startswith("mcp-"))
            if owners := sorted(_owning_toolsets(name)):
                use = ", ".join(map(repr, owners)) if len(owners) <= 3 else "the toolsets the skill needs"
                yield _err("unknown-toolset", f"metadata.hermes.{key} names '{name}', which selects tools but is "
                           f"not a toolset they register under; name {use} instead. As written, {_effect(key)}.")
            elif close := get_close_matches(name, known, n=1, cutoff=0.6):
                yield _err("unknown-toolset", f"metadata.hermes.{key} names '{name}', which is not a "
                           f"registered toolset — did you mean '{close[0]}'? As written, {_effect(key)}.")
            else:
                yield _warn("unknown-toolset", f"metadata.hermes.{key} names '{name}', which no toolset "
                            f"registered here matches. Unless a plugin or MCP server (as 'mcp-<server>') "
                            f"provides it, {_effect(key)}.")
    for key in ("requires_tools", "fallback_for_tools"):
        for name in _condition_names(conditions.get(key)):
            if tool_names is None:
                tool_names = _known_tool_names()
            if name in tool_names:
                continue
            close = get_close_matches(name, sorted(tool_names), n=1, cutoff=0.6)
            hint = f" — did you mean '{close[0]}'?" if close else "."
            yield _warn("unknown-tool", f"metadata.hermes.{key} names '{name}', which no registered "
                        f"tool matches here{hint} Unless a plugin or MCP server provides it, {_effect(key)}.")


def _effect(key: str) -> str:
    """What one unmatched entry does. The gate hides a skill when any ``requires_*`` name is missing or any
    ``fallback_for_*`` primary is present, so a bad fallback entry says nothing about the other entries."""
    if key.startswith("requires_"):
        return "the skill is hidden from every session"
    return "this entry will not hide the fallback skill when the intended primary is available"


def _check_body(body: str, skill_dir: Optional[Path]) -> Iterator[LintFinding]:
    if len(body) > _BODY_SOFT_BUDGET_CHARS:
        yield _warn("oversized-body",
                    f"SKILL.md body is {len(body):,} chars (~{len(body) // 4:,} tokens); skill_view loads "
                    f"all of it and it stays in context for every later call of the session. Keep the "
                    f"always-on rules here (~200 lines) and move topic depth into references/<topic>.md, "
                    f"linked from the body.")
    # Only backtick-wrapped mentions in PROSE (not fenced code): bare words are too noisy.
    prose = _strip_code_blocks(body)
    for util, tool in _SHELL_UTIL_TO_TOOL.items():
        if re.search(rf"`{re.escape(util)}`", prose):
            yield _warn("shell-utility-reference",
                        f"prose references `{util}`; name the native tool `{tool}` instead.")
    if not any(re.search(rf"^#+\s+{re.escape(s)}", body, re.MULTILINE) for s in _EXPECTED_SECTIONS):
        yield _warn("missing-section", "no '## When to Use' section found; skills need explicit "
                    "trigger conditions near the top.")
    # Incident-log shape: a skill body dense in PR/issue numbers is narrating history instead of
    # stating rules. Threshold is per 1k chars so a long body with one citation is fine.
    refs = len(re.findall(r"(?<![\w/])#\d{3,6}\b|\b(?:PR|issue)\s*#?\d{3,6}\b", prose))
    if refs >= _INCIDENT_REF_MIN and refs / max(len(prose), 1) * 1000 >= _INCIDENT_REF_PER_KCHAR:
        yield _warn("incident-log-shape", f"{refs} PR/issue references in prose; write the generalizable "
                    "rule + why and drop the incident numbers — the rule must stand without the story.")
    if skill_dir is None:
        return
    # Dangling links. Only references/, templates/, assets/ are reliably skill-owned;
    # `scripts/` is excluded because dev skills legitimately cite repo-root scripts.
    seen: set[str] = set()
    for match in re.finditer(r"(references|templates|assets)/[\w./-]+", body):
        rel = match.group(0)
        if rel in seen or "*" in rel or rel.endswith("/"):  # dupes, placeholders, globs
            continue
        seen.add(rel)
        if not (skill_dir / rel).exists():
            yield _warn("dangling-reference", f"body references '{rel}' but that file "
                        f"does not exist in the skill directory.")


def _check_files(frontmatter: dict[str, Any], skill_dir: Path) -> Iterator[LintFinding]:
    # Bundled scripts using POSIX-only primitives require a platforms: declaration.
    scripts_dir = skill_dir / "scripts"
    offenders: dict[str, list[str]] = {}
    if not frontmatter.get("platforms") and scripts_dir.is_dir():
        for script in scripts_dir.rglob("*"):
            if not script.is_file() or script.suffix not in (".py", ".sh", ".bash"):
                continue
            try:
                text = script.read_text(encoding="utf-8-sig", errors="ignore")
            except OSError:
                continue
            hit = [p for p in _POSIX_PRIMITIVES if p in text]
            if hit:
                offenders[script.name] = hit
    if offenders:
        detail = "; ".join(f"{k}: {v}" for k, v in offenders.items())
        yield _warn("platforms-gating",
                    f"scripts use POSIX-only primitives ({detail}) but no 'platforms:' frontmatter is "
                    f"declared. Fix cross-platform or gate with platforms: [linux, macos].")
    for fname in _FORBIDDEN_FILES:
        if (skill_dir / fname).exists():
            yield _warn("forbidden-file",
                        f"skill ships '{fname}'; skills should not include scaffolding/config files.")
    refs_dir = skill_dir / "references"
    if refs_dir.is_dir():
        n_refs = sum(1 for p in refs_dir.rglob("*.md") if not any(part.startswith("_") for part in p.parts))
        if n_refs > _MAX_REFERENCE_FILES:
            yield _warn("references-sprawl",
                        f"{n_refs} files under references/; that is a per-session log, not topical depth. "
                        "Merge same-topic files into one rule set and drop incident narration.")


def lint_content(content: str, *, skill_dir: Optional[Path] = None) -> list[LintFinding]:
    """Lint raw SKILL.md *content*.

    ``skill_dir`` enables on-disk checks (name/dir match, dangling links, POSIX
    gating, forbidden files); without it only content checks run, which is what
    the create path needs before the file exists.
    """
    frontmatter, body = parse_frontmatter(content)
    findings = (list(_check_frontmatter(frontmatter, skill_dir)) + list(_check_conditions(frontmatter))
                + list(_check_body(body, skill_dir)))
    if skill_dir is not None:
        findings += _check_files(frontmatter, skill_dir)
    return findings


def lint_skill(skill_md_path: Path) -> list[LintFinding]:
    """Lint a SKILL.md file on disk, with all on-disk checks enabled."""
    skill_md_path = Path(skill_md_path)
    content = skill_md_path.read_text(encoding="utf-8-sig", errors="ignore")
    return lint_content(content, skill_dir=skill_md_path.parent)
