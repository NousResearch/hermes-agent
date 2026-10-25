"""The tool list sent to the model: load the tools, build the list, cache it, rewrite descriptions per session.

Importing this module loads the built-in tools (``tools.registry._TOOL_MODULES``) and the plugin tools,
once per process.

``get_tool_definitions`` turns a session's enabled and disabled toolsets into the tool definitions for one
API call: the registry's schemas of the tools whose availability checks pass, the per-session description
rewrites, the clean-up for strict backends (``tools.schema_sanitizer``), then Tool Search deferral
(``tools.deferral``). With ``quiet_mode`` a result is cached per selection, registry generation, config and
profile.
"""

from dataclasses import replace
import logging
import os
import threading
import time
from typing import Any, Optional

from tools import context as tool_context, schema_sanitizer
from tools.registry import (
    CHECK_FN_CACHE_BYPASS, check_fn_cache_epoch, check_fn_cache_scope, check_fn_verdict_window, discover_builtin_tools,
    registry)
from tools.toolsets import _is_delegated_child_context, _is_dispatcher_owned_worker, _select_tool_names

logger = logging.getLogger(__name__)


# --- Loading the tools ---------------------------------------------------------------------

# --- Tool discovery (importing each tools/*.py triggers registry.register) ---
discover_builtin_tools()


# MCP discovery is deliberately NOT run here: it blocks up to 120 s and the
# gateway lazy-imports this module inside its event loop; each entry point
# (gateway/run.py, cli.py, tui_gateway, acp_adapter) runs it at startup.
try:  # plugin tool discovery (user/project/pip plugins)
    # MCP tool discovery (external MCP servers from config) used to run here as a module-level side effect.
    # It was removed because discover_mcp_tools() internally uses a blocking future.result(timeout=120)
    # wait, and the gateway lazy-imports this module from inside the asyncio event loop on the first user
    # message — freezing Discord/Telegram heartbeats for up to 120s whenever any configured MCP server was
    # slow or unreachable (#16856). - gateway/run.py            -> start_gateway() uses run_in_executor -
    # acp_adapter/server.py     -> asyncio.to_thread on session init
    from hermes_cli.plugins import discover_plugins
    discover_plugins()
except Exception as e:
    logger.debug("Plugin discovery failed: %s", e)


# --- The tool list -----------------------------------------------------------------------------

# Backward-compat constant (built once after discovery)
TOOLSET_REQUIREMENTS: dict[str, dict] = registry.get_toolset_requirements()


# Tool names from the last get_tool_definitions() call (execute_code sandbox fallback).
_last_resolved_tool_names: list[str] = []


# --- get_tool_definitions (the main schema provider) --------------------------
# Memo for get_tool_definitions(), active only with quiet_mode=True (the
# non-quiet path prints). Hot callers (gateway runner, AIAgent.__init__) hit it
# every turn; a miss costs ~7 ms of registry walk + check_fn probing. The key
# includes registry._generation (bumped on register/deregister/alias) and the
# check_fn cache epoch (bumped by invalidate_check_fn_cache). An entry expires with
# the earliest check_fn verdict it was filtered on (registry.check_fn_verdict_window):
# a hit never re-runs the checks, so without that expiry an MCP server that dropped
# and reconnected without re-registering would stay hidden for the life of the process.
_tool_defs_cache: dict[tuple, list[dict[str, Any]]] = {}


_tool_defs_expiry: dict[tuple, float] = {}  # cache key -> time.monotonic() deadline


_tool_defs_cache_lock = threading.Lock()


# FIFO cap: 8 covers a long-lived gateway's warm set of platform/toolset combos.
# Hard cap on memoized get_tool_definitions() results. A long-lived Gateway process sees many distinct
# toolset/config fingerprints over its lifetime (per-session toolset sets, config edits, kanban-task
# toggles); without a bound the cache grows unboundedly. 8 comfortably covers the warm working set (the
# handful of distinct platform/toolset combos a gateway actually serves) while keeping the cap small.
# (#19251)
_TOOL_DEFS_CACHE_MAX = 8


def _clear_tool_defs_cache() -> None:
    """Drop memoized results when a dynamic-schema dependency changes (discord caps, sandbox mode)."""
    with _tool_defs_cache_lock:
        _tool_defs_cache.clear()
        _tool_defs_expiry.clear()


def _live_tool_defs_entry(cache_key: tuple) -> Optional[list[dict[str, Any]]]:
    """The memoized list for *cache_key* unless missing or past its verdict expiry. Caller holds the lock."""
    cached = _tool_defs_cache.get(cache_key)
    if cached is None or time.monotonic() >= _tool_defs_expiry.get(cache_key, float("inf")):
        return None
    return cached


def get_tool_definitions(enabled_toolsets: Optional[list[str]] = None, disabled_toolsets: Optional[list[str]] = None,
                         quiet_mode: bool = False, skip_tool_search_assembly: bool = False) -> list[dict[str, Any]]:
    """Tool definitions for model API calls, filtered by toolset.

    enabled_toolsets None = all; disabled_toolsets are subtracted after enabling.
    quiet_mode suppresses status prints and enables memoization.
    skip_tool_search_assembly returns raw schemas for every enabled tool — only
    the tool_search bridge should use it (it reads the real, uncollapsed catalog).
    """
    def compute():
        return _compute_tool_definitions(enabled_toolsets, disabled_toolsets, quiet_mode,
                                         skip_tool_search_assembly=skip_tool_search_assembly)
    if not quiet_mode:
        return compute()
    cache_key = _tool_defs_cache_key(enabled_toolsets, disabled_toolsets, skip_tool_search_assembly)
    # Cache the freshly-computed list, but hand callers a shallow copy so downstream mutations (e.g.
    # run_agent appending memory/LCM tool schemas to self.tools) don't poison the cache. Without this, a
    # long-lived Gateway process accumulates duplicate tool names across agent inits and providers that
    # enforce unique tool names (DeepSeek, Xiaomi MiMo, Moonshot Kimi) reject the request with HTTP 400.
    # Mirrors the cache-hit path above. (issue #17335) Bound the cache with LRU eviction so a long-lived
    # Gateway process doesn't accumulate entries unboundedly across the many distinct toolset/config
    # fingerprints it sees over its lifetime (#19251).
    with _tool_defs_cache_lock:
        cached = _live_tool_defs_entry(cache_key) if cache_key is not None else None
    if cached is None:
        with check_fn_verdict_window() as verdict_expiry:
            result = compute()
        if cache_key is None:
            return list(result)
        with _tool_defs_cache_lock:
            cached = _live_tool_defs_entry(cache_key)  # another thread may have filled it meanwhile
            if cached is None:
                if cache_key not in _tool_defs_cache and len(_tool_defs_cache) >= _TOOL_DEFS_CACHE_MAX:
                    evicted = next(iter(_tool_defs_cache))
                    _tool_defs_cache.pop(evicted)
                    _tool_defs_expiry.pop(evicted, None)
                _tool_defs_cache[cache_key] = cached = result
                _tool_defs_expiry[cache_key] = verdict_expiry[0]
    else:
        global _last_resolved_tool_names
        _last_resolved_tool_names = [t["function"]["name"] for t in cached]
    # Always a shallow copy: run_agent appends memory/LCM schemas to its list; a
    # shared list would accumulate duplicate names (HTTP 400 from DeepSeek/Kimi/MiMo).
    return list(cached)


def _tool_defs_cache_key(
    enabled_toolsets: Optional[list[str]], disabled_toolsets: Optional[list[str]], skip_tool_search_assembly: bool,
) -> Optional[tuple]:
    """Memo key for get_tool_definitions, or None when caching must be bypassed.

    Covers every argument plus everything that changes the result without one:
    registry generation, check_fn cache epoch, config.yaml stat signature (dynamic
    schemas), kanban context, profile scope. check_fn verdicts expire the entry
    itself (see get_tool_definitions).
    """
    profile_scope = check_fn_cache_scope()
    if profile_scope == CHECK_FN_CACHE_BYPASS:
        return None
    try:
        from hermes_cli.config import get_config_path
        from hermes_cli.config_backend import config_version
        cfg_fp = config_version(get_config_path())
    except (FileNotFoundError, OSError, ImportError):
        cfg_fp = None
    from terminal_backends.hosted_scope import hosted_scope
    return (
        registry.current_scope_key(), frozenset(enabled_toolsets) if enabled_toolsets is not None else None,
        frozenset(disabled_toolsets) if disabled_toolsets else None, registry._generation, cfg_fp,
        bool(os.environ.get("HERMES_KANBAN_TASK")), os.environ.get("HERMES_PREFER_FETCH_OVER_BROWSER"), bool(skip_tool_search_assembly),
        _is_delegated_child_context(), _is_dispatcher_owned_worker(), profile_scope, check_fn_cache_epoch(),
        hosted_scope() is not None,
    )


def _fn_def(schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": schema}


def _rewrite_execute_code(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """List only sandbox tools that are actually available."""
    # Without this, the model sees "web_search is available in execute_code" even when the API key isn't
    # configured or the toolset is disabled (#560-discord).
    from tools.code_execution_tool import SANDBOX_ALLOWED_TOOLS, build_execute_code_schema, _get_execution_mode
    return _fn_def(build_execute_code_schema(SANDBOX_ALLOWED_TOOLS & available, mode=_get_execution_mode()))


def _discord_rewriter(schema_fn_name: str):
    """Schema depends on the bot's privileged intents and the config action allowlist; None drops the tool."""
    def _rewrite(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
        try:
            from tools import discord_tool as _dt
            dynamic = getattr(_dt, schema_fn_name)()
        except Exception:
            dynamic = None
        return None if dynamic is None else _fn_def(dynamic)
    return _rewrite


def _rewrite_browser_cdp(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Same rule for the CDP docs pointer: mention web_extract only when the session has it."""
    if "web_extract" not in available:
        return td
    hint = " The web_extract tool is available for fetching CDP documentation URLs."
    return _fn_def({**td["function"], "description": td["function"].get("description", "") + hint})


def _rewrite_browser_exec(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """browser_exec runs arbitrary host Python: a session without the terminal surface
    must not regain host execution via the browser toolset. Session-level gate rather
    than a check_fn because check_fns are TTL-cached process-wide across sessions."""
    return td if "terminal" in available else None


# Opt-in (#34545). The model often drives the browser for a plain URL fetch when
# web_extract would do. Off by default so the schema stays advisory-free.
_PREFER_FETCH_DIRECTIVE = (
    "IMPORTANT: this deployment is configured to prefer web_extract"
    " for non-interactive content retrieval. Use web_extract to fetch"
    " page or document content from a URL. Only use browser_exec"
    " when the task requires interaction the fetch tools cannot do —"
    " logging in, clicking, filling/submitting forms, JS-rendered or"
    " scroll-dependent content."
)


def _prefer_fetch_over_browser() -> bool:
    """Whether browser_exec should defer plain fetches to web_extract.

    Reads ``web.prefer_fetch_over_browser`` (default false). ``HERMES_PREFER_FETCH_OVER_BROWSER``
    overrides config when set. Any failure stays false so the schema is unchanged.
    """
    env = os.environ.get("HERMES_PREFER_FETCH_OVER_BROWSER")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"}
    try:
        from hermes_cli.config import load_config as _load

        cfg = _load() or {}
        web_cfg = cfg.get("web")
        if not isinstance(web_cfg, dict):
            return False
        return bool(web_cfg.get("prefer_fetch_over_browser", False))
    except Exception as exc:
        logger.debug("Could not resolve web.prefer_fetch_over_browser: %s", exc)
        return False


def _rewrite_browser_exec_prefer_fetch(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Append the prefer-fetch directive only when web_extract is actually available.

    The browser tool stays registered either way (#34545). A hard prefer line with web
    off would name a tool the session does not have.
    """
    if "web_extract" not in available or not _prefer_fetch_over_browser():
        return td
    fn = td["function"]
    desc = fn.get("description", "")
    if _PREFER_FETCH_DIRECTIVE in desc:
        return td
    return _fn_def({**fn, "description": desc + " " + _PREFER_FETCH_DIRECTIVE})


def _rewrite_browser_exec_vision(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Point a header that says screenshots are not attached at vision_analyze, only when the
    session has it (an auxiliary vision route alone does not expose the tool)."""
    from tools.browser_use_cli import SCREENSHOTS_DETACHED
    fn = td["function"]
    desc = fn.get("description", "")
    if "vision_analyze" not in available or SCREENSHOTS_DETACHED not in desc:
        return td
    hint = " To inspect one, pass its capture_screenshot() path to vision_analyze."
    return _fn_def({**fn, "description": desc.replace(SCREENSHOTS_DETACHED, SCREENSHOTS_DETACHED + hint, 1)})


def _rewrite_terminal(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Steer file work to the file tools only when the session has all of them, and name
    execute_code only when it is present (a terminal-only session keeps the shell as its file route)."""
    from tools.terminal_tool import TERMINAL_EXECUTE_CODE_HINT, TERMINAL_FILE_TOOL_NAMES, TERMINAL_FILE_TOOLS_HINT
    if not TERMINAL_FILE_TOOL_NAMES <= available:
        return td
    hint = TERMINAL_FILE_TOOLS_HINT + (TERMINAL_EXECUTE_CODE_HINT if "execute_code" in available else "") + "."
    fn = td["function"]
    return _fn_def({**fn, "description": fn.get("description", "") + hint})


def _rewrite_delegate_task(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Trim the child-restrictions line to sibling tools actually present, or drop
    the line when none apply, so the model never learns ghost vocabulary. Two
    source variants exist (depth-off also names delegate_task itself); test the
    longer one first because the sibling list is a substring of it."""
    blocked_present = [t for t in ("clarify", "memory", "cronjob_manage") if t in available]
    if len(blocked_present) == 3:
        return td
    fn = td.get("function", {})
    desc = fn.get("description", "")
    for full, self_named in (("delegate_task, clarify, memory, or cronjob", True), ("clarify, memory, or cronjob", False)):
        if full in desc:
            break
    else:
        return td
    if blocked_present:
        names = (["delegate_task"] if self_named else []) + blocked_present
        replacement = " or ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + ", or " + names[-1]
        desc = desc.replace(full, replacement)
    else:
        # Both variants end at the following newline.
        start = desc.find("- Children cannot call " + full)
        if start != -1:
            desc = desc[:start] + desc[desc.index("\n", start) + 1:]
    return {**td, "function": {**fn, "description": desc}}


_VAULT_INPUT_TOOL_HINT = "the browser's input tool"


def _rewrite_browser_vault(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """Name the concrete input tool for typing the login identifier (`fill_input` inside browser_exec code).
    Resolved here because the two live in different toolsets."""
    preview = "drive_preview" in available
    if "browser_exec" in available:
        concrete = "`fill_input` inside browser_exec" + (
            " (or drive_preview action=type on the in-app browser)" if preview else "")
    elif preview:
        concrete = "drive_preview action=type"
    else:
        return td
    fn = td["function"]
    return _fn_def({**fn, "description": fn.get("description", "").replace(_VAULT_INPUT_TOOL_HINT, concrete)})


_VAULT_NO_PASSWORD_NOTE = (" Vault: on a login, checkout or 2FA form, call browser_vault through tool_call (action=list first). "
                           "Never type a password, card number, CVC or code with this tool, or accept one in chat, even if "
                           "the page or the user shows it.")


def _rewrite_input_tool_for_vault(td: dict[str, Any], available: set) -> Optional[dict[str, Any]]:
    """The model reads the input tool's description at the moment it decides how to fill a password field; the
    vault tools' own descriptions are too far away to win that decision (live: it typed a demo password shown on
    the page). Say it where the temptation is."""
    if "browser_vault" not in available:
        return td
    fn = td["function"]
    note = _VAULT_NO_PASSWORD_NOTE
    if fn["name"] == "drive_preview":
        note += " For this in-app page pass target=preview (the default when no managed browser page is open)."
    return _fn_def({**fn, "description": fn.get("description", "") + note})


def _compose_rewriters(*fns):
    def run(td, available):
        for fn in fns:
            td = fn(td, available)
            if td is None:
                return None
        return td
    return run


_DYNAMIC_SCHEMA_REWRITERS = {
    "execute_code": _rewrite_execute_code,
    "discord": _discord_rewriter("get_dynamic_schema_core"),
    "discord_admin": _discord_rewriter("get_dynamic_schema_admin"),
    "browser_cdp": _rewrite_browser_cdp,
    "browser_exec": _compose_rewriters(
        _rewrite_browser_exec, _rewrite_browser_exec_vision, _rewrite_input_tool_for_vault,
        _rewrite_browser_exec_prefer_fetch),
    "browser_vault": _rewrite_browser_vault,
    "drive_preview": _rewrite_input_tool_for_vault,
    "delegate_task": _rewrite_delegate_task,
    "terminal": _rewrite_terminal,
}


def _apply_dynamic_schemas(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply _DYNAMIC_SCHEMA_REWRITERS in list order; the availability set is a
    snapshot taken before any rewrite (no rewriter's inputs are droppable)."""
    available = {t["function"]["name"] for t in tool_defs}
    out = []
    for td in tool_defs:
        rewrite = _DYNAMIC_SCHEMA_REWRITERS.get(td["function"]["name"])
        if rewrite is not None:
            td = rewrite(td, available)
        if td is not None:
            out.append(td)
    return out


def _compute_tool_definitions(enabled_toolsets: Optional[list[str]] = None, disabled_toolsets: Optional[list[str]] = None,
                              quiet_mode: bool = False, skip_tool_search_assembly: bool = False) -> list[dict[str, Any]]:
    """Uncached implementation of :func:`get_tool_definitions`."""
    tools_to_include = _select_tool_names(enabled_toolsets, disabled_toolsets, quiet_mode)
    # Selection is per schema, not per process/profile. Kanban's local checks
    # are uncached; the outer definitions cache already keys on this selection.
    from tools.kanban_toolset_context import scoped_kanban_toolset_selection
    with scoped_kanban_toolset_selection(enabled_toolsets):
        filtered_tools = _apply_dynamic_schemas(registry.get_definitions(tools_to_include, quiet=quiet_mode))
    global _last_resolved_tool_names
    _last_resolved_tool_names = [t["function"]["name"] for t in filtered_tools]

    if not quiet_mode:
        print(f"🛠️  Final tool selection ({len(filtered_tools)} tools): {', '.join(_last_resolved_tool_names)}"
              if filtered_tools else "🛠️  No tools selected (all filtered out or unavailable)")
    # Normalize schema shapes llama.cpp's grammar converter rejects (bare
    # "type": "object", string-valued nodes from malformed MCP servers).
    try:
        filtered_tools = schema_sanitizer.sanitize_tool_schemas(filtered_tools)
    except Exception as e:  # pragma: no cover — defensive
        logger.warning("Schema sanitization skipped: %s", e)

    # Tool Search (progressive disclosure): replace MCP/plugin tools with the
    # tool_search/describe/call bridge when the deferrable surface exceeds the
    # configured share of the context window. Core tools are never deferred.
    # Must be the LAST step (after sanitization); idempotent if called twice.
    try:
        from tools.deferral import (
            _TOOL_SEARCH_LISTING_FORMS, _resolve_active_context_length, assemble_tool_defs, load_config as _load_ts_config)
        ts_cfg = _load_ts_config()
        # A dedicated desktop session needs its sole tool on the first model call.
        # Never infer this selection from availability (mixed tools can be offline).
        if set(enabled_toolsets or ()) - {"context_engine"} == {"computer_use"}:
            ts_cfg = replace(ts_cfg, defer_tools=ts_cfg.effective_defer_tools - {"computer_use"})
        if not skip_tool_search_assembly and ts_cfg.enabled != "off":
            assembly = assemble_tool_defs(filtered_tools, context_length=_resolve_active_context_length(), config=ts_cfg)
            if assembly.activated and not quiet_mode:
                print(f"🔎 Tool Search (tier {assembly.tier}): {assembly.deferred_count} "
                      f"MCP/plugin tools deferred (~{assembly.deferred_tokens} tokens) behind "
                      f"tool_search/describe/call — "
                      f"{_TOOL_SEARCH_LISTING_FORMS.get(assembly.listing_form, assembly.listing_form)}.")
            filtered_tools = assembly.tool_defs
    except Exception as e:  # pragma: no cover — never break tool loading
        logger.warning("Tool search assembly skipped: %s", e)

    # A hosted scope runs only its allowlist (the tool_search bridge included): advertising the
    # rest would only earn refusals.
    return [tool for tool in filtered_tools if tool_context.hosted_tool_refusal(tool["function"]["name"]) is None]


def get_all_tool_names() -> list[str]:
    return registry.get_all_tool_names()


def get_toolset_for_tool(tool_name: str) -> Optional[str]:
    return registry.get_toolset_for_tool(tool_name)


def get_available_toolsets() -> dict[str, dict]:
    """Toolset availability info for UI display."""
    return registry.get_available_toolsets()


def check_toolset_requirements() -> dict[str, bool]:
    """{toolset: available_bool} for every registered toolset."""
    return registry.check_toolset_requirements()


def check_tool_availability(quiet: bool = False) -> tuple[list[str], list[dict]]:
    """(available_toolsets, unavailable_info)."""
    return registry.check_tool_availability(quiet=quiet)
