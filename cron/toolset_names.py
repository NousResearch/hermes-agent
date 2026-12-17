"""Name checks for a cron job's per-job ``enabled_toolsets`` allowlist.

``AIAgent(enabled_toolsets=[...])`` matches names against the registry and silently ignores a name
that matches nothing. A job stored with a typo therefore runs with ZERO tools while it still
records ``last_status: "ok"``. Nothing in the ledger shows it, but a message-only job shows it to
the recipient: with no tools offered a reasoning model can end its turn with empty content, and the
reasoning-only promote path (``agent/turn_final_response.py``) then delivers the planning monologue
as the answer. An explicit ``[]`` is the documented zero-toolset allowlist (#82010), not a typo.

"Known" is whatever ``hermes_cli.toolset_validation.saved_toolset_resolver`` accepts for a saved
``platform_toolsets`` list: static and plugin toolsets, aliases, ``hermes-<platform>`` bundles, a
configured MCP server by bare name or ``mcp-<server>`` (also while disabled or not yet connected)
and the ``no_mcp`` sentinel.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_NO_TOOLS_WORDS = frozenset({"none", "null", "no", "off", "false"})


def _unknown_names(names: list[str], cfg: dict) -> list[str]:
    from hermes_cli.toolset_validation import saved_toolset_resolver

    is_known = saved_toolset_resolver(cfg or {})
    return [name for name in names if not is_known(name)]


def _hint(unknown: list[str], cfg: dict) -> str:
    if any(name.lower() in _NO_TOOLS_WORDS for name in unknown):
        return (' To run a job with no tools, pass an empty list (or use no_agent);'
                ' "none" is not a toolset name.')
    from hermes_cli.toolset_validation import saved_toolset_resolver

    is_known = saved_toolset_resolver(cfg or {})
    singular = [name[:-1] for name in unknown if name.endswith("s") and is_known(name[:-1])]
    return f" Did you mean {singular!r}?" if singular else ""


def check_toolset_names(names: list[str]) -> list[str]:
    """Return *names* unchanged, or raise ValueError naming every unknown toolset.

    Used when a job is stored. The check needs the user's config to recognise configured MCP
    servers; if the config cannot be read the names are not judged here, and the run-time guard
    (:func:`usable_cron_toolsets`) still covers them.
    """
    if not names:
        return names
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        unknown = _unknown_names(names, cfg)
    except Exception:
        logger.debug("enabled_toolsets name check skipped: config unreadable", exc_info=True)
        return names
    if unknown:
        raise ValueError(
            f"Unknown toolset(s) {unknown!r} in enabled_toolsets: a job stored with an unknown "
            f"name runs with no tools while still reporting success.{_hint(unknown, cfg)} "
            "Run `hermes tools` or see `hermes cron create --help` for valid names.")
    return names


def usable_cron_toolsets(per_job: list[str], job_id: Any, cfg: Optional[dict]) -> list[str]:
    """Drop names that match no toolset from a stored per-job allowlist; refuse the run if none are left.

    Covers jobs stored before :func:`check_toolset_names` existed, or edited in ``jobs.json``.
    When some names are valid the run proceeds on those and the rest is logged. When every name is
    unknown the run is refused, like a failed platform-toolset lookup: falling through to the
    platform default would be WIDER than the job asked for (#111380). The raise reaches
    ``run_job``'s failure path, which records the error on the job and opens an incident.
    """
    cfg = cfg or {}
    unknown = _unknown_names(per_job, cfg)
    if not unknown:
        return per_job
    known = [name for name in per_job if name not in unknown]
    logger.error(
        "Job '%s': unknown toolset(s) %s in enabled_toolsets; fix it with `hermes cron edit %s`.%s",
        job_id, unknown, job_id,
        f" Running with {known} only." if known else " Refusing the run: no valid toolset left.")
    if known:
        return known
    raise RuntimeError(
        "Cron toolset resolution failed, so this run was refused rather than run with no tools: "
        f"enabled_toolsets {per_job!r} names no known toolset. Fix it with `hermes cron edit {job_id}`.")
