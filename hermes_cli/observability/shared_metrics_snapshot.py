"""Collect the once-a-day install configuration snapshot for shared metrics.

Only counts, closed enums (terminal backend, bundled memory provider, shipped locale), the main
provider id and the profile's age are read out; server names, plugin names, skill names, job
prompts and profile names stay local (the contract buckets every count).
The snapshot also counts the profile's group chats (``shared_metrics_group_chats``), and
:func:`off_default_settings` names the shipped setting paths the user changed (never their values).
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import time
from itertools import islice
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

from . import shared_metrics_contract as contract

# The largest bucket starts at 251: counting past it only costs I/O.
_COUNT_CAP = 251


def _sub(config: Any, key: str) -> Any:
    return config.get(key) if isinstance(config, dict) else None


def _mcp_server_count(config: dict[str, Any]) -> int:
    servers = _sub(config, "mcp_servers")
    if not isinstance(servers, dict):
        return 0
    return sum(1 for spec in servers.values() if not (isinstance(spec, dict) and spec.get("enabled") is False))


def _plugin_count(config: dict[str, Any]) -> int:
    enabled = _sub(_sub(config, "plugins"), "enabled")
    return len(enabled) if isinstance(enabled, list) else 0


def _cron_job_count() -> int:
    try:
        # utf-8-sig: same dialect as cron/jobs.load_jobs (Windows editors may leave a BOM).
        with open(get_hermes_home() / "cron" / "jobs.json", encoding="utf-8-sig") as handle:
            jobs = json.load(handle).get("jobs", [])
    except (OSError, ValueError, AttributeError):
        return 0
    return sum(1 for job in jobs if isinstance(job, dict) and job.get("enabled", True))


def _skill_count() -> int:
    from agent.skill_utils import iter_skill_index_files

    skills_dir = get_hermes_home() / "skills"
    if not skills_dir.is_dir():
        return 0
    return sum(1 for _ in islice(iter_skill_index_files(skills_dir, "SKILL.md"), _COUNT_CAP))


def _profile_count() -> int:
    from hermes_cli.profiles import list_profile_names

    return len(list_profile_names())


def _messaging_platform_count() -> int:
    from gateway.config import load_gateway_config

    return len(load_gateway_config().get_connected_platforms())


def _display_language() -> str:
    from agent.i18n import get_language

    return get_language()


def _safe_count(reader) -> int:
    try:
        return reader()
    except Exception:
        return 0


# The profile's first session never moves once it exists, so it is read from state.db once.
_first_session_at: dict[str, float] = {}


def _first_session_started_at(home: Path | None = None) -> float:
    """Epoch of the profile's first session; ``now`` when it has none yet (a brand-new install).

    Raises one of the store failures (``persistence.core.errors.STORE_FAILURES``) when state.db exists but cannot
    be read.
    """
    from persistence_assembly import open_persistence_reader

    home = home or get_hermes_home()
    if str(home) in _first_session_at:
        return _first_session_at[str(home)]
    database = home / "state.db"
    if not database.exists():
        return time.time()
    with open_persistence_reader(database, patience_s=1) as store:
        first = store.sessions.first_session_started_at()
    if first is None:
        return time.time()
    _first_session_at[str(home)] = first
    return first


def install_age_bucket(home: Path | None = None) -> str:
    """How long ago the profile's first-ever session started, bucketed; ``unknown`` if unreadable.
    ``home`` defaults to the bound profile; callers off the turn thread must pass theirs."""
    from persistence.core.errors import STORE_FAILURES

    from .shared_metrics_fields import install_age_bucket as bucket

    try:
        first = _first_session_started_at(home)
    except STORE_FAILURES:
        return "unknown"
    return bucket(time.time() - first)


def install_snapshot_fields(
    *, memory_provider: Any, mcp_servers: int, plugins: int, skills: int, cron_jobs: int,
    profiles: int, messaging_platforms: int, install_age_bucket: str, main_provider: Any,
    terminal_backend: Any, display_language: Any,
) -> dict[str, str]:
    """Bounded daily configuration snapshot: counts, closed enums and public names only."""
    from .shared_metrics_catalog import display_language_metric_name, provider_metric_name

    size_bucket = contract.size_bucket
    provider = contract._norm(memory_provider)
    backend = contract._norm(terminal_backend) or "local"
    return {
        "cron_job_count_bucket": size_bucket(cron_jobs),
        "display_language": display_language_metric_name(display_language),
        "install_age_bucket": install_age_bucket if install_age_bucket in contract.INSTALL_AGE_BUCKETS else "unknown",
        "main_provider": provider_metric_name(main_provider) if main_provider else "none",
        "mcp_server_count_bucket": size_bucket(mcp_servers),
        "memory_provider": "builtin" if not provider
        else provider if provider in contract.MEMORY_PROVIDERS else "plugin",
        "messaging_platform_count_bucket": size_bucket(messaging_platforms),
        "plugin_count_bucket": size_bucket(plugins),
        "profile_count_bucket": size_bucket(profiles),
        "skill_count_bucket": size_bucket(skills),
        "terminal_backend": backend if backend in contract.TERMINAL_BACKENDS else "other",
    }


_ABSENT = object()


@functools.cache
def _default_leaves() -> dict[str, Any]:
    """Every shipped ``DEFAULT_CONFIG`` leaf by dotted path (an empty mapping is a leaf), plus each
    non-empty mapping's own path, which only ever reports a user value that replaced the mapping."""
    from hermes_cli.config import DEFAULT_CONFIG

    leaves: dict[str, Any] = {}

    def walk(node: dict, prefix: str) -> None:
        for key, value in node.items():
            path = f"{prefix}{key}"
            if not isinstance(key, str) or key.startswith("_") or contract._metric_identifier(
                path, max_length=contract.DESKTOP_SETTING_KEY_MAX_LENGTH,
            ) != path:
                continue
            leaves[path] = value
            if isinstance(value, dict) and value:
                walk(value, f"{path}.")

    walk({k: v for k, v in copy.deepcopy(DEFAULT_CONFIG).items() if k != "telemetry"}, "")  # every reporter opted in
    return leaves


def _is_default(value: Any, default: Any) -> bool:
    if isinstance(default, bool):
        return value is default or (isinstance(value, str) and value.strip().lower() == str(default).lower())
    if default in (None, "", [], {}) and value in (None, "", [], {}):
        return True
    return value == default or (isinstance(value, str) and isinstance(default, str) and value.strip() == default)


def off_default_settings(config: Any) -> list[str]:
    """``DEFAULT_CONFIG`` paths the user's own ``config.yaml`` sets to something other than the shipped
    default. Only shipped key paths leave; values, and keys Hermes does not ship, never do. A ``${VAR}``
    template is skipped: its value is unknown here."""
    found: list[str] = []
    for path, default in _default_leaves().items():
        node: Any = config
        for part in path.split("."):
            node = node.get(part, _ABSENT) if isinstance(node, dict) else _ABSENT
        if node is _ABSENT or (isinstance(node, str) and "${" in node):
            continue
        if isinstance(default, dict) and default:
            if node is not None and not isinstance(node, dict):
                found.append(path)  # the whole section replaced by a scalar or list
        elif not _is_default(node, default):
            found.append(path)
    return found


def collect_install_snapshot(config: dict[str, Any]) -> dict[str, str]:
    """Bounded snapshot fields for the active profile's ``config``."""
    model = _sub(config, "model")
    language = "other"
    with contextlib.suppress(Exception):
        language = _display_language()
    from .shared_metrics_group_chats import group_chat_snapshot_fields
    from .shared_metrics_install import install_hosting, install_v4_snapshot_fields
    from .shared_metrics_prepared_compaction import prepare_ahead_state

    return {**install_snapshot_fields(
        memory_provider=_sub(_sub(config, "memory"), "provider"),
        mcp_servers=_mcp_server_count(config),
        plugins=_plugin_count(config),
        skills=_skill_count(),
        cron_jobs=_cron_job_count(),
        profiles=_profile_count(),
        messaging_platforms=_safe_count(_messaging_platform_count),
        install_age_bucket=install_age_bucket(),
        main_provider=_sub(model, "provider") if isinstance(model, dict) else None,
        terminal_backend=_sub(_sub(config, "terminal"), "backend"),
        display_language=language,
    ), **install_v4_snapshot_fields(config), "compression_prepare_ahead": prepare_ahead_state(config),
        **group_chat_snapshot_fields(), "hosting": install_hosting()}
