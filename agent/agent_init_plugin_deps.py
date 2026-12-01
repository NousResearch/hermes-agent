"""Enabled plugins that could not load because a declared Python dependency is missing from the
environment Hermes runs in: tell the user once per home at agent init (#134469). The memory provider
has its own notice (``agent_init_memory_provider.resolve_memory_provider``)."""

from __future__ import annotations

from typing import Any

from agent.agent_init_memory_provider import _unavailable_warning_key, _warn_once, _warned_unavailable_providers

_KIND = "plugin-dependencies"
# An unattended run logs under its own key: it must not use up the notice the next watched chat owes.
_LOG_ONLY_KIND = "plugin-dependencies-log"


def warn_dependency_blocked_plugins(say=None, *, agent: Any = None) -> None:
    """Name each user-installed plugin whose import failed while its declared requirements are not
    importable here, plus the repair. A log line alone left the plugin silently off: the console only
    shows warnings with ``--verbose``. Bundled plugins install through Hermes's own extras, which
    ``hermes pm repair`` does not pick, so they keep the log line only. An unattended run (cron) logs.
    The gateway builds an agent per message, so a plugin already warned about is not re-checked."""
    from agent.side_question_lease import is_unattended_turn
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_loader import missing_python_dependencies

    sink = say if agent is None or not is_unattended_turn(agent) else None
    kind = _KIND if sink is not None else _LOG_ONLY_KIND
    # failed_loads: its import ran and raised; a plugin left off (not enabled, version-gated) never ran.
    for loaded in get_plugin_manager().failed_loads():
        key = loaded.manifest.key or loaded.manifest.name
        if (loaded.manifest.source == "bundled"
                or _unavailable_warning_key(key, kind) in _warned_unavailable_providers):
            continue
        if missing := missing_python_dependencies(loaded.manifest):
            _warn_once(key, (
                f"⚠ Plugin '{loaded.manifest.name or key}' is enabled but failed to load: its Python "
                f"dependencies are missing from the environment Hermes runs in ({', '.join(missing)}). "
                "Run `hermes pm repair`, then restart Hermes."), say=sink, kind=kind)
