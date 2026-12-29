"""Enabled plugins whose declared Python dependency is missing from the environment Hermes runs in:
tell the user once per home on the first turn someone watches (#134469). The memory provider
has its own notice (``agent_init_memory_provider.resolve_memory_provider``).

A plugin that imports its dependency at load fails to load. One that imports it only when a tool or
hook runs loads and registers fine, and then every call fails (a provider's tools answering "not
initialized"). Both are named, each in its own words."""

from __future__ import annotations

import sys

from agent.agent_init_memory_provider import _unavailable_warning_key, _warn_once, _warned_unavailable_providers

_KIND = "plugin-dependencies"
# An unattended run logs under its own key: it must not use up the notice the next watched chat owes.
_LOG_ONLY_KIND = "plugin-dependencies-log"


def warn_dependency_blocked_plugins(say=None) -> None:
    """Name each user-installed plugin that ran while its declared requirements are not importable
    here, plus the repair. A log line alone left the plugin silently off or silently broken: the
    console only shows warnings with ``--verbose``. Bundled plugins install through Hermes's own
    extras, which ``hermes pm repair`` does not pick, so they keep the log line only. ``say`` is None
    for a turn nobody watches (cron, curator, a background fork): it logs under its own key and leaves
    the notice for the next watched turn. The gateway builds an agent per message, so a plugin already
    warned about is not re-checked."""
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.plugins_loader import missing_python_dependencies

    kind = _KIND if say is not None else _LOG_ONLY_KIND
    # ran: its import ran (loaded or failed); a plugin left off (not enabled, version-gated) never did.
    for loaded in get_plugin_manager().ran():
        key = loaded.manifest.key or loaded.manifest.name
        if (loaded.manifest.source == "bundled"
                or _unavailable_warning_key(key, kind) in _warned_unavailable_providers):
            continue
        # A satisfied verdict holds only for the environment it was read in: adopting another
        # generation (pm.environments_adopt.adopt swaps sys.path) can drop the package, so the
        # verdict is keyed on the import path. A missing one is always re-read, since an adopted
        # environment can bring the package in.
        environment = tuple(sys.path)
        if loaded.missing_dependencies != () or loaded.dependencies_read_on != environment:
            loaded.missing_dependencies = tuple(missing_python_dependencies(loaded.manifest))
            loaded.dependencies_read_on = environment
        if missing := loaded.missing_dependencies:
            state = "is enabled but failed to load" if loaded.load_failed else "is loaded but will fail when used"
            _warn_once(key, (
                f"⚠ Plugin '{loaded.manifest.name or key}' {state}: its Python "
                f"dependencies are missing from the environment Hermes runs in ({', '.join(missing)}). "
                "Run `hermes pm repair`, then restart Hermes."), say=say, kind=kind)
