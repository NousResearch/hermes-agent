"""``<section>.allow_cross_profile``: a profile's own answer to whether one tool may cross between it and
another profile (``session_search``, ``file_tools``). Registers no tool, so a file tool can ask without
bringing ``session_search`` into a process that left it out.
"""

from __future__ import annotations

import contextvars
import logging
from pathlib import Path

from agent.runtime_scope import bind_profile_scope
from hermes_cli import managed_scope
from hermes_cli.config_backend import ConfigBackendUnavailable, keeping_read_base, read_config_doc
from hermes_cli.config_env_refs import _expand_env_vars
from utils import is_truthy_value


def allows_cross_profile(home: Path, section: str) -> bool:
    """*home*'s ``<section>.allow_cross_profile`` (default true). A config that cannot be read, or
    a value that is neither a boolean nor text for one, says no.

    Reads the profile's own file, never the active config: a managed worker's frozen snapshot and
    ``--ignore-user-config`` describe the calling session, and would hide the other profile's opt-out.
    ``read_config_doc``, not a ``ConfigStore`` layer: those save a copy of a broken file into its home.
    A ``${VAR}`` takes *home*'s own value, before the managed overlay so that it cannot answer a managed one.
    """
    try:
        try:
            raw = keeping_read_base(lambda: read_config_doc(home / "config.yaml"))
        except FileNotFoundError:
            raw = None
        if not isinstance(raw, (dict, type(None))):
            raise TypeError("config.yaml root is not a mapping")
        raw = raw or {}
        if "${" in str(raw.get(section)):
            with bind_profile_scope(home, hydrate_secrets=False, defer_terminal=True):
                raw = {**raw, section: _expand_env_vars(raw[section])}
        # No scope bound: the calling turn's profile scope would answer a managed ``${VAR}`` from that profile's .env.
        values = contextvars.Context().run(managed_scope.apply_managed_overlay, raw, strict=True).get(section)
    except (Exception, ConfigBackendUnavailable):
        logging.warning("%s: cannot read the config of %s; refusing the cross-profile access", section, home, exc_info=True)
        return False
    if values is None:
        return True
    value = values.get("allow_cross_profile", True) if isinstance(values, dict) else None
    return isinstance(value, (bool, str)) and is_truthy_value(value)
