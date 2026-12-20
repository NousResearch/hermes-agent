"""Who hosts this install, as the hosting platform stamps it on the machine."""

from __future__ import annotations

import os
from typing import Optional

#: What the Hermes Cloud Portal stamps on every agent it runs (``HERMES_HOSTING``).
NOUS_CLOUD = "nous_cloud"
_AGENT_PREFIX = "agent:"


def hosted_by_nous_cloud() -> bool:
    """Is this an agent the Hermes Cloud Portal runs? The Portal talks to the agent's own ``hermes dashboard``
    process, so nothing moves that dashboard to the gateway or changes where its sessions live by default.
    Read the way ``shared_metrics_install.install_hosting`` reads it (trimmed, any case), without that
    module's imports."""
    # Set by the hosting platform as machine env: a fact about the host, not a user setting.
    value = os.environ.get("HERMES_HOSTING")  # health: allow HX002 -- host-set machine fact, see above
    return str(value or "").strip().lower() == NOUS_CLOUD


def _machine_id(client_id: str) -> Optional[str]:
    client_id = client_id.strip()
    if not client_id.startswith(_AGENT_PREFIX):
        return None
    return client_id[len(_AGENT_PREFIX):] or None


def _stamped_machine_id() -> Optional[str]:
    # Machine env the Portal sets on the agent it provisions, like ``HERMES_HOSTING``.
    return _machine_id(os.environ.get("HERMES_DASHBOARD_OAUTH_CLIENT_ID", ""))  # health: allow HX002 -- host-set machine fact


def own_cloud_machine_id() -> Optional[str]:
    """The Hermes Cloud machine id this install was provisioned as, from
    ``HERMES_DASHBOARD_OAUTH_CLIENT_ID`` (or ``dashboard.oauth.client_id``) = ``agent:<id>``; env wins
    over config and a blank env value is unset, as the bundled Nous dashboard-auth plugin reads it."""
    from hermes_cli.config import cfg_get, load_config

    stamped = _stamped_machine_id()
    if stamped or os.environ.get("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "").strip():  # health: allow HX002 -- host-set machine fact
        return stamped
    return _machine_id(str(cfg_get(load_config(), "dashboard", "oauth", "client_id", default="") or ""))


def on_hermes_cloud_machine() -> bool:
    """Is this install running ON a Hermes Cloud machine (stamped ``HERMES_HOSTING=nous_cloud``, or
    provisioned with its own machine id)? Machine env only, never config, so it is safe to ask while
    Remote Config is still loading this profile's config. A self-hosted ``hermes dashboard register``
    also writes an ``agent:`` client id, so the login scope asks :func:`hosted_by_nous_cloud` instead."""
    return hosted_by_nous_cloud() or _stamped_machine_id() is not None
