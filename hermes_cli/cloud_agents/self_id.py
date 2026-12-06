"""Which Hermes Cloud machine this gateway IS, so it is never saved, relayed to, or counted twice.

A Hermes Cloud machine is provisioned with ``HERMES_DASHBOARD_OAUTH_CLIENT_ID`` (or
``dashboard.oauth.client_id``) of the form ``agent:<machine id>``; env wins over config and a blank
env value is unset, as the bundled Nous dashboard-auth plugin reads it. A listed machine whose
normalized ``dashboardUrl`` is one of this gateway's public URLs (``dashboard.public_url``, the
Webapp listener's ``webapp.public_url``) is this machine too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli.cloud_agents.sync import url_key

_AGENT_PREFIX = "agent:"


@dataclass(frozen=True)
class SelfIdentity:
    machine_id: Optional[str] = None
    urls: frozenset[str] = frozenset()

    def matches(self, machine: dict) -> bool:
        if self.machine_id and machine.get("id") == self.machine_id:
            return True
        return url_key(machine.get("dashboardUrl")) in self.urls if machine.get("dashboardUrl") else False


def _client_id() -> str:
    from hermes_cli.config import cfg_get, load_config

    env = os.environ.get("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "").strip()
    if env:
        return env
    try:
        value = cfg_get(load_config(), "dashboard", "oauth", "client_id", default="")
    except Exception:  # a broken config.yaml: the dashboard reports it; this machine reads as not cloud
        return ""
    return str(value or "").strip()


def own_machine_id() -> Optional[str]:
    client_id = _client_id()
    return client_id[len(_AGENT_PREFIX):] or None if client_id.startswith(_AGENT_PREFIX) else None


def own_identity(app_state: Any = None) -> SelfIdentity:
    """This gateway's identity under the caller's profile scope; *app_state* is the serving app's
    state (the Webapp listener declares its own public URL there)."""
    from hermes_cli.dashboard_auth.prefix import resolve_public_url

    urls = {url_key(resolve_public_url(None))}
    if app_state is not None:
        urls.add(url_key(resolve_public_url(app_state)))
    return SelfIdentity(machine_id=own_machine_id(), urls=frozenset(u for u in urls if u))
