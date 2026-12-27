"""Which Hermes Cloud machine this gateway IS, so it is never saved, relayed to, or counted twice.

A Hermes Cloud machine knows its own machine id (:func:`hermes_cli.hosting.own_cloud_machine_id`). A
listed machine whose normalized ``dashboardUrl`` is one of this gateway's public URLs
(``dashboard.public_url``, the Webapp listener's ``webapp.public_url``) is this machine too. Every
caller gets the same complete identity, with or without the serving app's state: the Webapp's own
public URL is read from config as the listener reads it, so a listing run from a start or from the
relay never saves (or dials) this machine when only its URL says so.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from hermes_cli.cloud_agents.sync import url_key
from hermes_cli.hosting import own_cloud_machine_id


@dataclass(frozen=True)
class SelfIdentity:
    machine_id: Optional[str] = None
    urls: frozenset[str] = frozenset()

    def matches(self, machine: dict) -> bool:
        if self.machine_id and machine.get("id") == self.machine_id:
            return True
        return url_key(machine.get("dashboardUrl")) in self.urls if machine.get("dashboardUrl") else False


def own_identity(app_state: Any = None) -> SelfIdentity:
    """This gateway's identity under the caller's profile scope; *app_state* is the serving app's
    state (the Webapp listener declares its own public URL there)."""
    from gateway.webapp_listener import webapp_settings
    from hermes_cli.dashboard_auth.prefix import resolve_public_url
    from hermes_constants import get_hermes_home

    urls = {url_key(resolve_public_url(None)), url_key(webapp_settings(get_hermes_home()).public_url)}
    if app_state is not None:
        urls.add(url_key(resolve_public_url(app_state)))
    return SelfIdentity(machine_id=own_cloud_machine_id(), urls=frozenset(u for u in urls if u))
