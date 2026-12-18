"""Publish host ABC: a service that puts a previewed app or page on the web for a chosen audience.

A publish host registers via :meth:`PluginContext.register_publish_host`. Core owns the whole
lifecycle in :mod:`agent.publications` (which audiences to offer, the per-preview record, draft
versus live, update, withdraw and the remote readback); a host only answers the four calls below.

Audience vocabulary (:data:`AUDIENCES`):

* ``only_me`` - reachable only by the signed-in owner of the host account.
* ``named_people`` - reachable only by the listed viewers (emails or host account names).
* ``organization`` - reachable by members of the owner's organization on that host.
* ``public`` - anyone with the link.

:meth:`PublishHost.audiences` lists ONLY the audiences the host itself enforces. Core never offers
an audience a host does not list, never substitutes another one when the requested audience is
missing, and after every release reads :meth:`PublishHost.status` back: a target whose reported
audience differs from the request is withdrawn and the release fails.

Everything crossing this interface is plain JSON data, so a host runs unchanged in-process and
under ``plugins.isolation: host``.
"""

from __future__ import annotations

import abc
from typing import Any, Optional

from agent.provider_base import ProviderBase

AUDIENCES = ("only_me", "named_people", "organization", "public")

#: Remote states :meth:`PublishHost.status` may report.
LIVE = "live"
ABSENT = "absent"


class PublishHostError(RuntimeError):
    """Raised by a host call that did not happen; the message is shown to the user as-is."""


class PublishHost(ProviderBase):
    """One hosting service. ``name`` is its stable id; ``display_name`` is shown in the Publish menu."""

    @abc.abstractmethod
    def audiences(self) -> list[str]:
        """The subset of :data:`AUDIENCES` this host enforces for the current account. No network."""

    @abc.abstractmethod
    def disclosure(self) -> dict[str, Any]:
        """What leaves the machine: ``{"host": <domain the upload goes to>, "uploads": <one sentence>}``."""

    @abc.abstractmethod
    def publish(self, *, source: str, audience: str, viewers: list[str],
                target_id: Optional[str] = None) -> dict[str, Any]:
        """Upload ``source`` (a folder or one file) for ``audience``.

        ``target_id`` set = release to that existing target, keeping its link. Returns the receipt
        ``{"target_id", "url", "revision"}``; raise :class:`PublishHostError` when nothing went live.
        """

    @abc.abstractmethod
    def status(self, target_id: str) -> dict[str, Any]:
        """Remote readback: ``{"state": "live"|"absent", "url", "revision", "audience", "viewers"}``."""

    @abc.abstractmethod
    def withdraw(self, target_id: str) -> dict[str, Any]:
        """Take the target off the web. Core confirms with :meth:`status` before believing it."""
