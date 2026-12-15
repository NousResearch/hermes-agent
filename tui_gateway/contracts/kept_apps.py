"""Kept apps (``apps.*``): generated HTML previews kept as personal apps in the profile's home
(``hermes_cli/kept_apps.py``). Every method is profile-scoped, so a Desktop window keeps and
reopens apps in the focused agent's profile."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import Result
from .common import OkResult, ProfileParams
from .registry import method


class KeptApp(Result):
    """``hermes_cli/kept_apps.py::_meta``: one kept app's stored metadata."""

    id: str
    title: str
    upkeep: Literal["static", "stateful"]
    network: bool
    source: str | None = None
    revision: int
    created_at: int
    updated_at: int
    source_path: str


class KeptAppsPayload(Result):
    apps: list[KeptApp]


class KeptAppResult(Result):
    app: KeptApp


class KeptAppGetResult(Result):
    app: KeptApp
    html: str
    data: dict[str, str] = Field(default_factory=dict)


class KeptAppIdParams(ProfileParams):
    id: str


class KeptAppKeepParams(ProfileParams):
    """``source`` names the preview the page came from; keeping it again adds a revision."""

    title: str
    html: str
    upkeep: Literal["static", "stateful"]
    network: bool = False
    source: str | None = None


class KeptAppDataParams(KeptAppIdParams):
    entries: dict[str, str]


method("apps.list", params=ProfileParams, result=KeptAppsPayload,
       doc="Every kept app of the profile, most recently kept first.")
method("apps.keep", params=KeptAppKeepParams, result=KeptAppResult,
       doc="Keep a page as an app, or as the next revision of the app kept from the same source.")
method("apps.get", params=KeptAppIdParams, result=KeptAppGetResult,
       doc="One kept app with its current source and saved entries (5072 when the id is unknown).")
method("apps.data.set", params=KeptAppDataParams, result=OkResult,
       doc="Replace a stateful app's saved entries; refused (5073) for a static app.")
method("apps.remove", params=KeptAppIdParams, result=OkResult,
       doc="Delete a kept app, its revisions and its saved entries.")
