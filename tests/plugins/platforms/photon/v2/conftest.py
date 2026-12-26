"""Photon 2.0 API served in-process for the setup and gateway tests.

The ``photon_api`` fixture patches the real ``Photon`` client setup builds, and ``photon_async_api`` the
``AsyncPhoton`` client the adapter builds, so their requests go through an ``httpx.MockTransport``: the
SDK still builds and validates every request, only the network is replaced. Both clients run with
``strict_response_validation``, so a reply builder that no longer matches the SDK's response models
fails here rather than in production.
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable

import httpx
import pytest
from photon_api import v2026_07_01
from photon_api._event_envelope import read_event_envelope
from photon_api.v2026_07_01.events_generated import parse_webhook_envelope

from plugins.platforms.photon.v2 import auth as photon_auth

_PHOTON_ENV = (
    "PHOTON_PROJECT_ID", "PHOTON_API_KEY", "PHOTON_PROJECT_SECRET", "PHOTON_API_HOST",
    "PHOTON_ALLOWED_USERS", "PHOTON_HOME_CHANNEL", "PHOTON_MARKDOWN", "PHOTON_READ_RECEIPTS", "PHOTON_REACTIONS",
    "PHOTON_REQUIRE_MENTION", "PHOTON_MENTION_PATTERNS",
)

Reply = dict | tuple | Callable[[httpx.Request], httpx.Response]


class FakePhotonApi:
    """Routes ``(method, path)`` to queued replies: a JSON body (200), a ``(status, body)``
    tuple, or a callable taking the request. The last reply of a queue repeats."""

    NOW = "2026-11-01T00:00:00.000Z"
    ORG_ID = "pho_org_00000000000000000000000001"
    PROJECT_ID = "pho_prj_00000000000000000000000001"
    API_KEY = "pho_sk_test"
    SPACE_ID = "pho_spc_00000000000000000000000001"
    PERSON_ID = "pho_usr_00000000000000000000000001"
    AGENT_ID = "pho_usr_00000000000000000000000002"
    MESSAGE_ID = "pho_msg_00000000000000000000000001"
    PHONE = "+15551234567"
    LINE = "+16282679185"

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], list[Reply]] = {}
        self.requests: list[httpx.Request] = []

    def on(self, method: str, path: str, *replies: Reply) -> None:
        self.routes[(method, path)] = list(replies)

    def calls(self, method: str, path: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == method and r.url.path == path]

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        queue = self.routes.get((request.method, request.url.path))
        if not queue:
            status, body = self.problem(404, "NOT_FOUND", f"no fake route for {request.method} {request.url.path}")
            return httpx.Response(status, json=body)
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(reply):
            return reply(request)
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        return httpx.Response(status, json=body)

    @staticmethod
    def body(request: httpx.Request) -> Any:
        return json.loads(request.content or b"null")

    @classmethod
    def problem(cls, status: int, code: str, detail: str = "refused") -> tuple:
        return status, {"type": "about:blank", "title": code, "status": status, "code": code, "detail": detail}

    @classmethod
    def token_grant(cls, access: str = "acc-1", refresh: str = "ref-1", expires_in: float = 3600) -> dict:
        return {"access_token": access, "expires_in": expires_in, "refresh_token": refresh,
                "user": {"email": "ops@example.com", "first_name": None, "id": "pho_acc_1", "last_name": None}}

    @classmethod
    def organization(cls, org_id: str = ORG_ID, name: str = "Acme") -> dict:
        return {"avatarUrl": None, "createdAt": cls.NOW, "name": name, "organizationId": org_id,
                "updatedAt": cls.NOW, "version": "1"}

    @classmethod
    def project(cls, project_id: str = PROJECT_ID, name: str = "Hermes Agent") -> dict:
        return {"agentProfile": {"avatarUrl": "https://example.invalid/a.png", "firstName": "Hermes", "lastName": None},
                "createdAt": cls.NOW, "managedBy": None, "name": name, "organizationId": cls.ORG_ID,
                "projectId": project_id, "slug": "hermes-agent-0000", "updatedAt": cls.NOW}

    @classmethod
    def api_key(cls, api_key_id: str = "pho_key_new", **fields) -> dict:
        """A key as Photon lists it; the create reply adds ``secret`` (null when a retry lost the first one)."""
        return {"apiKeyId": api_key_id, "createdAt": cls.NOW, "createdByAccountId": "pho_acc_1", "expiresAt": None,
                "managedBy": None, "name": "Hermes Agent (host)", "permissions": list(photon_auth.PROJECT_KEY_PERMISSIONS),
                "permissionsUpdatedAt": None, "projectId": cls.PROJECT_ID, "revokedAt": None, **fields}

    @classmethod
    def assignment(cls, handle: str, number: str = "+16282679185", *, opted_in: bool = False) -> dict:
        """A shared-line assignment; ``opted_in`` once ``handle`` has texted the line since it was created."""
        opt_in = {"state": "received", "receivedAt": cls.NOW} if opted_in else {"state": "pending"}
        return {"assignedPhoneNumber": number, "id": "pho_asg_1", "createdAt": cls.NOW,
                "handle": handle, "optIn": opt_in, "platform": "imessage", "projectId": cls.PROJECT_ID,
                "updatedAt": cls.NOW}

    @classmethod
    def shared_mode(cls) -> dict:
        return {"dedicatedLineAvailableNow": False, "maxUserAssignments": 5, "mode": "shared"}

    @classmethod
    def user(cls, user_id: str, handle: str, kind: str, platform: str = "imessage") -> dict:
        return {"details": {"type": "shared"} if kind == "agent" else {}, "handle": handle, "id": user_id,
                "kind": kind, "metadata": {}, "platform": platform, "projectId": cls.PROJECT_ID}

    @classmethod
    def message(cls, content: dict | None = None, *, handle: str = PHONE, message_id: str = MESSAGE_ID,
                status: str = "received", kind: str = "direct", parent: str | None = None,
                platform: str = "imessage") -> dict:
        """A stored Message: ``received`` from ``handle`` by the line, or ``dispatched`` to it."""
        person = cls.user(cls.PERSON_ID, handle, "human", platform)
        agent = cls.user(cls.AGENT_ID, cls.LINE, "agent", platform)
        received = status == "received"
        message = {
            "content": content or {"format": "plain", "text": "hi", "type": "text"}, "createdAt": cls.NOW,
            "deletedAt": None, "id": message_id, "metadata": {}, "platform": platform, "projectId": cls.PROJECT_ID,
            "sentBy": person if received else agent, "receivedBy": agent if received else person,
            "space": {"details": {}, "id": cls.SPACE_ID, "kind": kind, "metadata": {},
                      "participantIds": [cls.PERSON_ID, cls.AGENT_ID], "platform": platform,
                      "projectId": cls.PROJECT_ID},
            "status": status, "updatedAt": cls.NOW,
            "timestamps": {"receivedAt": cls.NOW} if received else {"dispatchedAt": cls.NOW}}
        if parent:
            message["parentMessageId"] = parent
        return message

    @classmethod
    def space(cls, space_id: str = SPACE_ID, kind: str = "direct") -> dict:
        return {"avatar": None, "background": None, "createdAt": cls.NOW, "details": {}, "id": space_id, "kind": kind,
                "metadata": {}, "name": None, "participantIds": [cls.PERSON_ID, cls.AGENT_ID], "platform": "imessage",
                "projectId": cls.PROJECT_ID, "reads": [], "updatedAt": cls.NOW}

    @classmethod
    def stored_user(cls, user_id: str) -> dict:
        """One of the two people in ``space()`` as ``GET /users/{id}`` returns it."""
        who = (cls.LINE, "agent") if user_id == cls.AGENT_ID else (cls.PHONE, "human")
        return {**cls.user(user_id, *who), "createdAt": cls.NOW, "updatedAt": cls.NOW}

    def serve_participants(self) -> None:
        for user_id in (self.PERSON_ID, self.AGENT_ID):
            self.on("GET", f"/v1/projects/{self.PROJECT_ID}/users/{user_id}", self.stored_user(user_id))

    @classmethod
    def envelope(cls, message: dict, event_type: str = "message.received") -> dict:
        """What a socket delivery carries for ``message``."""
        return {"apiVersion": "2026-07-01", "data": {"object": message, "projectId": cls.PROJECT_ID},
                "id": "pho_evt_00000000000000000000000001", "source": f"{message['platform']}.photon",
                "timestamp": cls.NOW, "type": event_type}

    @classmethod
    def event(cls, message: dict, event_type: str = "message.received") -> Any:
        """The event the SDK's subscription yields for it."""
        return parse_webhook_envelope(read_event_envelope(cls.envelope(message, event_type)))

    @classmethod
    def attachment(cls, attachment_id: str, *, content_type: str = "image/png", size: int = 4,
                   filename: str = "photo.png") -> dict:
        return {"contentType": content_type, "createdAt": cls.NOW, "filename": filename, "id": attachment_id,
                "projectId": cls.PROJECT_ID, "sizeBytes": size, "updatedAt": cls.NOW}


@pytest.fixture
def photon_home(monkeypatch: pytest.MonkeyPatch):
    """Scrub Photon env around a test (save_env_value writes os.environ directly)."""
    for key in _PHOTON_ENV:
        monkeypatch.delenv(key, raising=False)
    yield
    for key in _PHOTON_ENV:
        os.environ.pop(key, None)


@pytest.fixture
def photon_api(monkeypatch: pytest.MonkeyPatch, photon_home) -> FakePhotonApi:
    api = FakePhotonApi()
    client = httpx.Client(transport=httpx.MockTransport(api.handle))
    real = v2026_07_01.Photon
    monkeypatch.setattr(
        v2026_07_01, "Photon", lambda **kw: real(**kw, client=client, strict_response_validation=True))
    yield api
    client.close()


@pytest.fixture
def photon_async_api(monkeypatch: pytest.MonkeyPatch, photon_home) -> FakePhotonApi:
    """The fake API behind the adapter's ``AsyncPhoton`` client, with the gateway's credentials set."""
    api = FakePhotonApi()
    client = httpx.AsyncClient(transport=httpx.MockTransport(api.handle))
    real = v2026_07_01.AsyncPhoton
    monkeypatch.setattr(
        v2026_07_01, "AsyncPhoton", lambda **kw: real(**kw, client=client, strict_response_validation=True))
    monkeypatch.setenv("PHOTON_PROJECT_ID", FakePhotonApi.PROJECT_ID)
    monkeypatch.setenv("PHOTON_API_KEY", FakePhotonApi.API_KEY)
    return api
