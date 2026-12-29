"""Tests for /v1/runs under hosted-room grants (``HermesRoom`` authorization).

Covers room-member invitations/grants driving runs: exact approval request ids,
grant scope limits on approval policy, status/event-stream access, and refusals.
Shared app/adapter helpers live in ``tests/gateway/test_api_server_runs.py``.
"""

import asyncio
import hashlib
import time
from unittest.mock import MagicMock, patch

import pytest
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import async_wait_until
from hermes_constants import get_hermes_home
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from gateway.platforms.api_server_runs import _RunStream
from tests.gateway.test_api_server_runs import (
    _create_runs_app,
    _make_adapter,
    _use_idempotency_db,
)
from approval import gate as approval_mod
from approval import gateway_wait as approval_gateway_wait


@pytest.fixture
def auth_adapter():
    return _make_adapter(api_key="sk-secret")


class TestHostedRoomRuns:
    @pytest.mark.asyncio
    async def test_room_approval_requires_and_resolves_exact_request_id(
        self, auth_adapter
    ):
        run_id = "run-room-approval"
        current = approval_gateway_wait._ApprovalEntry({
            "request_id": "approval-B",
            "command": "rm -rf build-B",
        })
        auth_adapter._run_approval_sessions[run_id] = run_id
        auth_adapter._run_statuses[run_id] = {
            "run_id": run_id,
            "status": "waiting_for_approval",
            "approval": dict(current.data),
        }
        with approval_mod._lock:
            approval_mod._gateway_queues[run_id] = [current]
        app = _create_runs_app(auth_adapter)
        try:
            with (
                patch.object(auth_adapter, "_check_run_auth", return_value=None),
                patch.object(auth_adapter, "_request_owns_run", return_value=True),
                patch.object(
                    auth_adapter, "_room_grant_token", return_value="scoped-grant"
                ),
            ):
                async with TestClient(TestServer(app)) as cli:
                    missing = await cli.post(
                        f"/v1/runs/{run_id}/approval",
                        json={"choice": "once"},
                    )
                    stale = await cli.post(
                        f"/v1/runs/{run_id}/approval",
                        json={"choice": "once", "request_id": "approval-A"},
                    )
                    exact = await cli.post(
                        f"/v1/runs/{run_id}/approval",
                        json={"choice": "once", "request_id": "approval-B"},
                    )
                    missing_body = await missing.json()
                    stale_body = await stale.json()
                    exact_body = await exact.json()
        finally:
            approval_mod.unregister_gateway_notify(run_id)

        assert missing.status == 400
        assert missing_body["error"]["code"] == "approval_request_required"
        assert stale.status == 409
        assert stale_body["error"]["code"] == "approval_not_pending"
        assert exact.status == 200
        assert exact_body["request_id"] == "approval-B"
        assert current.result == "once"
        assert "approval" not in auth_adapter._run_statuses[run_id]

    @pytest.mark.asyncio
    async def test_room_grant_cannot_create_session_or_permanent_approval_policy(
        self, auth_adapter
    ):
        app = _create_runs_app(auth_adapter)
        with (
            patch.object(auth_adapter, "_check_run_auth", return_value=None),
            patch.object(auth_adapter, "_request_owns_run", return_value=True),
            patch.object(
                auth_adapter,
                "_durable_run_status",
                return_value={"status": "waiting_for_approval"},
            ),
            patch.object(
                auth_adapter, "_room_grant_token", return_value="scoped-grant"
            ),
        ):
            async with TestClient(TestServer(app)) as cli:
                permanent = await cli.post(
                    "/v1/runs/run-room/approval",
                    json={"choice": "always"},
                )
                resolve_all = await cli.post(
                    "/v1/runs/run-room/approval",
                    json={"choice": "once", "resolve_all": True},
                )
                permanent_body = await permanent.json()
                resolve_all_body = await resolve_all.json()

        assert permanent.status == 400
        assert permanent_body["error"]["code"] == "invalid_approval_choice"
        assert resolve_all.status == 400
        assert resolve_all_body["error"]["code"] == "invalid_approval_scope"

    @pytest.mark.asyncio
    async def test_invitation_uses_validated_app_managed_local_catalog(
        self, auth_adapter, monkeypatch
    ):
        monkeypatch.setenv("HERMES_DESKTOP", "1")
        monkeypatch.setenv(
            "HERMES_ROOM_LINK_URL", "https://peer.example.test/hermes"
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            body = await invitation.json()
        assert invitation.status == 201
        assert body["catalog"]["persistent_process"] is False
        assert body["catalog"]["link_modes"] == ["direct"]
        assert body["catalog"]["endpoint"] == {
            "available": True,
            "url": "https://peer.example.test/hermes",
            "transport_security": "tls",
        }
        assert body["expires_at"] == body["status_expires_at"]

    @pytest.mark.asyncio
    async def test_invitation_returns_operator_selected_status_horizon(
        self, auth_adapter
    ):
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-horizon",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                    "ttl_seconds": 600,
                    "status_ttl_seconds": 3600,
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            body = await invitation.json()

        assert invitation.status == 201
        assert body["status_expires_at"] - body["expires_at"] == 3000

    @pytest.mark.asyncio
    async def test_scoped_grant_refresh_requires_live_dispatch_authority(
        self, auth_adapter, monkeypatch
    ):
        from gateway import hosted_rooms
        from gateway.hosted_room_peer import decode_room_grant, issue_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        old_grant = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-old",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            issued_at=100,
            ttl_seconds=300,
            status_expires_at=1000,
        )
        old_claims = decode_room_grant(
            auth_adapter._room_grant_secret(),
            old_grant,
            permission="status",
            now=100,
        )
        hosted_rooms.reserve_peer_room(
            storage_handle(get_hermes_home()), placement="shared",
            claims=old_claims,
            expires_at=1000,
            now=100,
        )
        monkeypatch.setattr("gateway.platforms.api_server.time.time", lambda: 200)
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            refreshed = await cli.post(
                "/v1/room-members/grants/refresh",
                json={"ttl_seconds": 300},
                headers={"Authorization": f"HermesRoom {old_grant}"},
            )
            body = await refreshed.json()
        assert refreshed.status == 200
        assert body["grant"] != old_grant
        claims = decode_room_grant(
            auth_adapter._room_grant_secret(),
            body["grant"],
            permission="dispatch",
            now=200,
        )
        assert claims["room_id"] == "room-1"
        assert claims["home_install_id"] == "install-home"
        assert claims["status_expires_at"] == 1000

        status_only = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-status-only",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            permissions=("status",),
            issued_at=100,
            ttl_seconds=300,
            status_expires_at=1000,
        )
        status_claims = decode_room_grant(
            auth_adapter._room_grant_secret(),
            status_only,
            permission="status",
            now=100,
        )
        hosted_rooms.reserve_peer_room(
            storage_handle(get_hermes_home()), placement="shared",
            claims=status_claims,
            expires_at=1000,
            now=100,
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            status_refresh = await cli.post(
                "/v1/room-members/grants/refresh",
                json={"ttl_seconds": 300},
                headers={"Authorization": f"HermesRoom {status_only}"},
            )
            status_refresh_body = await status_refresh.json()
        assert status_refresh.status == 401
        assert status_refresh_body["error"]["code"] == "invalid_room_grant"

        fully_expired = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-expired",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            issued_at=100,
            ttl_seconds=10,
            status_expires_at=150,
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            denied = await cli.post(
                "/v1/room-members/grants/refresh",
                json={},
                headers={"Authorization": f"HermesRoom {fully_expired}"},
            )
            denied_body = await denied.json()
        assert denied.status == 401
        assert denied_body["error"]["code"] == "invalid_room_grant"

    @pytest.mark.asyncio
    async def test_scoped_grant_refresh_refuses_execution_policy_drift(
        self, auth_adapter, monkeypatch
    ):
        """Renewal must pause for reauthorization when the target's execution
        policy changed since the grant was issued — never silently mint a
        grant against the drifted policy (blocker 2, #97681 review)."""
        from gateway import hosted_rooms
        from gateway.hosted_room_peer import issue_room_grant, decode_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        stale_digest = "c" * 64
        drifted = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-drifted",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            execution_policy_digest=stale_digest,
            issued_at=100,
            ttl_seconds=300,
            status_expires_at=1000,
        )
        drifted_claims = decode_room_grant(
            auth_adapter._room_grant_secret(),
            drifted,
            permission="status",
            now=100,
        )
        hosted_rooms.reserve_peer_room(
            storage_handle(get_hermes_home()), placement="shared",
            claims=drifted_claims,
            expires_at=1000,
            now=100,
        )
        monkeypatch.setattr("gateway.platforms.api_server.time.time", lambda: 200)
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            refused = await cli.post(
                "/v1/room-members/grants/refresh",
                json={"ttl_seconds": 300},
                headers={"Authorization": f"HermesRoom {drifted}"},
            )
            refused_body = await refused.json()
        assert refused.status == 403
        assert refused_body["error"]["code"] == "room_reauthorization_required"

    @pytest.mark.asyncio
    async def test_scoped_grant_refresh_fails_after_secret_rotation(
        self, auth_adapter, monkeypatch
    ):
        from gateway.hosted_room_peer import issue_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        monkeypatch.setattr("gateway.platforms.api_server.time.time", lambda: 200)
        revoked = issue_room_grant(
            b"x" * 32,
            grant_id="grant-revoked",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            issued_at=100,
            ttl_seconds=300,
            status_expires_at=1000,
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            denied = await cli.post(
                "/v1/room-members/grants/refresh",
                json={},
                headers={"Authorization": f"HermesRoom {revoked}"},
            )
            denied_body = await denied.json()
        assert denied.status == 401
        assert denied_body["error"]["code"] == "invalid_room_grant"

    def test_grant_refresh_keeps_idempotency_scope_but_member_change_does_not(
        self, auth_adapter
    ):
        from types import SimpleNamespace

        from gateway import hosted_rooms
        from gateway.hosted_room_peer import decode_room_grant, issue_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        common = {
            "room_id": "room-1",
            "home_install_id": "install-home",
            "authority_gateway_id": "gateway-home",
            "authority_epoch": 1,
            "member_id": "member-reviewer",
            "target_install_id": local_authority_gateway_id(),
            "target_profile": "default",
        }
        first = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-first",
            **common,
        )
        refreshed = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-refreshed",
            **common,
        )
        other_member = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-other-member",
            **{**common, "member_id": "member-other"},
        )
        for grant in (first, other_member):
            claims = decode_room_grant(
                auth_adapter._room_grant_secret(),
                grant,
                permission="status",
            )
            hosted_rooms.reserve_peer_room(
                storage_handle(get_hermes_home()), placement="shared",
                claims=claims,
                expires_at=float(claims["status_expires_at"]),
            )

        def request(token):
            return SimpleNamespace(
                headers={"Authorization": f"HermesRoom {token}"},
                method="POST",
                path="/v1/runs",
            )

        first_scope = auth_adapter._run_idempotency_scope(request(first))
        assert auth_adapter._run_idempotency_scope(request(refreshed)) == first_scope
        assert auth_adapter._run_idempotency_scope(request(other_member)) != first_scope

    @pytest.mark.asyncio
    async def test_scoped_grant_revoke_is_idempotent_and_fences_prior_lineage(
        self, auth_adapter, monkeypatch
    ):
        from gateway import hosted_rooms
        from gateway.hosted_room_peer import decode_room_grant, issue_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        for target in (
            "gateway.platforms.api_server.time.time",
            "gateway.hosted_rooms_common.time.time",
        ):
            monkeypatch.setattr(target, lambda: 200)
        claims = {
            "room_id": "room-1",
            "home_install_id": "install-home",
            "authority_gateway_id": "install-home",
            "authority_epoch": 1,
            "member_id": "member-peer",
            "target_install_id": local_authority_gateway_id(),
            "target_profile": "default",
        }
        old_grant = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-old",
            **claims,
            issued_at=100,
            ttl_seconds=300,
            status_expires_at=1000,
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            first = await cli.post(
                "/v1/room-members/grants/revoke",
                json={},
                headers={"Authorization": f"HermesRoom {old_grant}"},
            )
            repeated = await cli.post(
                "/v1/room-members/grants/revoke",
                json={},
                headers={"Authorization": f"HermesRoom {old_grant}"},
            )
            denied = await cli.get(
                "/v1/room-members/capabilities",
                headers={"Authorization": f"HermesRoom {old_grant}"},
            )
            denied_run = await cli.post(
                "/v1/runs",
                data="{never parsed",
                headers={
                    "Authorization": f"HermesRoom {old_grant}",
                    "Content-Type": "application/json",
                },
            )
            denied_body = await denied.json()
            denied_run_body = await denied_run.json()
            future_grant = issue_room_grant(
                auth_adapter._room_grant_secret(),
                grant_id="grant-repaired",
                **claims,
                issued_at=201,
                ttl_seconds=300,
                status_expires_at=1000,
            )
            future_claims = decode_room_grant(
                auth_adapter._room_grant_secret(),
                future_grant,
                permission="status",
                now=201,
            )
            hosted_rooms.reserve_peer_room(
                storage_handle(get_hermes_home()), placement="shared",
                claims=future_claims,
                expires_at=1000,
                now=201,
            )
            repaired = await cli.get(
                "/v1/room-members/capabilities",
                headers={"Authorization": f"HermesRoom {future_grant}"},
            )
        assert first.status == repeated.status == 200
        assert denied.status == 403
        assert denied_body["error"]["code"] == "room_reauthorization_required"
        assert denied_run.status == 403
        assert (
            denied_run_body["error"]["code"]
            == "room_reauthorization_required"
        )
        assert auth_adapter._pending_agent_requests == 0
        assert repaired.status == 200

    @pytest.mark.asyncio
    async def test_status_room_grant_opens_the_run_event_stream(self, auth_adapter, tmp_path):
        """A grant that may poll a room-scoped run may also read its /events stream, with no
        gateway API key; revoking the grant closes that door again."""
        adapter = auth_adapter
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        app = _create_runs_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            grant = (await invitation.json())["grant"]
            room_headers = {"Authorization": f"HermesRoom {grant}"}
            run_id = "run_room_stream"
            scope_request = MagicMock()
            scope_request.headers = room_headers
            scope_request.path = f"/v1/runs/{run_id}/events"
            scope_request.method = "GET"
            adapter._run_owners[run_id] = adapter._run_idempotency_scope(scope_request)
            adapter._run_streams[run_id] = _RunStream()
            adapter._run_streams_created[run_id] = time.time()
            adapter._set_run_status(run_id, "running")

            polled = await cli.get(f"/v1/runs/{run_id}", headers=room_headers)
            assert polled.status == 200
            stream = await cli.get(f"/v1/runs/{run_id}/events", headers=room_headers)
            assert stream.status == 200
            adapter._run_streams[run_id].put_nowait(None)
            assert b"stream closed" in await asyncio.wait_for(stream.content.read(), timeout=5.0)

            revoked = await cli.post("/v1/room-members/grants/revoke", json={}, headers=room_headers)
            assert revoked.status == 200
            adapter._run_streams[run_id] = _RunStream()
            denied = await cli.get(f"/v1/runs/{run_id}/events", headers=room_headers)
            assert denied.status == 403
            assert (await denied.json())["error"]["code"] == "room_reauthorization_required"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "suffix"),
        [("GET", ""), ("POST", "/stop"), ("POST", "/resolve-unknown")],
    )
    async def test_room_grant_cannot_access_ownerless_compat_run(
        self, auth_adapter, tmp_path, method, suffix
    ):
        adapter = auth_adapter
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        app = _create_runs_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            grant = (await invitation.json())["grant"]
            adapter._run_statuses["run_ownerless"] = {
                "run_id": "run_ownerless",
                "status": "running",
            }
            response = await cli.request(
                method,
                f"/v1/runs/run_ownerless{suffix}",
                json={} if method == "POST" else None,
                headers={"Authorization": f"HermesRoom {grant}"},
            )
        assert response.status == 404

    @pytest.mark.asyncio
    async def test_scoped_grant_admits_group_session_run_without_peer_api_key(
        self, auth_adapter, tmp_path
    ):
        from gateway import hosted_rooms

        adapter = auth_adapter
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        app = _create_runs_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "grant_id": "grant-room-1",
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                    "ttl_seconds": 3600,
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            invitation_body = await invitation.json()
            assert invitation.status == 201
            grant = invitation_body["grant"]
            catalog = invitation_body["catalog"]
            probe = await cli.get(
                "/v1/room-members/capabilities",
                headers={"Authorization": f"HermesRoom {grant}"},
            )
            probe_body = await probe.json()
            assert probe.status == 200
            assert probe_body["catalog"] == catalog
            prompt = "Review this room message."
            dispatch = {
                "protocol_version": 2,
                "room_id": "room-1",
                "home_install_id": "install-home",
                "authority_gateway_id": "gateway-home",
                "authority_epoch": 1,
                "member_id": "member-reviewer",
                "target_install_id": catalog["installation_id"],
                "target_profile": "default",
                "task_id": "task-room-1",
                "execution_generation": 1,
                "source_event_seq": 1,
                "cancellation_scope_id": "cancel-room-1",
                "prompt": prompt,
                "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
                "capability_digest": catalog["catalog_digest"],
                "execution_policy_digest": catalog["execution_policy"][
                    "policy_digest"
                ],
                "trace_id": "trace-room-1",
            }
            with patch.object(adapter, "_create_agent") as create:
                agent = MagicMock()
                agent.run_conversation.return_value = {
                    "final_response": "Scoped room reply."
                }
                agent.session_prompt_tokens = agent.session_completion_tokens = (
                    agent.session_total_tokens
                ) = 0
                create.return_value = agent
                started = await cli.post(
                    "/v1/runs",
                    json={"input": prompt, "hosted_room_dispatch": dispatch},
                    headers={
                        "Authorization": f"HermesRoom {grant}",
                        "Idempotency-Key": "room:task-room-1:1",
                    },
                )
                started_body = await started.json()
                assert started.status == 202
                run_id = started_body["run_id"]
                for _ in range(40):
                    status = await cli.get(
                        f"/v1/runs/{run_id}",
                        headers={"Authorization": f"HermesRoom {grant}"},
                    )
                    status_body = await status.json()
                    if status_body.get("status") == "completed":
                        break
                    await asyncio.sleep(0.05)
            assert status.status == 200
            assert status_body["output"] == "Scoped room reply."
            session_id = status_body["session_id"]
            row = (await adapter._ensure_store_async()).sessions.get(session_id)
            assert row.source == "bot_room"
            assert row.title == "Group: room-1"
            assert catalog["installation_id"] == (
                hosted_rooms.local_authority_gateway_id()
            )

    @pytest.mark.asyncio
    async def test_scoped_grant_rejects_capability_and_target_tampering(
        self, auth_adapter, tmp_path
    ):
        adapter = auth_adapter
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        app = _create_runs_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            invitation_body = await invitation.json()
            prompt = "Review."
            dispatch = {
                "protocol_version": 2,
                "room_id": "room-1",
                "home_install_id": "install-home",
                "authority_gateway_id": "gateway-home",
                "authority_epoch": 1,
                "member_id": "member-reviewer",
                "target_install_id": invitation_body["catalog"]["installation_id"],
                "target_profile": "default",
                "task_id": "task-room-1",
                "execution_generation": 1,
                "source_event_seq": 1,
                "cancellation_scope_id": "cancel-room-1",
                "prompt": prompt,
                "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
                "capability_digest": "f" * 64,
                "execution_policy_digest": invitation_body["catalog"][
                    "execution_policy"
                ]["policy_digest"],
                "trace_id": "trace-room-1",
            }
            with patch.object(adapter, "_create_agent") as create:
                rejected = await cli.post(
                    "/v1/runs",
                    json={"input": prompt, "hosted_room_dispatch": dispatch},
                    headers={
                        "Authorization": f"HermesRoom {invitation_body['grant']}",
                        "Idempotency-Key": "room:task-room-1:1",
                    },
                )
            assert rejected.status == 403
            create.assert_not_called()

    @pytest.mark.asyncio
    async def test_room_grant_run_cannot_choose_memory_scope(self, auth_adapter, tmp_path):
        """X-Hermes-Session-Key is reserved for API-key callers; a room grant is refused
        before anything starts, and the same dispatch without the header still runs."""
        adapter = auth_adapter
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        app = _create_runs_app(adapter)
        async with TestClient(TestServer(app)) as cli:
            invitation = await cli.post(
                "/v1/room-members/invitations",
                json={
                    "room_id": "room-1",
                    "home_install_id": "install-home",
                    "authority_gateway_id": "gateway-home",
                    "authority_epoch": 1,
                    "member_id": "member-reviewer",
                },
                headers={"Authorization": "Bearer sk-secret"},
            )
            invitation_body = await invitation.json()
            catalog = invitation_body["catalog"]
            prompt = "Review."
            dispatch = {
                "protocol_version": 2,
                "room_id": "room-1",
                "home_install_id": "install-home",
                "authority_gateway_id": "gateway-home",
                "authority_epoch": 1,
                "member_id": "member-reviewer",
                "target_install_id": catalog["installation_id"],
                "target_profile": "default",
                "task_id": "task-room-1",
                "execution_generation": 1,
                "source_event_seq": 1,
                "cancellation_scope_id": "cancel-room-1",
                "prompt": prompt,
                "prompt_digest": hashlib.sha256(prompt.encode()).hexdigest(),
                "capability_digest": catalog["catalog_digest"],
                "execution_policy_digest": catalog["execution_policy"]["policy_digest"],
                "trace_id": "trace-room-1",
            }
            headers = {
                "Authorization": f"HermesRoom {invitation_body['grant']}",
                "Idempotency-Key": "room:task-room-1:1",
            }
            with patch.object(adapter, "_create_agent") as create:
                agent = MagicMock()
                agent.run_conversation.return_value = {"final_response": "ok"}
                agent.session_prompt_tokens = agent.session_completion_tokens = (
                    agent.session_total_tokens) = 0
                create.return_value = agent
                rejected = await cli.post(
                    "/v1/runs",
                    json={"input": prompt, "hosted_room_dispatch": dispatch},
                    headers={**headers, "X-Hermes-Session-Key": "agent:main:webui:dm:user-42"},
                )
                rejected_body = await rejected.json()
                assert rejected.status == 403
                assert "X-Hermes-Session-Key" in rejected_body["error"]["message"]
                assert "X-Hermes-Session-Key" not in rejected.headers
                assert adapter._run_statuses == {}
                create.assert_not_called()
                accepted = await cli.post(
                    "/v1/runs",
                    json={"input": prompt, "hosted_room_dispatch": dispatch},
                    headers=headers,
                )
                assert accepted.status == 202
                assert "X-Hermes-Session-Key" not in accepted.headers


    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        ["/v1/room-members/grants/refresh", "/v1/room-members/grants/revoke"],
    )
    async def test_grant_routes_authenticate_before_reading_the_body(
        self, auth_adapter, path, monkeypatch
    ):
        """A missing grant answers 401 even when the body is malformed or carries
        unexpected fields — like every sibling route, the grant is verified
        before the request body is parsed."""

        reads = []  # recorded, not raised: a route may answer any exception as a grant failure

        async def _read(request):
            reads.append(request.path)
            return {}, None

        monkeypatch.setattr(auth_adapter, "_read_json_body", _read)
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            malformed = await cli.post(
                path,
                data="{never parsed",
                headers={"Content-Type": "application/json"},
            )
            unexpected = await cli.post(path, json={"surprise": True})
            for response in (malformed, unexpected):
                assert response.status == 401
                assert (await response.json())["error"]["code"] == "invalid_room_grant"
        assert reads == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("path", "expected_code"),
        [
            ("/v1/room-members/grants/refresh", "invalid_room_grant_refresh"),
            ("/v1/room-members/grants/revoke", "invalid_room_grant_revoke"),
        ],
    )
    async def test_grant_routes_still_validate_the_body_for_a_valid_grant(
        self, auth_adapter, path, expected_code
    ):
        """Authenticating first must not skip body validation: a live grant with
        a malformed or unexpected body still gets the route's 400."""
        from gateway import hosted_rooms
        from gateway.hosted_room_peer import (
            decode_room_grant,
            issue_room_grant,
        )
        from gateway.hosted_rooms import local_authority_gateway_id

        grant = issue_room_grant(
            auth_adapter._room_grant_secret(),
            grant_id="grant-body-check",
            room_id="room-1",
            home_install_id="install-home",
            authority_gateway_id="install-home",
            authority_epoch=1,
            member_id="member-peer",
            target_install_id=local_authority_gateway_id(),
            target_profile="default",
            issued_at=time.time(),
            ttl_seconds=300,
            status_expires_at=time.time() + 3600,
        )
        claims = decode_room_grant(
            auth_adapter._room_grant_secret(), grant, permission="status"
        )
        hosted_rooms.reserve_peer_room(
            storage_handle(get_hermes_home()),
            placement="shared",
            claims=claims,
            expires_at=float(claims["status_expires_at"]),
        )
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            malformed = await cli.post(
                path,
                data="{never parsed",
                headers={
                    "Authorization": f"HermesRoom {grant}",
                    "Content-Type": "application/json",
                },
            )
            unexpected = await cli.post(
                path,
                json={"surprise": True},
                headers={"Authorization": f"HermesRoom {grant}"},
            )
            assert malformed.status == 400
            assert unexpected.status == 400
            assert (await unexpected.json())["error"]["code"] == expected_code

    @pytest.mark.asyncio
    async def test_grant_revoked_while_the_refresh_body_arrives_mints_nothing(
        self, auth_adapter, monkeypatch
    ):
        """The first check runs before the body: a refresh held open across a revocation
        must not hand out a grant issued after it."""
        reading = asyncio.Event()
        read_json_body = auth_adapter._read_json_body

        async def _read(request):
            if request.path.endswith("/refresh"):
                reading.set()
            return await read_json_body(request)

        monkeypatch.setattr(auth_adapter, "_read_json_body", _read)
        app = _create_runs_app(auth_adapter)
        async with TestClient(TestServer(app)) as cli:
            invited = await cli.post(
                "/v1/room-members/invitations",
                json={"room_id": "room-1", "home_install_id": "install-home",
                      "authority_gateway_id": "install-home", "authority_epoch": 1,
                      "member_id": "member-peer"},
                headers={"Authorization": "Bearer sk-secret"},
            )
            assert invited.status == 201
            headers = {"Authorization": f"HermesRoom {(await invited.json())['grant']}"}

            async def body():
                yield b"{"
                await asyncio.wait_for(reading.wait(), 10)
                revoked = await cli.post("/v1/room-members/grants/revoke", json={}, headers=headers)
                assert revoked.status == 200
                yield b"}"

            unhindered = await cli.post("/v1/room-members/grants/refresh", json={}, headers=headers)
            assert unhindered.status == 200
            reading.clear()
            refreshed = await cli.post(
                "/v1/room-members/grants/refresh", data=body(),
                headers={**headers, "Content-Type": "application/json"},
            )
            assert refreshed.status == 403
            assert (await refreshed.json())["error"]["code"] == "room_reauthorization_required"

    @pytest.mark.asyncio
    async def test_grant_expired_while_the_revoke_body_arrives_is_not_reported_revoked(
        self, auth_adapter, monkeypatch
    ):
        """An expired grant writes no revocation, so the route must not answer success."""
        from gateway.hosted_room_peer import issue_room_grant
        from gateway.hosted_rooms import local_authority_gateway_id

        grant = issue_room_grant(
            auth_adapter._room_grant_secret(), grant_id="grant-short", room_id="room-1",
            home_install_id="install-home", authority_gateway_id="install-home", authority_epoch=1,
            member_id="member-peer", target_install_id=local_authority_gateway_id(),
            target_profile="default", issued_at=time.time(), ttl_seconds=300)
        expired_at = time.time() + 3600
        read_json_body = auth_adapter._read_json_body

        async def _read(request):
            result = await read_json_body(request)
            monkeypatch.setattr(time, "time", lambda: expired_at)
            return result

        monkeypatch.setattr(auth_adapter, "_read_json_body", _read)
        async with TestClient(TestServer(_create_runs_app(auth_adapter))) as cli:
            revoked = await cli.post(
                "/v1/room-members/grants/revoke", json={}, headers={"Authorization": f"HermesRoom {grant}"})
            assert revoked.status == 401
            assert (await revoked.json())["error"]["code"] == "invalid_room_grant"


class TestRunSessionKeyOutsideRooms:
    @pytest.mark.asyncio
    async def test_api_key_run_keeps_its_memory_scope(self, auth_adapter, tmp_path):
        _use_idempotency_db(auth_adapter, tmp_path / "idem.db")
        async with TestClient(TestServer(_create_runs_app(auth_adapter))) as cli:
            with patch.object(auth_adapter, "_create_agent") as create:
                agent = MagicMock()
                agent.run_conversation.return_value = {"final_response": "ok"}
                agent.session_prompt_tokens = agent.session_completion_tokens = (
                    agent.session_total_tokens) = 0
                create.return_value = agent
                started = await cli.post(
                    "/v1/runs", json={"input": "hi"},
                    headers={"Authorization": "Bearer sk-secret", "X-Hermes-Session-Key": "webui:chan-1"})
                assert started.status == 202
                assert started.headers["X-Hermes-Session-Key"] == "webui:chan-1"
                await async_wait_until(lambda: create.called, what="agent created")
            assert create.call_args.kwargs["gateway_session_key"] == "webui:chan-1"

    @pytest.mark.asyncio
    async def test_run_session_key_refused_when_no_api_key_is_configured(self, tmp_path):
        adapter = _make_adapter()
        _use_idempotency_db(adapter, tmp_path / "idem.db")
        async with TestClient(TestServer(_create_runs_app(adapter))) as cli:
            with patch.object(adapter, "_create_agent") as create:
                refused = await cli.post(
                    "/v1/runs", json={"input": "hi"},
                    headers={"Authorization": "Bearer any", "X-Hermes-Session-Key": "webui:chan-1"})
                assert refused.status == 403
                assert "X-Hermes-Session-Key" in (await refused.json())["error"]["message"]
                create.assert_not_called()
                plain = await cli.post("/v1/runs", json={"input": "hi"})
                assert plain.status == 202
            assert adapter._run_statuses.keys() == {(await plain.json())["run_id"]}

    @pytest.mark.parametrize("authorization,authenticated", [
        ("Bearer sk-secret", True), ("Bearer  sk-secret ", True), ("sk-secret", False),
        ("bearer sk-secret", False), ("Basic sk-secret", False), ("Bearer\tsk-secret", False),
        ("HermesRoom sk-secret", False), ("", False)])
    def test_session_key_accepts_exactly_the_credentials_auth_accepts(
            self, auth_adapter, authorization, authenticated):
        request = make_mocked_request("POST", "/v1/runs", headers={
            "Authorization": authorization, "X-Hermes-Session-Key": "webui:chan-1"})
        assert (auth_adapter._check_auth(request) is None) is authenticated
        key, error = auth_adapter._parse_session_key_header(request)
        assert (key == "webui:chan-1") is authenticated
        assert (error is not None and error.status == 403) is not authenticated

    def test_session_key_follows_the_routed_profiles_api_key(self, tmp_path, monkeypatch):
        from agent import secret_scope
        from gateway.platforms.api_server import _api_request_profile
        worker_home = tmp_path / "profiles" / "worker"
        worker_home.mkdir(parents=True)
        (worker_home / ".env").write_text("API_SERVER_KEY=worker-profile-api-key-123456\n", encoding="utf-8")
        monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda name: worker_home)
        adapter = _make_adapter(api_key="default-listener-api-key-123456")
        secret_scope.set_multiplex_active(True)
        token = _api_request_profile.set("worker")
        try:
            with adapter._profile_scope("worker"):
                for presented, authenticated in (
                        ("worker-profile-api-key-123456", True), ("default-listener-api-key-123456", False)):
                    request = make_mocked_request("POST", "/p/worker/v1/runs", headers={
                        "Authorization": f"Bearer {presented}", "X-Hermes-Session-Key": "webui:chan-1"})
                    assert (adapter._check_auth(request) is None) is authenticated
                    assert (adapter._parse_session_key_header(request)[0] == "webui:chan-1") is authenticated
        finally:
            _api_request_profile.reset(token)
            secret_scope.set_multiplex_active(False)
