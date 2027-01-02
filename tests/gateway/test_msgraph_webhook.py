"""Tests for the Microsoft Graph webhook adapter."""

import asyncio
import json

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, _apply_env_overrides
from gateway.platforms.msgraph_webhook import AIOHTTP_AVAILABLE, MSGraphWebhookAdapter


def _make_adapter(**extra_overrides) -> MSGraphWebhookAdapter:
    extra = {
        "host": "127.0.0.1",
        "client_state": "expected-client-state",
        "accepted_resources": ["communications/onlineMeetings"],
    }
    extra.update(extra_overrides)
    return MSGraphWebhookAdapter(PlatformConfig(enabled=True, extra=extra))


class _FakeRequest:
    def __init__(
        self,
        *,
        query=None,
        json_payload=None,
        raw_body: bytes | None = None,
        content_length: int | None = None,
        remote="127.0.0.1",
    ):
        self.query = query or {}
        self._json_payload = json_payload
        self._raw_body = raw_body
        self.content_length = content_length
        self.remote = remote

    async def json(self):
        if isinstance(self._json_payload, Exception):
            raise self._json_payload
        return self._json_payload

    async def read(self):
        if self._raw_body is not None:
            return self._raw_body
        return json.dumps(self._json_payload or {}).encode("utf-8")


class TestMSGraphWebhookConfig:
    def test_gateway_config_accepts_msgraph_webhook_platform(self):
        config = GatewayConfig.from_dict(
            {
                "platforms": {
                    "msgraph_webhook": {
                        "enabled": True,
                        "extra": {"client_state": "expected"},
                    }
                }
            }
        )

        assert Platform.MSGRAPH_WEBHOOK in config.platforms
        assert Platform.MSGRAPH_WEBHOOK in config.get_connected_platforms()


class TestMSGraphValidationHandshake:

    @pytest.mark.anyio
    async def test_validation_token_echo_on_get(self):
        adapter = _make_adapter()
        resp = await adapter._handle_validation(
            _FakeRequest(query={"validationToken": "abc123"})
        )
        assert resp.status == 200
        assert resp.text == "abc123"
        assert resp.content_type == "text/plain"


class TestMSGraphNotifications:
    @pytest.mark.anyio
    async def test_missing_client_state_is_auth_rejected(self):
        adapter = _make_adapter(client_state=None)
        payload = {
            "value": [
                {
                    "id": "notif-no-client-state",
                    "subscriptionId": "sub-1",
                    "changeType": "updated",
                    "resource": "communications/onlineMeetings/meeting-1",
                }
            ]
        }
        resp = await adapter._handle_notification(_FakeRequest(json_payload=payload))
        assert resp.status == 403

    @pytest.mark.anyio
    async def test_valid_notification_accepted_and_scheduled(self):
        adapter = _make_adapter()
        scheduled: list[tuple[dict, object]] = []

        async def _capture(notification, event):
            scheduled.append((notification, event))

        adapter.set_notification_scheduler(_capture)
        payload = {
            "value": [
                {
                    "id": "notif-1",
                    "subscriptionId": "sub-1",
                    "changeType": "updated",
                    "resource": "communications/onlineMeetings/meeting-1",
                    "clientState": "expected-client-state",
                    "resourceData": {"id": "meeting-1"},
                }
            ]
        }

        resp = await adapter._handle_notification(_FakeRequest(json_payload=payload))
        # Success is 202 with empty body: internal counters must not leak to
        # the wire. Counters are still observable via /health.
        assert resp.status == 202
        assert resp.body is None or not resp.body

        await asyncio.sleep(0.05)

        assert len(scheduled) == 1
        notification, event = scheduled[0]
        assert notification["id"] == "notif-1"
        assert event.source.platform == Platform.MSGRAPH_WEBHOOK
        assert event.source.chat_type == "webhook"
        assert event.message_id == "id:notif-1"

    @pytest.mark.anyio
    async def test_oversized_notification_rejected_by_content_length(self):
        adapter = _make_adapter(max_body_bytes=100)
        payload = {
            "value": [
                {
                    "id": "notif-oversized",
                    "subscriptionId": "sub-1",
                    "changeType": "updated",
                    "resource": "communications/onlineMeetings/meeting-1",
                    "clientState": "expected-client-state",
                }
            ]
        }

        resp = await adapter._handle_notification(
            _FakeRequest(json_payload=payload, content_length=101)
        )

        assert resp.status == 413


    @pytest.mark.anyio
    async def test_non_ascii_client_state_rejected_without_raising(self):
        """A non-ASCII clientState (attacker-controlled request body) must be
        rejected with 403, not crash the handler: hmac.compare_digest raises
        TypeError on a str containing non-ASCII characters."""
        adapter = _make_adapter()
        payload = {
            "value": [
                {
                    "id": "notif-nonascii",
                    "subscriptionId": "sub-1",
                    "changeType": "updated",
                    "resource": "communications/onlineMeetings/meeting-x",
                    "clientState": "ské-not-the-secret",
                }
            ]
        }
        response = await adapter._handle_notification(
            _FakeRequest(json_payload=payload)
        )
        assert response.status == 403


    @pytest.mark.anyio
    async def test_resource_patterns_accept_leading_slash(self):
        adapter = _make_adapter(accepted_resources=["/communications/onlineMeetings"])
        adapter.set_notification_scheduler(lambda notification, event: None)
        payload = {
            "value": [
                {
                    "id": "notif-slash",
                    "subscriptionId": "sub-1",
                    "changeType": "updated",
                    "resource": "communications/onlineMeetings/meeting-4",
                    "clientState": "expected-client-state",
                }
            ]
        }

        resp = await adapter._handle_notification(_FakeRequest(json_payload=payload))
        assert resp.status == 202


class TestMSGraphSourceIPAllowlist:
    @pytest.mark.anyio
    async def test_public_bind_without_allowlist_fails_closed(self):
        """Public binds must not accept requests until a source allowlist is configured."""
        adapter = _make_adapter(host="0.0.0.0", allowed_source_cidrs=[])
        payload = {
            "value": [
                {
                    "id": "notif-ip",
                    "resource": "communications/onlineMeetings/m",
                    "clientState": "expected-client-state",
                }
            ]
        }
        resp = await adapter._handle_notification(
            _FakeRequest(json_payload=payload, remote="203.0.113.99")
        )
        assert resp.status == 403

    @pytest.mark.anyio
    async def test_post_from_disallowed_ip_rejected(self):
        adapter = _make_adapter(allowed_source_cidrs=["10.0.0.0/8"])
        payload = {
            "value": [
                {
                    "id": "notif-ip-bad",
                    "resource": "communications/onlineMeetings/m",
                    "clientState": "expected-client-state",
                }
            ]
        }
        resp = await adapter._handle_notification(
            _FakeRequest(json_payload=payload, remote="203.0.113.99")
        )
        assert resp.status == 403




class TestMSGraphUnboundMeetingPipeline:
    """A profile that enables the Teams meeting pipeline expects its notifications to go to the pipeline. While
    the plugin is not bound (refused by ``plugins.isolation: host``, not installed yet, failed to load) they must
    not start agent turns instead, which costs model calls and produces no summaries. A listener whose profile
    never enabled the pipeline keeps the agent-turn path."""

    @pytest.mark.anyio
    @pytest.mark.parametrize(("plugins", "admitted"), [
        ("plugins:\n  enabled: [teams-pipeline]\n  isolation: host\n", 0),
        ("plugins:\n  enabled: [teams_pipeline]\n", 0),                      # core's bundled key
        ("plugins:\n  enabled: [teams-pipeline]\n  disabled: [teams-pipeline]\n", 1),
        ("", 1),
    ])
    async def test_notifications_reach_the_agent_only_without_the_pipeline(self, tmp_path, monkeypatch, caplog,
                                                                          plugins, admitted):
        if not AIOHTTP_AVAILABLE:
            pytest.skip("aiohttp not installed")
        home = tmp_path / "home"
        home.mkdir()
        (home / "config.yaml").write_text(plugins, encoding="utf-8")
        managed = tmp_path / "managed"
        managed.mkdir()
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        monkeypatch.setenv("HERMES_HOME", str(home))
        adapter = _make_adapter(port=0, allowed_source_cidrs=[])
        turns = []

        async def _admit(event):
            turns.append(event)

        monkeypatch.setattr(adapter, "_admit_notification", _admit)
        payload = {"value": [{"id": f"notif-{i}", "subscriptionId": "sub-1", "changeType": "updated",
                              "resource": f"communications/onlineMeetings/meeting-{i}",
                              "clientState": "expected-client-state"} for i in range(2)]}
        try:
            assert await adapter.connect() is True
            with caplog.at_level("WARNING", logger="gateway.platforms.msgraph_webhook"):
                resp = await adapter._handle_notification(_FakeRequest(json_payload=payload))
        finally:
            await adapter.disconnect()
        assert resp.status == 202
        assert len(turns) == 2 * admitted
        warned = [r for r in caplog.records if "Teams meeting pipeline is enabled" in r.getMessage()]
        assert len(warned) == (1 - admitted)  # said once, not once per notification

    @pytest.mark.anyio
    async def test_disabling_the_pipeline_on_a_running_listener_restores_agent_turns(self, tmp_path, monkeypatch):
        """The selection is read per unbound notification, so `hermes plugins disable teams-pipeline` takes effect
        without a reconnect."""
        if not AIOHTTP_AVAILABLE:
            pytest.skip("aiohttp not installed")
        home = tmp_path / "home"
        home.mkdir()
        (home / "config.yaml").write_text("plugins:\n  enabled: [teams-pipeline]\n", encoding="utf-8")
        managed = tmp_path / "managed"
        managed.mkdir()
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        monkeypatch.setenv("HERMES_HOME", str(home))
        adapter = _make_adapter(port=0, allowed_source_cidrs=[])
        turns = []

        async def _admit(event):
            turns.append(event)

        monkeypatch.setattr(adapter, "_admit_notification", _admit)

        def payload(i):
            return {"value": [{"id": f"notif-d{i}", "subscriptionId": "sub-1", "changeType": "updated",
                               "resource": f"communications/onlineMeetings/m-{i}",
                               "clientState": "expected-client-state"}]}
        try:
            assert await adapter.connect() is True
            await adapter._handle_notification(_FakeRequest(json_payload=payload(0)))
            assert turns == []
            # A half-saved edit that does not parse keeps the last good decision (no agent turns).
            (home / "config.yaml").write_text("plugins: [unclosed\n", encoding="utf-8")
            await adapter._handle_notification(_FakeRequest(json_payload=payload(1)))
            assert turns == []
            (home / "config.yaml").write_text("plugins:\n  enabled: [teams-pipeline]\n  disabled: [teams-pipeline]\n",
                                              encoding="utf-8")
            await adapter._handle_notification(_FakeRequest(json_payload=payload(2)))
        finally:
            await adapter.disconnect()
        assert len(turns) == 1


@pytest.mark.parametrize("prompt", ["", "New: {notification.resourceData}"])
def test_notification_text_is_whole_or_marked_as_cut(prompt):
    adapter = _make_adapter(prompt=prompt)

    def text(size):
        notification = {"subscriptionId": "s", "resourceData": {"body": "b" * size, "z": "LAST_FIELD"}}
        return adapter._build_message_event(notification, "receipt").text

    assert "LAST_FIELD" in text(6000)
    huge = text(300_000)
    assert "LAST_FIELD" not in huge and "chars omitted" in huge


def test_render_prompt_strips_client_state_from_default_and_template():
    secret = "expected-graph-shared-secret"
    notif = {
        "id": "notif-secret-1",
        "subscriptionId": "sub-1",
        "changeType": "created",
        "resource": "teams/123",
        "clientState": secret,
    }
    default_adapter = _make_adapter()
    rendered_default = default_adapter._render_prompt(notif)
    assert secret not in rendered_default
    assert "clientState" not in rendered_default
    assert "teams/123" in rendered_default
    # Original dict is not mutated for direct callers.
    assert notif["clientState"] == secret

    tpl_adapter = _make_adapter(prompt="Event {resource}: {notification} / raw={notification.clientState}")
    rendered_tpl = tpl_adapter._render_prompt(notif)
    assert secret not in rendered_tpl
    assert rendered_tpl.endswith(" / raw={notification.clientState}")
    prefix = rendered_tpl.removesuffix(" / raw={notification.clientState}")
    assert "clientState" not in prefix
    assert "teams/123" in prefix


@pytest.mark.anyio
async def test_ingest_notification_scrubs_client_state_from_raw_message_and_scheduler():
    secret = "expected-client-state"
    adapter = _make_adapter()
    seen: list[tuple[dict, object]] = []

    def _capture(notification, event):
        seen.append((notification, event))

    adapter.set_notification_scheduler(_capture)
    incoming = {
        "id": "notif-ingest-1",
        "subscriptionId": "sub-1",
        "changeType": "updated",
        "resource": "communications/onlineMeetings/m-1",
        "clientState": secret,
    }
    status = await adapter._ingest_notification(incoming)
    assert status == "accepted"
    assert len(seen) == 1
    sched_notif, event = seen[0]
    assert "clientState" not in sched_notif
    assert secret not in json.dumps(sched_notif)
    assert "clientState" not in event.raw_message
    assert secret not in json.dumps(event.raw_message)
    assert secret not in event.text
    # Caller's dict was not mutated.
    assert incoming["clientState"] == secret

