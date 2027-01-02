"""Tests for gateway.approval_delegation — native approval delegation."""

import asyncio
import threading
import time
from unittest.mock import patch, MagicMock

import pytest


# ── Config tests ────────────────────────────────────────────────────────


class TestDelegationConfig:
    """Test config loading and admin lookup."""

    def _reset_config(self):
        """Reset the cached config between tests."""
        import gateway.approval_delegation as mod
        mod._delegation_config = None

    def test_delegation_disabled_by_default(self):
        """Delegation is disabled when config has no delegation section."""
        self._reset_config()
        with patch("hermes_cli.config.load_config", return_value={}):
            from gateway.approval_delegation import is_delegation_enabled
            assert is_delegation_enabled() is False

    def test_delegation_enabled(self):
        """Delegation is enabled when config says so."""
        self._reset_config()
        config = {
            "approvals": {
                "delegation": {
                    "enabled": True,
                    "admins": [
                        {"platform": "feishu", "user_id": "admin1"}
                    ]
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=config):
            from gateway.approval_delegation import is_delegation_enabled, get_admins
            assert is_delegation_enabled() is True
            admins = get_admins()
            assert len(admins) == 1
            assert admins[0]["platform"] == "feishu"
            assert admins[0]["user_id"] == "admin1"

    def test_admin_user_detection(self):
        """is_admin_user correctly identifies admins."""
        self._reset_config()
        config = {
            "approvals": {
                "delegation": {
                    "enabled": True,
                    "admins": [
                        {"platform": "feishu", "user_id": "admin1"},
                        {"platform": "weixin", "user_id": "admin2"},
                    ]
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=config):
            from gateway.approval_delegation import is_admin_user
            assert is_admin_user("feishu", "admin1") is True
            assert is_admin_user("weixin", "admin2") is True
            assert is_admin_user("feishu", "regular_user") is False
            assert is_admin_user("telegram", "admin1") is False

    def test_admin_chat_id_defaults_to_user_id(self):
        """chat_id defaults to user_id when not specified."""
        self._reset_config()
        config = {
            "approvals": {
                "delegation": {
                    "enabled": True,
                    "admins": [
                        {"platform": "feishu", "user_id": "admin1"}
                    ]
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=config):
            from gateway.approval_delegation import get_admins
            admins = get_admins()
            assert admins[0]["chat_id"] == "admin1"

    def test_admin_explicit_chat_id(self):
        """chat_id can be explicitly set."""
        self._reset_config()
        config = {
            "approvals": {
                "delegation": {
                    "enabled": True,
                    "admins": [
                        {"platform": "feishu", "user_id": "admin1", "chat_id": "oc_123"}
                    ]
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=config):
            from gateway.approval_delegation import get_admins
            admins = get_admins()
            assert admins[0]["chat_id"] == "oc_123"

    def test_multiple_admins(self):
        """Multiple admins are loaded correctly."""
        self._reset_config()
        config = {
            "approvals": {
                "delegation": {
                    "enabled": True,
                    "admins": [
                        {"platform": "feishu", "user_id": "admin1"},
                        {"platform": "weixin", "user_id": "admin2"},
                    ]
                }
            }
        }
        with patch("hermes_cli.config.load_config", return_value=config):
            from gateway.approval_delegation import get_admins
            admins = get_admins()
            assert len(admins) == 2
            assert admins[0]["platform"] == "feishu"
            assert admins[1]["platform"] == "weixin"

    def test_config_follows_profile_path_and_live_edits(self):
        """Multiplexed gateways: each profile's policy is read from its own config, live."""
        import gateway.approval_delegation as mod
        mod._delegation_config = None
        path = {"v": "/profiles/a/config.yaml"}
        cfg_a = {"approvals": {"delegation": {"enabled": True, "admins": [
            {"platform": "telegram", "user_id": "admin-a"}]}}}
        cfg_b = {"approvals": {"delegation": {"enabled": True, "admins": [
            {"platform": "slack", "user_id": "admin-b"}]}}}
        configs = {path["v"]: cfg_a, "/profiles/b/config.yaml": cfg_b}
        with patch("hermes_cli.config.load_config", side_effect=lambda: configs[path["v"]]):
            from gateway.approval_delegation import get_admins
            assert [a["user_id"] for a in get_admins()] == ["admin-a"]
            path["v"] = "/profiles/b/config.yaml"
            assert [a["user_id"] for a in get_admins()] == ["admin-b"]
            path["v"] = "/profiles/a/config.yaml"
            assert [a["user_id"] for a in get_admins()] == ["admin-a"]
            # A live config edit (admin removed) takes effect on the next read — no restart.
            configs[path["v"]] = {"approvals": {"delegation": {"enabled": True, "admins": []}}}
            assert get_admins() == []
        mod._delegation_config = None

    def test_delivery_adapter_is_resolved_per_profile_and_relay(self):
        from types import SimpleNamespace
        from gateway.config import Platform
        from gateway.approval_delegation import delivery_adapter_for_platform
        primary_bot, secondary_bot, relay = object(), object(), object()

        class Runner:
            adapters = {Platform.TELEGRAM: primary_bot}

            def _adapters_for_profile(self, profile):
                return {Platform.TELEGRAM: secondary_bot} if profile == "secondary" else self.adapters

            def _fronting_relay(self, platform, profile):
                return relay if profile == "relayed" and platform is Platform.SLACK else None

        r = Runner()
        assert delivery_adapter_for_platform(r, Platform.TELEGRAM, None) is primary_bot
        assert delivery_adapter_for_platform(r, Platform.TELEGRAM, "secondary") is secondary_bot
        assert delivery_adapter_for_platform(r, Platform.SLACK, "relayed") is relay
        # A profile without that platform (and no Relay fronting it) fails closed —
        # it must never borrow the primary profile's bot.
        assert delivery_adapter_for_platform(r, Platform.SLACK, "secondary") is None
        bare = SimpleNamespace(adapters={Platform.TELEGRAM: primary_bot})
        assert delivery_adapter_for_platform(bare, Platform.TELEGRAM, "any") is primary_bot

        class Gated(Runner):
            def _shared_bot_target_allowed(self, platform, profile, chat_id, thread_id=None):
                return chat_id == "allowed-chat"

        g = Gated()
        assert delivery_adapter_for_platform(
            g, Platform.TELEGRAM, "secondary", chat_id="allowed-chat") is secondary_bot
        # A borrowed shared-bot adapter may not write to a chat no route hands to the profile.
        assert delivery_adapter_for_platform(
            g, Platform.TELEGRAM, "secondary", chat_id="other-chat") is None


# ── Delegation state tests ──────────────────────────────────────────────


class TestDelegationState:
    """Test delegation registration, resolution, and cleanup."""

    def setup_method(self):
        """Clear delegation state before each test."""
        from gateway.approval_delegation import clear_all_delegations
        clear_all_delegations()

    def test_register_and_resolve(self):
        """Can register and resolve a delegation."""
        from gateway.approval_delegation import register_delegation, resolve_delegation

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_123",
            session_key="sk_abc",
            user_platform="weixin",
            user_chat_id="wx_user",
            command="rm -rf /",
            description="destructive delete",
        )

        entry = resolve_delegation("feishu", "oc_123")
        assert entry is not None
        assert entry["session_key"] == "sk_abc"
        assert entry["user_platform"] == "weixin"
        assert entry["user_chat_id"] == "wx_user"
        assert entry["command"] == "rm -rf /"

    def test_resolve_nonexistent(self):
        """Resolving a nonexistent delegation returns None."""
        from gateway.approval_delegation import resolve_delegation
        assert resolve_delegation("feishu", "nonexistent") is None

    def test_clear_delegation(self):
        """Clearing a delegation removes it."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation, clear_delegation,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_123",
            session_key="sk_abc",
            user_platform="weixin",
            user_chat_id="wx_user",
        )

        clear_delegation("feishu", "oc_123", session_key="sk_abc")
        assert resolve_delegation("feishu", "oc_123") is None

    def test_stale_delegation_expires(self):
        """Delegations older than TTL are automatically pruned."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation, _DELEGATION_TTL,
            _delegation_map,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_123",
            session_key="sk_abc",
            user_platform="weixin",
            user_chat_id="wx_user",
        )

        # Manually age the entry
        _delegation_map["feishu:oc_123"]["sk_abc"]["created_at"] = time.monotonic() - _DELEGATION_TTL - 1

        assert resolve_delegation("feishu", "oc_123") is None

    def test_concurrent_delegations_to_same_admin(self):
        """Multiple concurrent delegations to the same admin coexist."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_admin",
            session_key="sk_1",
            user_platform="weixin",
            user_chat_id="wx_1",
            command="cmd1",
        )
        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_admin",
            session_key="sk_2",
            user_platform="telegram",
            user_chat_id="tg_2",
            command="cmd2",
        )

        # resolve_delegation returns the most recent
        entry = resolve_delegation("feishu", "oc_admin")
        assert entry is not None
        assert entry["session_key"] == "sk_2"

    def test_concurrent_delegations_independent_clear(self):
        """Clearing one delegation doesn't affect others."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation, clear_delegation,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_admin",
            session_key="sk_1",
            user_platform="weixin",
            user_chat_id="wx_1",
        )
        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_admin",
            session_key="sk_2",
            user_platform="telegram",
            user_chat_id="tg_2",
        )

        clear_delegation("feishu", "oc_admin", session_key="sk_1")

        # sk_2 should still be there
        entry = resolve_delegation("feishu", "oc_admin")
        assert entry is not None
        assert entry["session_key"] == "sk_2"

    def test_clear_all_delegations(self):
        """clear_all_delegations removes everything."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation, clear_all_delegations,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_111",
            session_key="sk_1",
            user_platform="weixin",
            user_chat_id="wx_1",
        )
        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_222",
            session_key="sk_2",
            user_platform="telegram",
            user_chat_id="tg_2",
        )

        clear_all_delegations()
        assert resolve_delegation("feishu", "oc_111") is None
        assert resolve_delegation("feishu", "oc_222") is None

    def test_multiple_admins_different_platforms(self):
        """Delegations to admins on different platforms are independent."""
        from gateway.approval_delegation import (
            register_delegation, resolve_delegation,
        )

        register_delegation(
            admin_platform="feishu",
            admin_chat_id="oc_feishu",
            session_key="sk_1",
            user_platform="weixin",
            user_chat_id="wx_1",
        )
        register_delegation(
            admin_platform="telegram",
            admin_chat_id="tg_admin",
            session_key="sk_2",
            user_platform="weixin",
            user_chat_id="wx_2",
        )

        e1 = resolve_delegation("feishu", "oc_feishu")
        e2 = resolve_delegation("telegram", "tg_admin")
        assert e1["session_key"] == "sk_1"
        assert e2["session_key"] == "sk_2"


class TestAdminIdentityGateDetection:
    """N1 (adversarial review): delegation button UX must only route to
    adapters whose click callbacks enforce the admin identity gate.

    Upstream made ``send_exec_approval`` a base template method that always
    accepts ``admin_user_id`` and renders via ``_send_exec_approval_prompt``,
    so a signature probe no longer distinguishes enforcing adapters from ones
    that ignore the field. Enforcement is now an explicit opt-in marker
    (``_enforces_delegation_admin_identity``); anything without it — including
    test doubles, duck types, and upstream-native qqbot/whatsapp buttons —
    falls back to typed /approve (is_admin_user). Fail-closed on detection
    errors either way.
    """

    def _gate(self, cls):
        from gateway.run_turn_runner import TurnRunner
        return TurnRunner._adapter_has_admin_identity_gate(cls)

    def test_plain_class_has_no_gate(self):
        class Bare:
            async def send_exec_approval(self, chat_id, admin_user_id=None):
                pass
        assert self._gate(Bare) is False

    def test_marker_class_has_gate(self):
        class Marked:
            _enforces_delegation_admin_identity = True
        assert self._gate(Marked) is True

    def test_no_send_exec_approval_is_fail_closed(self):
        class NoBtn:
            pass
        assert self._gate(NoBtn) is False

    def test_instance_and_class_both_accepted(self):
        class Marked:
            _enforces_delegation_admin_identity = True
        assert self._gate(Marked) is True
        assert self._gate(Marked()) is True

    def test_base_default_is_no_gate(self):
        from gateway.platforms.base import BasePlatformAdapter
        assert self._gate(BasePlatformAdapter) is False

    def test_qqbot_and_whatsapp_native_buttons_gated_out(self):
        # Upstream-native renderers never set the marker: they ignore
        # prompt.admin_user_id, so delegation must not send them buttons.
        from plugins.platforms.whatsapp_cloud.adapter import WhatsAppCloudAdapter
        assert self._gate(WhatsAppCloudAdapter) is False

    def test_delegation_adapters_keep_their_gate(self):
        from plugins.platforms.telegram.adapter import TelegramAdapter
        from plugins.platforms.slack.adapter import SlackAdapter
        from plugins.platforms.discord.adapter import DiscordAdapter
        from plugins.platforms.matrix.adapter import MatrixAdapter
        from plugins.platforms.teams.adapter import TeamsAdapter
        for cls in (TelegramAdapter, SlackAdapter,
                    DiscordAdapter, MatrixAdapter, TeamsAdapter):
            assert self._gate(cls) is True, cls.__name__
            assert cls.supports_delegation_admin_gate() is True, cls.__name__


class TestDelegatedAwaySelfApproveGate:
    """Adversarial-review finding (first-principles pass over the whole
    delegation feature): the admin redirect re-routes the *notification* but
    the agent thread keeps blocking on its LOCAL queue entry, and the
    delegation map is keyed by the admin's chat — so the local typed-/approve
    path used to let the regular user self-resolve the approval that was
    delegated away from them.  ``_handle_approve_command`` now gates on
    ``is_session_delegated_away``; these tests lock the gate AND its edges
    (redirect-failed fallback keeps self-approve; admins keep authority;
    /deny stays open)."""

    CFG = {"approvals": {"delegation": {"enabled": True, "admins": [
        {"platform": "feishu", "user_id": "admin1", "chat_id": "oc_admin"},
        {"platform": "telegram", "user_id": "o9admin", "chat_id": "o9admin"}]}}}

    def _reset(self):
        import gateway.approval_delegation as ad
        ad._delegation_config = None
        ad._delegation_map.clear()
        from approval import gate as mod
        # Upstream drops/renames these stores across releases (``_pending`` is gone
        # as of the queue rework) — clear whichever this revision still exposes.
        for _name in ("_gateway_queues", "_gateway_notify_cbs", "_session_approved",
                      "_permanent_approved", "_permanent_approved_by_home", "_pending"):
            _store = getattr(mod, _name, None)
            if _store is not None:
                _store.clear()

    def _isolated_home(self, tmp_path, monkeypatch):
        # i18n catalog and PM env scans read the home at call time; point both
        # the home and the runtime dir at the fixture so the real-home I/O
        # guard never fires (this repo lives under ~/.hermes/scratch).
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
        from agent import i18n
        i18n.reset_language_cache()

    # ── map-level ────────────────────────────────────────────────────────

    def test_is_session_delegated_away_hit_and_miss(self):
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, is_session_delegated_away)
            register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                session_key="sk_u", user_platform="weixin", user_chat_id="u1")
            assert is_session_delegated_away("sk_u") is True
            assert is_session_delegated_away("sk_other") is False
            assert is_session_delegated_away("") is False

    def test_is_session_delegated_away_expires(self):
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, is_session_delegated_away)
            import gateway.approval_delegation as ad
            register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                session_key="sk_u", user_platform="weixin", user_chat_id="u1")
            ad._delegation_map["feishu:oc_admin"]["sk_u"]["created_at"] = \
                time.monotonic() - ad._DELEGATION_TTL - 1
            assert is_session_delegated_away("sk_u") is False

    def test_is_session_delegated_away_stays_live_while_bound_pending_past_ttl(self):
        # Finding: is_session_delegated_away gated purely on the 600s TTL, but
        # approvals.timeout is operator-configurable (>600 opens a self-approve
        # window). A TTL-expired entry bound (request_id) to a STILL-pending
        # approval must keep the gate closed so the non-admin cannot self-approve.
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, is_session_delegated_away)
            import gateway.approval_delegation as ad
            from approval import gate as mod
            register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                session_key="sk_u", user_platform="weixin",
                                user_chat_id="u1", request_id="req-42")
            ad._delegation_map["feishu:oc_admin"]["sk_u"]["created_at"] = \
                time.monotonic() - ad._DELEGATION_TTL - 1
            unlock = threading.Event()
            class E:
                ended = None
                result = None
                data = {"command": "x", "request_id": "req-42"}
                authority = {}
            e = E(); e.event = unlock
            mod._gateway_queues["sk_u"] = [e]
            assert is_session_delegated_away("sk_u") is True
            # Once that approval settles, the aged entry stops gating.
            mod._gateway_queues.pop("sk_u", None)
            assert is_session_delegated_away("sk_u") is False

    def test_is_session_delegated_away_stale_entry_does_not_gate_new_approval(self):
        # A TTL-expired entry bound to req-OLD must NOT block self-approve of a
        # newer, unrelated approval (req-NEW) in the same session — else a stale
        # delegation would false-lock the user's own fresh approval.
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, is_session_delegated_away)
            import gateway.approval_delegation as ad
            from approval import gate as mod
            register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                session_key="sk_u", user_platform="weixin",
                                user_chat_id="u1", request_id="req-OLD")
            ad._delegation_map["feishu:oc_admin"]["sk_u"]["created_at"] = \
                time.monotonic() - ad._DELEGATION_TTL - 1
            unlock = threading.Event()
            class E:
                ended = None
                result = None
                data = {"command": "x", "request_id": "req-NEW"}
                authority = {}
            e = E(); e.event = unlock
            mod._gateway_queues["sk_u"] = [e]
            assert is_session_delegated_away("sk_u") is False

    def test_multi_pending_delegation_keeps_gate_closed_for_the_other_request(self):
        # Two approvals pending in one session: the delegation map keeps ONE entry
        # per (admin chat, session), so registering the second REPLACES the first.
        # Settling the newer one (or the entry ageing out with only it bound) must
        # not open the gate while the OLDER approval is still pending — it was
        # delegated away too, so the user must not be able to self-approve it.
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, is_session_delegated_away)
            import gateway.approval_delegation as ad
            from approval import gate as mod
            for rid in ("req-A", "req-B"):
                register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                    session_key="sk_u", user_platform="weixin",
                                    user_chat_id="u1", request_id=rid)
            assert ad._delegation_map["feishu:oc_admin"]["sk_u"]["request_ids"] == {
                "req-A", "req-B"}, "the replaced entry must carry both ids forward"
            ad._delegation_map["feishu:oc_admin"]["sk_u"]["created_at"] = \
                time.monotonic() - ad._DELEGATION_TTL - 1
            unlock = threading.Event()
            class E:
                ended = None
                result = None
                data = {"command": "x", "request_id": "req-A"}
                authority: dict = {}
                event = unlock
            mod._gateway_queues["sk_u"] = [E()]
            assert is_session_delegated_away("sk_u") is True   # A still pending
            mod._gateway_queues.pop("sk_u", None)
            assert is_session_delegated_away("sk_u") is False  # both settled

    def test_stale_lookup_does_not_prune_an_entry_whose_approval_is_pending(self):
        # Any message in the admin's chat runs resolve_delegation(), which used to
        # delete a TTL-expired entry unconditionally — re-opening the self-approve
        # gate while the delegated approval was still pending (approvals.timeout >
        # _DELEGATION_TTL). Expiry must not prune what is still bound to a live queue.
        self._reset()
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import (
                register_delegation, resolve_delegation, is_session_delegated_away)
            import gateway.approval_delegation as ad
            from approval import gate as mod
            register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                session_key="sk_u", user_platform="weixin",
                                user_chat_id="u1", request_id="req-42")
            ad._delegation_map["feishu:oc_admin"]["sk_u"]["created_at"] = \
                time.monotonic() - ad._DELEGATION_TTL - 1
            unlock = threading.Event()
            class E:
                ended = None
                result = None
                data = {"command": "x", "request_id": "req-42"}
                authority: dict = {}
                event = unlock
            mod._gateway_queues["sk_u"] = [E()]
            assert resolve_delegation("feishu", "oc_admin") is not None  # still answerable
            assert is_session_delegated_away("sk_u") is True
            mod._gateway_queues.pop("sk_u", None)
            assert is_session_delegated_away("sk_u") is False
            assert resolve_delegation("feishu", "oc_admin") is None       # now pruned
            assert not ad._delegation_map.get("feishu:oc_admin")

    # ── handler-level regression (the PoC itself) ────────────────────────

    SK = "agent:main:weixin:dm:o9user"

    def _runner_for(self, user_id):
        from gateway.config import GatewayConfig, Platform, PlatformConfig
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from gateway.run import GatewayRunner
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig(
            platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
        runner.adapters = {}
        runner._pending_approvals = {}
        runner._background_tasks = set()
        runner.session_store = MagicMock()
        runner._running_agents = {}
        source = SessionSource(platform=Platform.TELEGRAM, user_id=user_id,
                               chat_id="o9user", user_name="u", chat_type="dm")
        event = MessageEvent(text="/approve", source=source, message_id="m1")
        # Upstream's requester-authorization plumbing (_blocking_approval_or_stale →
        # answerable_request_ids → policy_for_runner_source) needs a fully built runner;
        # these tests target the delegation gate, so hand the handler the queued entry.
        runner._blocking_approval_or_stale = lambda *a, **k: (self.SK, None, ["req-test"])
        return runner, event

    def _queue(self):
        from approval import gate as mod
        unlock = threading.Event()
        class E:
            ended = None
            result = None
            reason = None
            text_deny_only = False
            card_deny_only = False
            data = {"command": "rm -rf /tmp/evil", "description": "dangerous", "request_id": "req-test"}
            authority: dict = {}  # upstream approval_actor reads e.authority (no requester → never refused)
        entry = E()
        entry.event = unlock  # resolve_gateway_approval sets .result then .event.set()
        mod._gateway_queues[self.SK] = [entry]
        return unlock, entry

    def test_user_cannot_self_approve_delegated_session(self, tmp_path, monkeypatch):
        self._reset()
        self._isolated_home(tmp_path, monkeypatch)
        import gateway.approval_delegation as ad
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                   session_key=self.SK, user_platform="weixin",
                                   user_chat_id="o9user")
            unlock, entry = self._queue()
            runner, event = self._runner_for("o9user")
            with patch.object(runner, "_session_key_for_source", return_value=self.SK):
                reply = asyncio.run(runner._handle_approve_command(event))
            assert unlock.is_set() is False, "delegated approval must NOT self-resolve"
            assert entry.result is None
            assert reply  # user gets a refusal, not silence

    def test_admin_participant_can_approve_in_user_chat(self, tmp_path, monkeypatch):
        # An admin who IS a participant of the delegated user's chat keeps
        # approve authority (the gate exempts is_admin_user senders).
        self._reset()
        self._isolated_home(tmp_path, monkeypatch)
        import gateway.approval_delegation as ad
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                   session_key=self.SK, user_platform="weixin",
                                   user_chat_id="o9user")
            unlock, _entry = self._queue()
            runner, event = self._runner_for("o9admin")  # weixin admin in user chat
            with patch.object(runner, "_session_key_for_source", return_value=self.SK):
                asyncio.run(runner._handle_approve_command(event))
            assert unlock.is_set() is True

    def test_redirect_failed_session_keeps_self_approve(self, tmp_path, monkeypatch):
        # Delegation enabled but this session has NO live entry (all admins
        # unreachable → fell back to the user): normal self-approve UX holds.
        self._reset()
        self._isolated_home(tmp_path, monkeypatch)
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            unlock, _entry = self._queue()
            runner, event = self._runner_for("o9user")
            with patch.object(runner, "_session_key_for_source", return_value=self.SK):
                asyncio.run(runner._handle_approve_command(event))
            assert unlock.is_set() is True, "fallback sessions must still self-approve"

    def test_user_can_still_deny_own_delegated_session(self, tmp_path, monkeypatch):
        # Refusing is always safe: the deny path must not gain the admin gate.
        self._reset()
        self._isolated_home(tmp_path, monkeypatch)
        import gateway.approval_delegation as ad
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="feishu", admin_chat_id="oc_admin",
                                   session_key=self.SK, user_platform="weixin",
                                   user_chat_id="o9user")
            _unlock, entry = self._queue()
            runner, event = self._runner_for("o9user")
            event.text = "/deny"
            with patch.object(runner, "_session_key_for_source", return_value=self.SK):
                asyncio.run(runner._handle_deny_command(event))
            assert entry.result == "deny"

    def test_self_approve_gate_fails_closed_when_check_errors(self, tmp_path, monkeypatch):
        """If the delegation state check raises while delegation is on, /approve is refused."""
        self._reset()
        self._isolated_home(tmp_path, monkeypatch)
        unlock, entry = self._queue()
        runner, event = self._runner_for("o9user")
        with patch("hermes_cli.config.load_config", return_value=self.CFG), \
             patch.object(runner, "_session_key_for_source", return_value=self.SK), \
             patch("gateway.approval_delegation.is_session_delegated_away",
                   side_effect=RuntimeError("state read failed")):
            reply = asyncio.run(runner._handle_approve_command(event))
        assert reply and ("admin" in reply.lower() or "管理员" in reply)
        assert entry.result is None and not entry.event.is_set()  # type: ignore


class TestDelegatedTypedResolution:
    """Adversarial-review fixes for typed admin answers:

    * resolution is bound to the delegation entry's recorded request ids —
      never FIFO over the session queue (an unrelated/fallback approval is not
      approvable by the admin);
    * several pending delegated sessions refuse ambiguous typed answers unless
      an id prefix selects one (never resolve the wrong user's request);
    * settling one bound request releases only that request, and the entry is
      removed once nothing bound is pending;
    * a configured delegation admin answers like an admin under the approval
      policy (approvers_only / slash floor / narrowed approvers).
    """

    ADMIN_CHAT = "admin_chat"
    ADMIN_ID = "admin1"
    CFG = {"approvals": {"delegation": {"enabled": True, "admins": [
        {"platform": "telegram", "user_id": "admin1", "chat_id": "admin_chat"}]}}}

    def setup_method(self):
        import gateway.approval_delegation as ad
        from approval import gate as mod
        ad.clear_all_delegations()
        ad._delegation_config = None
        mod._gateway_queues.clear()

    def teardown_method(self):
        import gateway.approval_delegation as ad
        from approval import gate as mod
        ad.clear_all_delegations()
        ad._delegation_config = None
        mod._gateway_queues.clear()

    def _isolated_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
        from agent import i18n
        i18n.reset_language_cache()

    def _entry(self, rid: str):
        import threading

        class E:
            ended = None
            result = None
            reason = None
            text_deny_only = False
            card_deny_only = False
            authority = {}

            def __init__(self):
                import threading
                self.data = {"command": "rm -rf /tmp/x", "description": "danger",
                             "request_id": rid}
                self.event = threading.Event()
                self.settle = None
                self.observers = []

        return E()

    def _queue(self, sk: str, *rids):
        from approval import gate as mod
        entries = [self._entry(r) for r in rids]
        mod._gateway_queues[sk] = entries
        return entries

    def _runner(self):
        from gateway.run import GatewayRunner
        runner = object.__new__(GatewayRunner)
        runner.adapters = {}
        return runner

    def _event(self, text: str):
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        source = SessionSource(platform=Platform.TELEGRAM, user_id=self.ADMIN_ID,
                               chat_id=self.ADMIN_CHAT, user_name="admin", chat_type="dm")
        return MessageEvent(text=text, source=source, message_id="m1")

    def _answer(self, runner, text: str):
        event = self._event(text)
        choice = "deny" if text.split()[0] == "/deny" else "approve"
        return asyncio.run(runner._try_handle_delegated_approval(event, choice))

    def test_typed_approve_resolves_only_the_bound_request(self, tmp_path, monkeypatch):
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        e1, e2 = self._queue("sk_u", "r1", "r2")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            res = self._answer(self._runner(), "/approve")
        assert res
        assert e1.result == "once" and e1.event.is_set()
        # r2 is pending in the same session but was never delegated to this admin.
        assert e2.result is None and not e2.event.is_set()

    def test_typed_approve_cannot_touch_an_unbound_pending_request(self, tmp_path, monkeypatch):
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        e2, = self._queue("sk_u", "r2")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            res = self._answer(self._runner(), "/approve")
        assert res is None  # falls through; nothing delegated is pending
        assert e2.result is None and not e2.event.is_set()
        assert not ad._delegation_map.get(f"telegram:{self.ADMIN_CHAT}")

    def test_multiple_delegated_sessions_refuse_ambiguous_typed_answer(self, tmp_path, monkeypatch):
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        a1, = self._queue("sk_a", "r_a")
        b1, = self._queue("sk_b", "r_b")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_a", user_platform="telegram",
                                   user_chat_id="u_a", request_id="r_a")
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_b", user_platform="telegram",
                                   user_chat_id="u_b", request_id="r_b")
            res = self._answer(self._runner(), "/approve")
            assert res and "Multiple delegated approvals" in res
            assert a1.result is None and not a1.event.is_set()
            assert b1.result is None and not b1.event.is_set()
            # An id prefix selects exactly one delegated session.
            res = self._answer(self._runner(), "/approve sk_b")
        assert b1.result == "once" and b1.event.is_set()
        assert a1.result is None and not a1.event.is_set()

    def test_deny_reason_and_all_preserved_for_bound_requests(self, tmp_path, monkeypatch):
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        e1, e2 = self._queue("sk_u", "r1", "r2")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r2")
            res = self._answer(self._runner(), "/deny all too risky")
        assert res
        assert e1.result == "deny" and e2.result == "deny"
        assert e1.reason == "too risky" and e2.reason == "too risky"

    def test_request_id_prefix_selects_the_newer_same_session_request(self, tmp_path, monkeypatch):
        """Two delegated requests in ONE session: naming the newer id resolves it, not the oldest."""
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        old, new = self._queue("sk_u", "rid-old-111", "rid-new-222")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            for rid in ("rid-old-111", "rid-new-222"):
                ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                       session_key="sk_u", user_platform="telegram",
                                       user_chat_id="u_chat", request_id=rid)
            res = self._answer(self._runner(), "/approve rid-new")
        assert res
        assert new.result == "once" and new.event.is_set()
        assert old.result is None and not old.event.is_set()

    def test_typed_approve_refuses_deny_only_text_prompt(self, tmp_path, monkeypatch):
        """A Deny-only delegated prompt keeps the shared text contract: nothing is approved."""
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        e1, = self._queue("sk_u", "r1")
        e1.text_deny_only = True
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            res = self._answer(self._runner(), "/approve")
        assert res and "deny" in res.lower()
        assert e1.result is None and not e1.event.is_set()

    def test_settle_releases_entry_and_timeout_schedules_admin_notice(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        import gateway.approval_delegation as ad
        self._isolated_home(tmp_path, monkeypatch)
        e1, = self._queue("sk_u", "r1")
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            assert ad.is_session_delegated_away("sk_u") is True
            scheduled = []

            class R:
                def _schedule(self, coro, msg):
                    scheduled.append(msg)
                    coro.close()  # don't run the notice coroutine in tests

            ad.register_delegation_settle(
                runner=R(), admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                session_key="sk_u", request_id="r1", admin_adapter=MagicMock(),
                card_message_id="card-1", command="rm -rf /tmp/x", description="danger")
            assert e1.settle is None  # the surface's own settle slot is left untouched
            assert e1.observers and callable(e1.observers[-1])
            e1.observers[-1]("timeout")
        assert len(scheduled) == 1 and "timeout notice" in scheduled[0]
        assert ad.is_session_delegated_away("sk_u") is False
        assert not ad._delegation_map.get(f"telegram:{self.ADMIN_CHAT}")

    def test_settle_registration_preserves_existing_hook_and_releases_stale_entry(self, tmp_path, monkeypatch):
        from unittest.mock import MagicMock
        import gateway.approval_delegation as ad
        from approval import gate as gate_mod
        self._isolated_home(tmp_path, monkeypatch)
        e1, = self._queue("sk_u", "r1")
        seen = []
        e1.settle = lambda reason: seen.append(reason)  # type: ignore  # a surface's own settle hook
        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                                   session_key="sk_u", user_platform="telegram",
                                   user_chat_id="u_chat", request_id="r1")
            assert ad.is_session_delegated_away("sk_u") is True

            class R:
                def _schedule(self, coro, msg):
                    coro.close()

            ad.register_delegation_settle(
                runner=R(), admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                session_key="sk_u", request_id="r1", admin_adapter=MagicMock())
            assert callable(e1.settle) and not seen  # not replaced, not called yet
            # If the approval already settled while the admin prompt was in flight, the
            # stale entry is released at once instead of holding the gate shut for the TTL.
            gate_mod._gateway_queues.pop("sk_u", None)
            ad.register_delegation_settle(
                runner=R(), admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                session_key="sk_u", request_id="r1", admin_adapter=MagicMock())
            assert ad.is_session_delegated_away("sk_u") is False

    def test_entries_are_scoped_to_the_owning_profile(self):
        import gateway.approval_delegation as ad
        self._queue("sk_u", "r1")
        ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                               session_key="sk_u", user_platform="telegram",
                               user_chat_id="u_chat", request_id="r1", profile="alpha")
        assert ad.pending_delegations_for_admin("telegram", self.ADMIN_CHAT, "beta") == []
        assert ad.resolve_delegation("telegram", self.ADMIN_CHAT, "beta") is None
        assert ad.resolve_delegation("telegram", self.ADMIN_CHAT, "alpha") is not None
        found = ad.pending_delegations_for_admin("telegram", self.ADMIN_CHAT, "alpha")
        assert len(found) == 1 and found[0][2] == ["r1"]
        # Releasing under the wrong profile must not touch the alpha entry.
        ad.release_delegation_request("telegram", self.ADMIN_CHAT, "sk_u", "r1", profile="beta")
        assert ad.resolve_delegation("telegram", self.ADMIN_CHAT, "alpha") is not None
        ad.release_delegation_request("telegram", self.ADMIN_CHAT, "sk_u", "r1", profile="alpha")
        assert ad.resolve_delegation("telegram", self.ADMIN_CHAT, "alpha") is None

    def test_release_keeps_entry_while_another_bound_request_is_pending(self):
        import gateway.approval_delegation as ad
        self._queue("sk_u", "r1", "r2")
        ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                               session_key="sk_u", user_platform="telegram",
                               user_chat_id="u_chat", request_id="r1")
        ad.register_delegation(admin_platform="telegram", admin_chat_id=self.ADMIN_CHAT,
                               session_key="sk_u", user_platform="telegram",
                               user_chat_id="u_chat", request_id="r2")
        ad.release_delegation_request("telegram", self.ADMIN_CHAT, "sk_u", "r1")
        entry = ad._delegation_map[f"telegram:{self.ADMIN_CHAT}"]["sk_u"]
        assert entry["request_ids"] == {"r2"}
        assert ad.is_session_delegated_away("sk_u") is True
        ad.release_delegation_request("telegram", self.ADMIN_CHAT, "sk_u", "r2")
        assert not ad._delegation_map.get(f"telegram:{self.ADMIN_CHAT}")
        assert ad.is_session_delegated_away("sk_u") is False

    def test_delegation_admin_is_an_allowed_answerer_under_hardened_policy(self):
        from approval import gate as mod
        from gateway.approval_actor import approval_refusal
        from approval.gate import add_gateway_approval_delegated_admin
        e = self._entry("r1")
        e.authority = {"requester_id": "u1", "requester_name": "U1", "chat_type": "dm",
                       "approvers": ["*"], "approvers_only": True}
        mod._gateway_queues["sk_a"] = [e]
        # Hardened: approvers_only + allow_admin_from excluding the delegation admin.
        extra = {"allow_admin_from": ["someone_else"]}
        assert approval_refusal("sk_a", "admin1", extra=extra, request_id="r1",
                                choice="approve") is not None
        assert add_gateway_approval_delegated_admin("sk_a", "r1", "admin1") is True
        assert approval_refusal("sk_a", "admin1", extra=extra, request_id="r1",
                                choice="approve") is None
        assert approval_refusal("sk_a", "random_user", extra=extra, request_id="r1",
                                choice="approve") is not None
        # Default "*" with an admin list (slash floor): delegation admin still allowed.
        e.authority = {"requester_id": "u1", "requester_name": "U1", "chat_type": "dm",
                       "approvers": ["*"]}
        assert add_gateway_approval_delegated_admin("sk_a", "r1", "admin1") is True
        assert approval_refusal("sk_a", "admin1", extra=extra, request_id="r1",
                                choice="approve") is None
        assert approval_refusal("sk_a", "random_user", extra=extra, request_id="r1",
                                choice="approve") is not None

class TestDelegatedTextPrompt:
    """The delegation text fallback reuses the shared renderer and names a selector."""

    CFG = {"approvals": {"delegation": {"enabled": True, "admins": [
        {"platform": "telegram", "user_id": "admin1", "chat_id": "admin-chat"}]}}}

    def test_admin_text_prompt_uses_shared_renderer_prefix_and_request_id(self, tmp_path, monkeypatch):
        import asyncio
        from types import SimpleNamespace
        from gateway.config import Platform
        from gateway.run_turn_runner import TurnRunner
        import gateway.approval_delegation as ad
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
        from agent import i18n
        i18n.reset_language_cache()
        ad._delegation_config = None
        ad._delegation_map.clear()
        sent = []

        class AdminAdapter:
            typed_command_prefix = "!"

            def pause_typing_for_chat(self, chat_id):
                pass

            async def send(self, chat_id, text, **kwargs):
                sent.append((chat_id, text, kwargs))
                return SimpleNamespace(success=True, message_id="m-admin")

        class UserAdapter:
            def pause_typing_for_chat(self, chat_id):
                pass

            async def send(self, chat_id, text, **kwargs):
                return SimpleNamespace(success=True)

        admin_adapter = AdminAdapter()

        async def exercise():
            ctx = SimpleNamespace(
                _status_adapter=UserAdapter(), _status_chat_id="user-chat",
                _status_thread_metadata=None, session_key="agent:main:telegram:dm:u1",
                source=SimpleNamespace(platform=Platform.TELEGRAM, user_id="u1", user_name="U1",
                                       chat_id="user-chat", profile=None),
                _loop_for_step=asyncio.get_running_loop(), stream_consumer_holder=[None])
            runner = SimpleNamespace(adapters={Platform.TELEGRAM: admin_adapter})
            with patch("hermes_cli.config.load_config", return_value=self.CFG):
                await asyncio.to_thread(
                    TurnRunner(runner, ctx)._approval_notify_sync,
                    {"command": "rm -rf /tmp/x", "description": "danger",
                     "request_id": "req-del-1234"})

        asyncio.run(exercise())
        assert len(sent) == 1
        chat_id, text, kwargs = sent[0]
        assert chat_id == "admin-chat"
        assert "!approve" in text          # the destination adapter's typed command prefix
        assert "req-del-1234" in text      # the selector for several waiting delegations
        assert kwargs.get("metadata", {}).get("is_approval_prompt") is True
        ad._delegation_config = None
        ad._delegation_map.clear()

class TestDelegationSelfBypass:
    """Delegation must not be vacated by the requester switching approvals off."""

    CFG = {"approvals": {"delegation": {"enabled": True, "admins": [
        {"platform": "telegram", "user_id": "admin1", "chat_id": "admin-chat"}]}}}

    def test_non_admin_cannot_disable_approvals_or_enable_yolo(self, tmp_path, monkeypatch):
        import asyncio
        import gateway.run as gateway_run
        from gateway.config import Platform
        from gateway.platforms.event import MessageEvent
        from gateway.session import SessionSource
        from approval.gate import is_session_yolo_enabled
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "runtime"))
        from agent import i18n
        i18n.reset_language_cache()

        runner = object.__new__(gateway_run.GatewayRunner)
        runner.session_store = None
        runner.config = None

        def ev(text, uid):
            src = SessionSource(platform=Platform.TELEGRAM, user_id=uid,
                                chat_id="chat-" + uid, user_name="n", chat_type="dm")
            return MessageEvent(text=text, source=src)

        with patch("hermes_cli.config.load_config", return_value=self.CFG):
            from gateway.approval_delegation import delegation_bypass_refusal
            # Non-admin requester refused; configured delegation admin allowed.
            assert delegation_bypass_refusal(ev("/yolo", "regular").source) is not None
            assert delegation_bypass_refusal(ev("/yolo", "admin1").source) is None

            out = asyncio.run(runner._handle_approvals_command(ev("/approvals off", "regular")))
            assert out and ("delegation" in out.lower() or "委托" in out)
            out = asyncio.run(runner._handle_approvals_command(ev("/approvals smart", "regular")))
            assert out and ("delegation" in out.lower() or "委托" in out)

            out = asyncio.run(runner._handle_yolo_command(ev("/yolo", "regular")))
            assert out and ("delegation" in str(out).lower() or "委托" in str(out))
            assert is_session_yolo_enabled(runner._session_key_for_source(ev("/yolo", "regular").source)) is False
