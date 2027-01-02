"""Tests for config-driven platform access policies at the gateway layer.

Background (#34515): WhatsApp (and the Weixin and QQ Bot plugins) expose a
documented config-driven access surface (``dm_policy`` / ``group_policy`` /
``allow_from`` / ``group_allow_from`` in ``PlatformConfig.extra``) and enforce
it at intake —
a message is dropped inside the adapter and never reaches the gateway unless it
already passed that policy.

The gateway's env-based allowlist check (``_is_user_authorized``) runs *after*
the adapter. Adapters that own their access policy declare
``enforces_own_access_policy`` (a ``BasePlatformAdapter`` property, default
``False``) so the gateway can honor a config-only ``dm_policy: allowlist`` /
``allow_from`` (which the adapter already enforced) instead of double-denying it
when no ``PLATFORM_ALLOWED_USERS`` env var is set.

Crucially, the flag is NOT a blanket "already authorized" pass. These adapters
default ``dm_policy`` / ``group_policy`` to ``"open"``, which forwards *every*
sender, so the gateway trusts the adapter only when its effective policy for the
chat type is an actual ``"allowlist"`` restriction. Trusting ``"open"`` here
admitted the whole external network with no operator-configured allowlist — the
fail-open SECURITY.md §2.6 forbids for network-exposed adapters ("an allowlist
is required for every enabled network-exposed adapter ... code paths that fail
open when no allowlist is configured are code bugs"). Open access requires an
explicit ``{PLATFORM}_ALLOW_ALL_USERS`` / ``GATEWAY_ALLOW_ALL_USERS`` opt-in.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionSource


# Platforms whose adapters own their access policy at intake.
_OWN_POLICY_PLATFORMS = [
    Platform.WHATSAPP,
]


def _clear_auth_env(monkeypatch) -> None:
    for key in (
        "WHATSAPP_ALLOWED_USERS",
        "TELEGRAM_ALLOWED_USERS",
        "GATEWAY_ALLOWED_USERS",
        "GATEWAY_ALLOW_ALL_USERS",
        "WHATSAPP_ALLOW_ALL_USERS",
    ):
        monkeypatch.delenv(key, raising=False)


def _make_runner(platform: Platform, config: GatewayConfig, *, enforces: bool):
    """Build a bare GatewayRunner with one adapter for *platform*.

    ``enforces`` controls whether the adapter declares
    ``enforces_own_access_policy`` — i.e. whether it owns its access gate.
    """
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = config
    adapter = SimpleNamespace(send=AsyncMock(), enforces_own_access_policy=enforces)
    runner.adapters = {platform: adapter}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    runner.pairing_store._is_rate_limited.return_value = False
    return runner, adapter


def _source(platform: Platform, *, chat_type: str = "dm") -> SessionSource:
    return SessionSource(
        platform=platform,
        user_id="some-user",
        chat_id="some-chat",
        user_name="tester",
        chat_type=chat_type,
    )


# ---------------------------------------------------------------------------
# Layer 1: the base-class contract and per-adapter overrides
# ---------------------------------------------------------------------------


def test_base_adapter_defaults_to_not_owning_access_policy():
    """Adapters that don't override the property delegate to the gateway."""
    from gateway.platforms.base import BasePlatformAdapter

    # The default lives on the base property descriptor.
    assert BasePlatformAdapter.enforces_own_access_policy.fget(object()) is False


@pytest.mark.parametrize(
    "module_path, class_name",
    [
        ("plugins.platforms.whatsapp.adapter", "WhatsAppAdapter"),
    ],
)
def test_own_policy_adapters_declare_the_flag(module_path, class_name):
    """The config-policy adapters override the flag to True."""
    import importlib

    module = importlib.import_module(module_path)
    adapter_cls = getattr(module, class_name)
    # Property is overridden on the subclass and returns True regardless of
    # instance state (it reflects a static capability, not runtime config).
    value = adapter_cls.enforces_own_access_policy.fget(object.__new__(adapter_cls))
    assert value is True


# ---------------------------------------------------------------------------
# Layer 2: gateway trusts the adapter-enforced flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_allowlist_authorized_without_env_allowlist(monkeypatch, platform):
    """A config-only ``dm_policy: allowlist`` is trusted without an env allowlist.

    The adapter only forwards an allowlisted sender under ``allowlist`` policy,
    so a message reaching the gateway *was* authorized for this specific sender.
    The gateway must honor that instead of double-denying (the #34515 case).
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "allowlist"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_stored_route_cannot_reuse_prior_adapter_authorization(monkeypatch, platform):
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={
            platform: PlatformConfig(
                enabled=True,
                extra={"dm_policy": "allowlist"},
            )
        }
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(
        _source(platform),
        allow_adapter_delegation=False,
    ) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_dm_authorized_with_gateway_allow_all(monkeypatch, platform):
    """Explicit ``GATEWAY_ALLOW_ALL_USERS`` unlocks ``dm_policy: open``."""
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_dm_not_authorized_without_allowlist(monkeypatch, platform):
    """``dm_policy: open`` forwards everyone → NOT authorization (SECURITY.md §2.6).

    With no env allowlist and no per-platform allow-all flag, an own-policy
    adapter running ``open`` (the default) must NOT fail open: the gateway falls
    through to default-deny so the whole external network can't reach the agent.
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform)) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_default_open_dm_is_fail_closed(monkeypatch, platform):
    """The adapters' *default* ``open`` policy (no config at all) fails closed.

    Operators who enable an own-policy adapter with only credentials get
    ``dm_policy = "open"`` resolved on the live adapter. Simulate that resolved
    state (empty config.extra, adapter ``_dm_policy = "open"``) and confirm the
    gateway denies — the do-nothing default must not be open to the world.
    """
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, extra={})})
    runner, adapter = _make_runner(platform, config, enforces=True)
    adapter._dm_policy = "open"  # as the live adapter resolves the default

    assert runner._is_user_authorized(_source(platform)) is False


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_allowlist_authorized_for_group_chat(monkeypatch, platform):
    """A config-only ``group_policy: allowlist`` is trusted for group traffic."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"group_policy": "allowlist"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform, chat_type="group")) is True


@pytest.mark.parametrize("platform", _OWN_POLICY_PLATFORMS)
def test_own_policy_open_group_not_authorized_without_allowlist(monkeypatch, platform):
    """``group_policy: open`` is the same fail-open class as DM open → deny."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, extra={"group_policy": "open"})}
    )
    runner, _adapter = _make_runner(platform, config, enforces=True)

    assert runner._is_user_authorized(_source(platform, chat_type="group")) is False


@pytest.mark.parametrize(
    "module_path, class_name, dm_helper",
    [
        ("plugins.platforms.whatsapp.adapter", "WhatsAppAdapter", "_is_dm_allowed"),
    ],
)
def test_pairing_dm_policy_strict_intake_auth_denies_unknown(
    monkeypatch, module_path, class_name, dm_helper,
):
    """Default ``dm_policy: pairing`` must not admit senders via strict auth."""
    _clear_auth_env(monkeypatch)
    import importlib

    from gateway.config import PlatformConfig

    module = importlib.import_module(module_path)
    adapter_cls = getattr(module, class_name)
    adapter = adapter_cls(PlatformConfig(enabled=True, extra={"dm_policy": "pairing"}))
    assert getattr(adapter, dm_helper)("unknown-user") is False


# ---------------------------------------------------------------------------
# Layer 2b: `dm_policy: pairing` is NOT blanket-trusted
# ---------------------------------------------------------------------------
#
# Regression: Weixin documents ``dm_policy: pairing`` and declares
# ``enforces_own_access_policy=True``, but its intake helper only special-cases
# ``disabled`` / ``allowlist`` — ``pairing`` falls through and forwards the DM so
# the gateway can run its pairing handshake. With no env allowlist, the
# adapter-trust shortcut above then authorized *every* unpaired sender, silently
# degrading pairing mode to open access. The shortcut must skip pairing-mode DMs
# so an unpaired sender falls through to default-deny (and gets a pairing code).


# ---------------------------------------------------------------------------
# Layer 3: unauthorized-DM behavior reads config dm_policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dm_policy, expected",
    [
        ("allowlist", "ignore"),
        ("disabled", "ignore"),
        ("pairing", "pair"),
    ],
)
def test_unauthorized_dm_behavior_follows_config_dm_policy(monkeypatch, dm_policy, expected):
    """A restrictive dm_policy drops unauthorized DMs; pairing opts back in."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={Platform.WHATSAPP: PlatformConfig(enabled=True, extra={"dm_policy": dm_policy})}
    )
    runner, _adapter = _make_runner(Platform.WHATSAPP, config, enforces=True)

    assert runner._get_unauthorized_dm_behavior(Platform.WHATSAPP) == expected


def test_unauthorized_dm_behavior_open_policy_keeps_default(monkeypatch):
    """``dm_policy: open`` is not restrictive → falls through to the default."""
    _clear_auth_env(monkeypatch)
    config = GatewayConfig(
        platforms={Platform.WHATSAPP: PlatformConfig(enabled=True, extra={"dm_policy": "open"})}
    )
    runner, _adapter = _make_runner(Platform.WHATSAPP, config, enforces=True)

    # No allowlist + no restrictive policy → open-gateway pairing default.
    assert runner._get_unauthorized_dm_behavior(Platform.WHATSAPP) == "pair"


_G1, _G2 = "1111@g.us", "2222@g.us"


def _whatsapp_runner(monkeypatch, tmp_path, extra, cls=None):
    """A real gateway with a real adapter, asked the way durable admission asks: no adapter delegation."""
    from gateway.run import GatewayRunner
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    _clear_auth_env(monkeypatch)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = (cls or WhatsAppAdapter)(PlatformConfig(enabled=True, extra=extra))
    runner.adapters = {Platform.WHATSAPP: adapter}

    def admits(chat_id, user_id, chat_type="group", bot=adapter, is_bot=False):
        source = bot.build_source(chat_id=chat_id, chat_type=chat_type, user_id=user_id, is_bot=is_bot)
        return runner._is_user_authorized(source, allow_adapter_delegation=False)

    return runner, adapter, admits


def test_durable_admission_honours_listed_groups(monkeypatch, tmp_path):
    """A group in ``group_allow_from`` was let in by the adapter, then refused because its ID was compared
    with the sender's (#153044)."""
    _runner, adapter, admits = _whatsapp_runner(
        monkeypatch, tmp_path, {"group_policy": "allowlist", "group_allow_from": [_G1]})
    assert admits(_G1, "alice")
    assert not admits(_G2, "alice")
    assert not admits("alice", "alice", "dm")
    assert not admits(_G1, "alice", is_bot=True)
    # A list of people in this group admits them even while it is open; nobody else comes along.
    adapter._group_policy, adapter._groups = "open", {_G1: {"allow_from": ["bob"]}, _G2: {"allow_from": ["*"]}}
    assert admits(_G1, "bob")
    assert not admits(_G1, "alice")
    assert not admits(_G2, "bob")
    # A user allowlist still decides who may write in a listed group.
    adapter._group_policy, adapter._groups = "allowlist", {}
    for key in ("allow_from", "allowed_users"):  # in config.yaml ...
        adapter.config.extra[key] = ["carol"]
        assert admits(_G1, "carol")
        assert not admits(_G1, "alice")
        del adapter.config.extra[key]
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "carol")  # ... or in .env
    assert admits(_G1, "carol")
    assert not admits(_G1, "alice")


@pytest.mark.parametrize("key", ["allow_from", "allowFrom", "allowed_users", "env"])
def test_an_emptied_user_list_does_not_open_a_listed_group(monkeypatch, tmp_path, key):
    """Revoking the last person must not read as "no list was ever set", neither now nor after a restart."""
    from gateway.pairing import PairingStore
    from hermes_cli.config import load_env, save_env_value
    extra = {"group_policy": "allowlist", "group_allow_from": [_G1]}
    if key != "env":
        _runner, _adapter, admits = _whatsapp_runner(monkeypatch, tmp_path, {**extra, key: []})
        assert not admits(_G1, "15551234567")
        return
    _runner, adapter, admits = _whatsapp_runner(monkeypatch, tmp_path, extra)
    save_env_value("WHATSAPP_ALLOWED_USERS", "15551234567")
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    adapter._allow_from = {"15551234567"}  # the snapshot of a start with this list
    assert admits(_G1, "15551234567")
    store = PairingStore()
    store._approve_user("whatsapp", "15551234567", "")
    assert store.revoke("whatsapp", "15551234567")
    for _ in ("running", "restarted"):
        monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", load_env()["WHATSAPP_ALLOWED_USERS"])
        assert not admits(_G1, "15551234567")
        assert not admits(_G1, "15557654321")
        _runner, _adapter, admits = _whatsapp_runner(monkeypatch, tmp_path, extra)


def test_person_listed_for_one_group_is_admitted_only_there_and_only_by_that_bot(monkeypatch, tmp_path):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter

    class PerChatRules(WhatsAppAdapter):  # as Feishu's ``group_rules``
        def group_access_grant(self, source):
            return "sender" if (source.chat_id, source.user_id) == (_G1, "bob") else None

    runner, _adapter, admits = _whatsapp_runner(monkeypatch, tmp_path, {}, PerChatRules)
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "carol")
    assert admits(_G1, "bob")
    assert not admits(_G1, "alice")
    assert not admits(_G2, "bob")
    assert not admits(_G1, "bob", "dm")
    other = WhatsAppAdapter(PlatformConfig(enabled=True, extra={}))
    runner._profile_adapters = {"work": {Platform.WHATSAPP: other}}
    assert not admits(_G1, "bob", bot=other)
