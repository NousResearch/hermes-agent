"""``resolve-profile`` keeps answering when a running gateway holds the previous release's modules.

A gateway imports ``gateway.control_resolve`` at startup and the discovery helpers lazily; after
``hermes update`` a module it already holds stays the previous release's while the next lazy import
reads the new tree. Each pairing puts the previous release's module in ``sys.modules`` (its names as
on 0eede3c076; for discovery also its signatures and its always-narrowing lock check), drives the real
control-socket dispatcher, and expects the answer and the lock mode a current gateway gives.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import stat
import sys
import types

import pytest

from gateway import control_resolve
from gateway.control_socket import GatewayControlServer
import hermes_cli
from hermes_cli import gateway_lock_repair
from hermes_cli import gateway_runtime_discovery as discovery
from hermes_cli import gateway_runtime_replace as replacement
from hermes_cli import gateway_service_owner as owner
from tests.gateway.test_control_resolve import _descriptor

pytestmark = pytest.mark.platforms("linux", "macos")

# Module-scope names of the previous release (0eede3c076).
PREVIOUS_OWNER = (
    "pinned_home", "_resolve", "service_home_for_unit", "definition_belongs_to_home", "unit_belongs_to_caller",
    "foreign_systemd_unit_home", "_ServiceOperation", "_operation", "service_operation",
    "separate_service_operations", "_system_unit_account", "note_adopted_system_home", "note_system_unit_home",
    "adopted_foreign_service_account", "foreign_service_home_account", "reads_local_config_only",
    "watchdog_setting", "timeout_config", "api_server_config", "refuse_foreign_systemd_unit",
    "refuse_foreign_launchd_plist", "service_definition_homes", "service_definition_launchers",
    "temp_home_in_service_definition", "refuse_service_write", "refuse_temp_home_service_write")
PREVIOUS_DISCOVERY = (
    "DiscoveryError", "_may_have_access_acl", "home_mode_unsafe", "_private_node", "_open_mode", "socket_peer_uid",
    "connect_private", "resolve_private_socket_path", "_pointer_socket_path", "query_identify",
    "_identify_response")
PREVIOUS_REPLACEMENT = (
    "REFUSAL_DETAIL", "_install_root", "_identify", "_same", "_within_install", "_verified_owner",
    "_write_planned_stop", "_wait_gone", "sessions_only_owner_replaceable", "retire_sessions_only_owner",
    "replace_incompatible_owner")


def _previous(monkeypatch, current: types.ModuleType, names, **behaviour) -> None:
    legacy = types.ModuleType(current.__name__)
    for name in names:
        if hasattr(current, name):  # a private helper this release renamed is simply absent
            setattr(legacy, name, getattr(current, name))
    for name, value in behaviour.items():
        setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, current.__name__, legacy)
    monkeypatch.setattr(hermes_cli, current.__name__.rsplit(".", 1)[1], legacy)


def _previous_owner(monkeypatch):
    _previous(monkeypatch, owner, PREVIOUS_OWNER)


def _previous_discovery(monkeypatch):
    # The previous release's lock check took no decision and always narrowed a same-owner lock.
    _previous(monkeypatch, discovery, PREVIOUS_DISCOVERY,
              _private_lock=lambda lock: discovery._private_lock(lock, repair=True),
              missing_owner_state=lambda home: discovery.missing_owner_state(home, repair=True))


def _previous_handler(monkeypatch):
    # The previous release's handler made the same two runtime calls without holding a decision.
    @contextmanager
    def holds_nothing(_home):
        yield None
    monkeypatch.setattr(gateway_lock_repair, "lock_decision", holds_nothing)


def _previous_replacement(monkeypatch):
    # ``hermes gateway run`` imports this one as it starts, and ``gateway_runtime`` only for its first request.
    _previous(monkeypatch, replacement, PREVIOUS_REPLACEMENT)
    monkeypatch.delitem(sys.modules, "hermes_cli.gateway_runtime")
    monkeypatch.delattr(hermes_cli, "gateway_runtime")


PAIRINGS = {
    "current": [],
    "previous-owner": [_previous_handler, _previous_owner],
    "previous-discovery": [_previous_handler, _previous_discovery],
    "previous-handler": [_previous_handler],
    "previous-replacement": [_previous_handler, _previous_replacement],
}


@pytest.mark.parametrize("shape", ["overlay", "own-lock"])
@pytest.mark.parametrize("judged", ["own", "adopted-foreign", "unconfirmed"])
@pytest.mark.parametrize("pairing", list(PAIRINGS))
def test_resolve_profile_with_previous_release_modules_cached(tmp_path, monkeypatch, pairing, judged, shape):
    """*shape*: the profile asked about is an overlay linking to another profile's upgraded (0644) lock,
    or holds its own upgraded lock with no gateway serving it."""
    root = (tmp_path / "r" / ".hermes").resolve()
    child = root / "profiles" / "work"
    child.mkdir(parents=True, mode=0o700)
    (root / "config.yaml").write_text("model: {default: m}\n", encoding="utf-8")
    asked = root / "profiles" / "overlay"
    asked.mkdir(mode=0o700)
    lock = child / "gateway.lock" if shape == "overlay" else asked / "gateway.lock"
    lock.touch()
    lock.chmod(0o644)  # an upgraded lock
    if shape == "overlay":
        (asked / "gateway.lock").symlink_to(lock)
    for previous in PAIRINGS[pairing]:
        previous(monkeypatch)
    server = GatewayControlServer(root)
    server.resolve_handler = control_resolve.resolve_profile_handler(lambda: _descriptor(root))
    cached_owner = sys.modules["hermes_cli.gateway_service_owner"]

    with cached_owner.service_operation():
        operation = owner._operation.get()
        assert operation is not None
        records = operation.unit_homes
        if judged == "adopted-foreign":
            records[str(asked)] = ("svc", str(asked))
        if judged == "unconfirmed":  # judged this process's, then its link moved
            records[str(asked)] = (None, str(root / "moved"))
        answer = json.loads(server.handle_request_line(json.dumps(
            {"protocol": 1, "id": 1, "verb": "resolve-profile", "params": {"home": str(asked)}}).encode(), None))

    assert answer["ok"], answer
    assert stat.S_IMODE(lock.stat().st_mode) == (0o600 if judged == "own" else 0o644)


def test_a_reloaded_discovery_module_keeps_the_held_decision(tmp_path):
    """The held decision lives in a module no reload of discovery or runtime replaces."""
    import importlib

    from hermes_cli import gateway_runtime as runtime

    with owner.service_operation():
        operation = owner._operation.get()
        assert operation is not None
        operation.unit_homes["/srv/account/.hermes"] = ("svc", "/srv/account/.hermes")
        with gateway_lock_repair.lock_decision(tmp_path) as repair:
            operation.unit_homes.clear()  # recomputed now, any home would repair: only the held decision denies
            importlib.reload(discovery)
            importlib.reload(runtime)
            assert (repair, gateway_lock_repair.decided(tmp_path / "elsewhere", None)) == (False, False)
        assert gateway_lock_repair.decided(tmp_path / "elsewhere", None)  # released with the request


@pytest.mark.parametrize("adopted", [{}, {"/srv/account/.hermes": "svc"}], ids=["nothing-adopted", "adopted-foreign"])
def test_an_operation_opened_by_the_previous_release_still_decides(tmp_path, monkeypatch, adopted):
    """A command running the previous release's ``gateway_service_owner`` records adopted homes'
    accounts in ``foreign_homes`` (resolved home -> account): one there still means no repair, and
    nothing raises on its operation's shape."""
    from contextvars import ContextVar

    operation = ContextVar("gateway_service_operation", default=None)
    operation.set(types.SimpleNamespace(foreign_homes={Path(k): v for k, v in adopted.items()}))
    _previous(monkeypatch, owner, (), _operation=operation,  # 0eede3c076's lookup, verbatim
              foreign_service_home_account=lambda home: (
                  operation.get().foreign_homes.get(Path(home).resolve()) if operation.get() else None))

    assert gateway_lock_repair.may_repair_lock(tmp_path) == (not adopted)
