import json
import zipfile

import pytest

from .helpers import (
    _fresh_telegram,
    _import,
    _interrupt_publication,
    _ordered_config_backup,
    _run,
    _tree,
    _undo_point,
)


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("stop", ["config.yaml", ".env"])
def test_interrupted_profile_transfer_undo(homes, monkeypatch, retry, stop):
    src, dst, tmp = homes
    (dst / "state.db").unlink()  # SQLite backup changes the file header even with identical rows.
    before = _tree(dst)
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    profile = dst / "profiles/new"
    with monkeypatch.context() as m:
        _interrupt_publication(m, profile / stop)
        with pytest.raises(KeyboardInterrupt):
            _run(m, dst, archive, keep_host=True, messaging_off=True)
    undo = _undo_point(dst)
    published = (profile / ".env").exists()
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert _tree(dst) == before
    assert not published


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError, None])
def test_gateway_restart_never_sees_unprotected_transfer(homes, monkeypatch, error):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    archive = _ordered_config_backup(monkeypatch, src, tmp, ".env", b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    states = []

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            bot = _fresh_telegram(dst, tmp) if b"dummy-token" in (dst / ".env").read_bytes() else None
            states.append((slot, bot))

    monkeypatch.setattr(policy, "_s6_slot", lambda home: "gateway-default")
    monkeypatch.setattr(service_manager, "S6ServiceManager", Manager)
    monkeypatch.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    monkeypatch.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    if error:
        _interrupt_publication(monkeypatch, dst / "config.yaml", error)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            _run(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
    else:
        assert _run(monkeypatch, dst, archive, keep_host=True, messaging_off=True) == (1 if error else None)
    assert states == [("gateway-default", None if error else (False, "dummy-token"))]


@pytest.mark.parametrize("retry", [False, True])
def test_failed_config_withholds_legacy_and_undo_removes_new_profile(homes, monkeypatch, retry):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    src, dst, tmp = homes
    profile = dst / "profiles/new"
    archive = _ordered_config_backup(monkeypatch, src, tmp, "profiles/new/.env",
                                     b"TELEGRAM_BOT_TOKEN=dummy-token\n", "{}", False)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("profiles/new/gateway.json", json.dumps({
            "platforms": {"telegram": {"enabled": True, "token": "legacy-token"}},
        }))
    states = []
    replace = policy.atomic_replace

    def fail_config(source, target, *args, **kwargs):
        if target == profile / "config.yaml":
            raise OSError("config failure")
        return replace(source, target, *args, **kwargs)

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            states.append(_fresh_telegram(profile, tmp))

    with monkeypatch.context() as m:
        m.setattr(policy, "atomic_replace", fail_config)
        m.setattr(policy, "_s6_slot", lambda home: "gateway-default")
        m.setattr(service_manager, "S6ServiceManager", Manager)
        m.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
        m.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
        assert _run(m, dst, archive, keep_host=True, messaging_off=True) == 1
    leaked = [name for name in (".env", "gateway.json") if (profile / name).exists()]
    undo = _undo_point(dst)
    if retry:
        _import(monkeypatch, dst, archive, keep_host=True, messaging_off=True)
        assert _fresh_telegram(profile, tmp) == (False, "dummy-token")
    _import(monkeypatch, dst, undo, keep_host=True)
    assert (states, leaked, profile.exists()) == ([(False, "")], [], False)
