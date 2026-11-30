"""The migration needs a secret store that keeps the profile's secrets in ``.env``.

It writes the old launcher's sign-in keys (passwords, session tokens, OIDC client secrets) into ``.env``
through a private staged copy renamed over the file, and its backups, rollback and ``--restore`` cover
that file only. Under a store that keeps secrets off disk those keys would land in the local file the
store never reads, and a rollback could not undo a store write, so the apply refuses (exit 3) before any
change, as it does for a non-file config backend, and the host's write refuses on its own.
"""

from __future__ import annotations

import pytest

import hermes_secret_routing as routing
from hermes_cli import gateway_migrate_backends_apply as engine
from tests.conformance.secrets.reference_view import MemoryViewProvider
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost, _args, _config_files, _nothing_applied


@pytest.fixture
def memview(home, monkeypatch):
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    yield provider
    routing.reset_for_tests()


def test_a_secret_store_off_disk_is_refused_before_any_change(home, memview, capsys):
    host = FakeHost(home)
    before = _config_files(home)

    code = engine.cmd_apply(host, _args())

    out = capsys.readouterr().out
    assert code == engine.EXIT_BLOCKED, out
    _nothing_applied(host, home, before)
    assert "HERMES_SECRET_STORE=memview" in out, out
    assert memview.writes == []


@pytest.mark.parametrize("as_json", [False, True])
def test_detach_refuses_a_secret_store_off_disk_before_spawning(home, memview, capsys, as_json):
    host = FakeHost(home)
    before = _config_files(home)

    code = engine.cmd_apply(host, _args(detach=True, json=as_json))

    out = capsys.readouterr().out
    assert host.spawned == [] and host.calls == [], out
    assert code == engine.EXIT_BLOCKED, out
    assert "HERMES_SECRET_STORE=memview" in out and _config_files(home) == before
    assert not engine.manifest_path(home).exists()


def test_the_hosts_staged_env_write_never_puts_a_credential_in_the_local_file(home, memview):
    """The apply's write: a private copy checked against the backup, renamed over ``.env``."""
    import hashlib
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    before = (home / ".env").read_bytes()
    expect = hashlib.sha256(before).hexdigest()
    refused = False
    try:
        SystemHost(home).set_env({"HERMES_DASHBOARD_BASIC_AUTH_PASSWORD": "signin-marker"}, expect=expect)
    except routing.SecretStoreUnavailable:
        refused = True
    assert b"signin-marker" not in (home / ".env").read_bytes()
    assert refused and (home / ".env").read_bytes() == before
    assert not list(home.glob("env.*.migrate"))
    assert memview.writes == []


def test_the_local_store_still_migrates(home, capsys):
    """Control: with the local store the refusal is absent from the plan."""
    assert engine._non_file_config_backend() is None
