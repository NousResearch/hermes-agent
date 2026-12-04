"""A move in a home with a second profile can be rolled back and restored.

The gateway's first start settles ``gateway.multiplex_profiles`` and writes ``true`` into the default
profile's config.yaml (``gateway_multiplex_mode.persist_resolved_default``), after the move recorded how it
left that file. The move's own run recognizes that write, right after the gateway it started is verified
or at the start of its automatic rollback, and records the file's new digest in the manifest. Rollback and
``--restore`` then put the backup back. Later they accept only the digests recorded there: a change made
after the run, including the same key set by the operator, is the user's and is kept.
"""
import hashlib
import os
from pathlib import Path

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli.gateway_migrate import _write_multiplex_flag

from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost, _args


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "hermes-home"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    monkeypatch.setattr(engine, "VERIFY_SECONDS", 0.0)
    monkeypatch.setattr(engine, "ROLLBACK_VERIFY_SECONDS", 0.0)
    monkeypatch.setattr(engine, "RESTART_HANDOFF_SECONDS", 0.0)
    (h / "config.yaml").write_text("model:\n  default: fake-model\n", encoding="utf-8")
    (h / ".env").write_text("OPENAI_API_KEY=***\n", encoding="utf-8")
    os.chmod(h / ".env", 0o600)
    return h


class MultiplexHost(FakeHost):
    """The gateway's boot writes ``gateway.multiplex_profiles: true`` the way the real gateway does."""

    def gateway_verb(self, verb):
        super().gateway_verb(verb)
        if verb in ("start", "restart"):
            _write_multiplex_flag(Path(self.home), True)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_finished_move_is_restored_after_the_gateways_own_write(home):
    host = MultiplexHost(home)
    before = (home / "config.yaml").read_bytes()
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    assert "multiplex_profiles: true" in (home / "config.yaml").read_text()
    m = engine.read_manifest(home)
    assert m["gateway_config_write"] == _digest(home / "config.yaml")
    assert m["files_after_apply"]["config.yaml"] != m["gateway_config_write"]  # the move's own digest is kept

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_OK
    assert (home / "config.yaml").read_bytes() == before
    assert host.old["active"]


def test_a_failed_verify_rolls_back_after_the_gateways_own_write(home):
    host = MultiplexHost(home)
    host.gateway_lies = True
    before = (home / "config.yaml").read_bytes()

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK
    assert (home / "config.yaml").read_bytes() == before
    assert host.old["active"]


@pytest.mark.parametrize("mode", ["restore", "rollback"])
def test_a_move_that_wrote_identical_config_bytes_still_undoes_the_gateways_write(home, mode):
    """config.yaml already holds the ``webapp.*`` values the move writes, so its write publishes the same
    bytes and its recorded digest equals the backup's; the gateway it starts then adds its key."""
    FakeHost(home).set_config({"webapp.enabled": True, "webapp.host": "0.0.0.0", "webapp.port": 9119},
                              expect=_digest(home / "config.yaml"))
    before = (home / "config.yaml").read_bytes()
    host = MultiplexHost(home)
    host.gateway_lies = mode == "rollback"
    code = engine.cmd_apply(host, _args())
    m = engine.read_manifest(home)
    assert m["files_after_apply"]["config.yaml"] == hashlib.sha256(before).hexdigest()  # the move's bytes
    if mode == "restore":
        assert code == engine.EXIT_OK
        assert m["gateway_config_write"] == _digest(home / "config.yaml")
        code = engine.cmd_restore(host, _args(apply=False, restore=True))
    assert code == (engine.EXIT_OK if mode == "restore" else engine.EXIT_ROLLED_BACK)
    assert (home / "config.yaml").read_bytes() == before
    assert host.old["active"]


def test_a_single_profile_move_records_no_gateway_write(home):
    assert engine.cmd_apply(FakeHost(home), _args()) == engine.EXIT_OK
    assert "gateway_config_write" not in engine.read_manifest(home)


def test_an_operator_opt_in_after_a_finished_move_is_kept(home):
    """``hermes config set gateway.multiplex_profiles true`` after the move writes the same bytes the
    gateway would. Only the run itself can tell the two apart, so a later restore keeps the file."""
    host = FakeHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    _write_multiplex_flag(home, True)
    opted_in = (home / "config.yaml").read_bytes()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_BLOCKED
    assert (home / "config.yaml").read_bytes() == opted_in


def test_a_later_rollback_keeps_an_operator_opt_in(home):
    """A rollback that is not the move's own (here: finishing an unfinished run) never replays the write."""
    host = FakeHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    m = engine.read_manifest(home)
    m.update(state="failed", pid=None)
    engine.write_manifest(home, m)
    _write_multiplex_flag(home, True)
    opted_in = (home / "config.yaml").read_bytes()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_ROLLBACK_INCOMPLETE
    assert (home / "config.yaml").read_bytes() == opted_in


@pytest.mark.parametrize("edit", ["model:\n  default: other-model\n", "# my note\n"])
def test_a_user_edit_beside_the_gateways_write_is_still_kept(home, edit):
    host = MultiplexHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    path = home / "config.yaml"
    path.write_text(path.read_text() + edit)
    edited = path.read_bytes()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) != engine.EXIT_OK
    assert path.read_bytes() == edited


def test_a_user_who_turned_the_key_off_is_not_overwritten(home):
    host = MultiplexHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    _write_multiplex_flag(home, False)
    edited = (home / "config.yaml").read_bytes()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) != engine.EXIT_OK
    assert (home / "config.yaml").read_bytes() == edited


class UserEditHost(FakeHost):
    """The gateway starts, and someone edits config.yaml before verify ends (not the gateway's write)."""

    def gateway_verb(self, verb):
        super().gateway_verb(verb)
        if verb in ("start", "restart"):
            path = Path(self.home) / "config.yaml"
            path.write_text(path.read_text() + "# my note\n")


def test_a_user_edit_during_the_run_is_not_taken_for_the_gateways(home):
    host = UserEditHost(home)
    host.gateway_lies = True
    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLBACK_INCOMPLETE
    assert (home / "config.yaml").read_text().endswith("# my note\n")
    assert "gateway_config_write" not in engine.read_manifest(home)


@pytest.mark.parametrize("change", ["gateway", "user"])
def test_the_check_creates_nothing_in_any_hermes_home(home, tmp_path, monkeypatch, change):
    """The check replays the write on a private copy: it never creates the Hermes home skeleton (``SOUL.md``,
    ``cron``, ...) in the ambient home, nor anything in the migrated one."""
    ambient = tmp_path / "ambient"
    ambient.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(ambient))
    data = (home / "config.yaml").read_bytes()
    m = {"files_after_apply": {"config.yaml": hashlib.sha256(data).hexdigest()}}
    if change == "gateway":
        (home / "config.yaml").write_bytes(data + b"gateway:\n  multiplex_profiles: true\n")
    else:
        (home / "config.yaml").write_bytes(data + b"# changed by user\n")
    before = sorted(p.name for p in home.iterdir())

    engine.note_gateway_config_write(home, m, data)
    assert sorted(p.name for p in ambient.iterdir()) == []
    assert sorted(p.name for p in home.iterdir()) == before


@pytest.mark.parametrize("damage", ["directory", "invalid_yaml", "unreadable", "missing"])
def test_the_check_never_raises_on_a_damaged_file(home, damage):
    data = (home / "config.yaml").read_bytes()
    m = {"files_after_apply": {"config.yaml": hashlib.sha256(data).hexdigest()}}
    path = home / "config.yaml"
    path.unlink()
    if damage == "directory":
        path.mkdir()
    elif damage == "invalid_yaml":
        path.write_bytes(b"!??\n: [\n")
    elif damage == "unreadable":
        path.write_bytes(data + b"# x\n")
        path.chmod(0)
    try:
        assert engine.note_gateway_config_write(home, m, data) is False
        assert engine.note_gateway_config_write(home, m, b"!??\n: [\n") is False
    finally:
        if path.is_file():
            path.chmod(0o600)
    assert "gateway_config_write" not in m


def test_the_replay_matches_the_gateways_writer(home):
    """The check replays ``_write_multiplex_flag`` without its home side effects: same bytes."""
    samples = [b"model:\n  default: fake-model\n", b"# top\nmodel: {}\ngateway:\n  other: 1\n",
               b"multiplex_profiles: false\nwebapp:\n  enabled: true\n", b"model: '{}'\r\n"]
    for data in samples:
        (home / "config.yaml").write_bytes(data)
        _write_multiplex_flag(home, True)
        m = {"files_after_apply": {"config.yaml": hashlib.sha256(data).hexdigest()}}
        assert engine.note_gateway_config_write(home, m, data) is True, data
        assert m["gateway_config_write"] == _digest(home / "config.yaml")


def _failed_manifest(supervisor="manual", was_active=True, stopped=True, kind="apply", state="failed"):
    return {"state": state, "kind": kind, "home": "/h", "old_address": "127.0.0.1:9230", "dial": {"old_port": 9230},
            "old_backend": {"supervisor": supervisor, "pid": 7, "was_active": was_active, "unit": "u", "scope": "user",
                            "unit_path": "/p/u.plist", "unit_file_state": "enabled"},
            "gateway": {"installed": True, "active": False}, "backups": {}, "files_put_back": {},
            "entered": ["stop_old_backend"] if stopped else ["write_config"]}


def test_steps_that_start_the_old_backend_do_not_send_the_user_into_a_refusing_restore():
    """``--restore`` finishes the failed rollback first, and that never starts the old backend beside a
    listener it cannot identify: after the steps started it by hand, it refused. The last step closes the
    record instead."""
    steps = engine._manual_rollback_steps(_failed_manifest())
    assert "start the old backend again" in steps[-2]
    assert "--restore" not in steps[-1] and "aside to close the failed migration record" in steps[-1]


@pytest.mark.parametrize("supervisor", ["manual", "systemd", "launchd"])
@pytest.mark.parametrize("kind", ["apply", "restore"])
def test_every_failed_record_whose_steps_start_the_old_backend_is_closed_by_hand(supervisor, kind):
    steps = engine._manual_rollback_steps(_failed_manifest(supervisor=supervisor, kind=kind))
    assert any("start" in s or "bootstrap" in s for s in steps[:-1])
    assert steps[-1].startswith("# once the old backend is answering on 127.0.0.1:9230 again, move ")
    assert steps[-1].endswith("aside to close the failed migration record") and "--restore" not in steps[-1]


@pytest.mark.parametrize("supervisor", ["manual", "systemd", "launchd"])
def test_a_backend_that_was_never_stopped_still_gets_the_restore_check(supervisor):
    steps = engine._manual_rollback_steps(_failed_manifest(supervisor=supervisor, stopped=False))
    assert not any("start" in s or "bootstrap" in s for s in steps[1:-1])
    assert steps[-1].startswith("# once those steps are done, run ")
    assert "gateway migrate --backends --restore" in steps[-1]


def test_a_systemd_backend_that_was_not_running_still_gets_the_restore_check():
    steps = engine._manual_rollback_steps(_failed_manifest(supervisor="systemd", was_active=False))
    assert not any(s.startswith("systemctl --user start") for s in steps)
    assert steps[-1].startswith("# once those steps are done, run ")
    assert "gateway migrate --backends --restore" in steps[-1]


def test_a_finished_record_is_still_closed_by_hand():
    """A refused ``--restore`` of a finished move prints these steps too: unchanged."""
    steps = engine._manual_rollback_steps(_failed_manifest(state="done"))
    assert steps[-1].endswith("aside to close the migration record") and "--restore" not in steps[-1]
