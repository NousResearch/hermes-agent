"""The one-turn worker's launch skips the PM currency probe (t_38098310).

``prepare_launch`` exists to finish a self-managed source update before app dependencies are
imported. For the gateway's per-message worker that probe is pure cost: its boot interpreter has
no dependencies yet, so ``pm.client.venv_is_current`` cannot read PM's checker in-process and pays
a PM worker child instead (2.4 s, ~30% of the worker's spawn->ready wall). The worker is skipped
only while it can owe nothing — no armed completion marker, not a borrowed checkout — and these
tests pin that boundary from both sides: the skip, and the two states that must still ask.
"""
import json
import sys
import types

import pytest

from hermes_cli import venv_sync


class _Asked(Exception):
    """Raised by the substituted currency probe: reaching it means PM was asked."""


def _refuse(*_args, **_kwargs):
    raise _Asked()


@pytest.fixture
def self_managed_root(tmp_path, monkeypatch):
    """A minimal self-managed install whose install state lives under *tmp_path*."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "proof"\n', encoding="utf-8")
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")

    # The suite-wide sandbox sets this, and it is prepare_launch's very first gate: with it set,
    # every claim below would pass without the launch path ever running.
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    state = tmp_path / "installs" / "state"
    state.mkdir(parents=True)
    monkeypatch.setattr("pm.environments.install_state_dir", lambda _root=None: state)
    monkeypatch.setattr("pm.environments.named_install_state_dir", lambda: None)
    monkeypatch.setattr("pm.environments.owning_home_root", lambda _root: None)
    monkeypatch.setattr("pm.venv_is_current", _refuse)
    return root


def _pending_marker(root):
    from hermes_cli.venv_sync import completion_pending_path

    marker = completion_pending_path(root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("", encoding="utf-8")
    return marker


@pytest.fixture
def as_managed_worker(monkeypatch):
    """Pretend this process IS ``python -m agent.managed_worker``."""
    spec = types.SimpleNamespace(name=venv_sync.MANAGED_WORKER_ENTRY)
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__spec__=spec))


@pytest.fixture
def as_cli(monkeypatch):
    """Pretend this process is an ordinary ``hermes`` command."""
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__spec__=None))


def test_the_entry_test_recognises_only_the_worker_module(monkeypatch):
    for name, expected in ((venv_sync.MANAGED_WORKER_ENTRY, True),
                           ("hermes_cli.main", False),
                           ("agent.managed_worker_helper", False)):
        monkeypatch.setitem(sys.modules, "__main__",
                            types.SimpleNamespace(__spec__=types.SimpleNamespace(name=name)))
        assert venv_sync.managed_worker_launch() is expected
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace())
    assert venv_sync.managed_worker_launch() is False


def test_worker_with_nothing_owed_boots_without_asking_pm(self_managed_root, as_managed_worker, monkeypatch):
    asked = []
    monkeypatch.setattr("pm.venv_is_current", lambda *a, **k: asked.append(a) or True)
    assert venv_sync.prepare_launch(self_managed_root, ["agent.managed_worker"]) is None
    assert asked == [], "the worker paid the PM currency probe it cannot owe"


def test_worker_with_an_owed_completion_tail_still_asks(self_managed_root, as_managed_worker):
    _pending_marker(self_managed_root)
    with pytest.raises(_Asked):
        venv_sync.prepare_launch(self_managed_root, ["agent.managed_worker"])


def test_worker_on_a_borrowed_checkout_still_asks(self_managed_root, as_managed_worker, monkeypatch):
    monkeypatch.setattr("pm.environments.owning_home_root", lambda _root: self_managed_root.parent)
    with pytest.raises(_Asked):
        venv_sync.prepare_launch(self_managed_root, ["agent.managed_worker"])


def test_an_ordinary_command_still_asks(self_managed_root, as_cli):
    """The repair path is unchanged for every entry point but the one-turn worker."""
    with pytest.raises(_Asked):
        venv_sync.prepare_launch(self_managed_root, ["gateway", "run"])


def test_a_developer_checkout_never_reaches_the_probe(self_managed_root, as_cli, monkeypatch):
    monkeypatch.setattr("hermes_cli.steward.read_install_stamp",
                        lambda _root: {"updateMechanism": "git"})
    asked = []
    monkeypatch.setattr("pm.venv_is_current", lambda *a, **k: asked.append(a) or True)
    assert venv_sync.prepare_launch(self_managed_root, ["gateway", "run"]) is None
    assert asked == []
