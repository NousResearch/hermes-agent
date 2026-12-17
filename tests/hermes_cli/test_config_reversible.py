"""``hermes config propose --yes`` records the prior state so ``hermes config undo`` restores it.

Advice-driven config changes must be reversible exactly: undo puts the file back byte-for-byte when
nothing else changed, touches only the proposed key when something else did, and refuses when the
key itself was edited after the apply.
"""

from __future__ import annotations

import pytest

SEED = b"# my notes stay\nmodel: big/model\nagent:\n  reasoning_effort: high   # tuned by hand\nauxiliary:\n  compression:\n    model: big/model\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    (hermes_home / "config.yaml").write_bytes(SEED)
    return hermes_home


def _cfg(home):
    return (home / "config.yaml").read_bytes()


def test_preview_apply_undo_restores_exact_bytes_and_refuses_capability_keys(home, capsys):
    from hermes_cli.config_reversible import propose_change, undo_change

    assert propose_change("agent.reasoning_effort", "low") is None  # preview only
    assert _cfg(home) == SEED and "high" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        propose_change("toolsets", "[]", apply=True)
    assert _cfg(home) == SEED

    entry = propose_change("agent.reasoning_effort", "low", reason="short turns", apply=True)
    assert b"reasoning_effort: low" in _cfg(home)
    assert entry["prior"] == {"present": True, "value": "high"}

    undo_change()
    assert _cfg(home) == SEED  # comments and layout included

    # Setting model.provider expands the ``model: big/model`` shorthand into a mapping; undo
    # must bring back the shorthand, not leave ``model: {default: big/model}`` behind.
    propose_change("model.provider", "openrouter", apply=True)
    assert _cfg(home) != SEED
    undo_change()
    assert _cfg(home) == SEED
    with pytest.raises(SystemExit):
        undo_change(entry["id"])  # already undone


def test_undo_keeps_other_edits_and_refuses_when_the_key_changed_since(home):
    from hermes_cli.config import set_config_value
    from hermes_cli.config_reversible import _value_at, propose_change, undo_change

    first = propose_change("auxiliary.compression.model", "small/model", apply=True)
    set_config_value("display.compact", "true")  # unrelated later edit
    undo_change(first["id"])
    after = _cfg(home)
    assert _value_at(after, "auxiliary.compression.model") == "big/model"
    assert _value_at(after, "display.compact") is True

    second = propose_change("agent.reasoning_effort", "low", apply=True)
    set_config_value("agent.reasoning_effort", "medium")  # the user changed it again
    before_refusal = _cfg(home)
    with pytest.raises(SystemExit):
        undo_change(second["id"])
    assert _cfg(home) == before_refusal
