"""``hermes profile describe <name> --text ''`` clears the description (#169253).

The Desktop Edit-agent dialog sends ``--text ''`` when the field is emptied. The CLI used to
test ``if text_value`` in five places, so an explicit empty string fell through to the
read-only path: it printed the old description, exited 0, and never wrote. Clearing only
worked by editing ``profile.yaml`` by hand.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_yaml as yaml

from hermes_cli import profile_cmd


def _profile_dir(tmp_path: Path) -> Path:
    prof = tmp_path / "profiles" / "bot"
    prof.mkdir(parents=True)
    (prof / "profile.yaml").write_text(
        "name: bot\ndescription: keep me\ndescription_auto: false\n", encoding="utf-8"
    )
    return prof


def _args(**kwargs) -> SimpleNamespace:
    base = dict(profile_name="bot", text=None, auto=False, overwrite=False, all_missing=False)
    base.update(kwargs)
    return SimpleNamespace(**base)


def _stored(prof: Path):
    return yaml.safe_load((prof / "profile.yaml").read_text(encoding="utf-8")) or {}


@pytest.fixture
def prof(tmp_path, monkeypatch):
    directory = _profile_dir(tmp_path)
    monkeypatch.setattr(profile_cmd, "_describe_target_dir", lambda name: directory)
    return directory


def test_explicit_empty_text_clears_the_description(prof, capsys):
    with pytest.raises(SystemExit) as exc:
        profile_cmd._profile_describe(_args(text=""))

    assert exc.value.code == 0
    assert _stored(prof)["description"] == ""
    out = capsys.readouterr().out
    assert "Cleared the description for 'bot'." in out
    # The read-only path would have echoed the old value; it must not run.
    assert "keep me" not in out


def test_omitted_text_still_prints_the_current_description(prof, capsys):
    with pytest.raises(SystemExit) as exc:
        profile_cmd._profile_describe(_args())

    assert exc.value.code == 0
    assert "keep me" in capsys.readouterr().out
    assert _stored(prof)["description"] == "keep me"


def test_explicit_empty_text_with_auto_is_still_rejected(prof, capsys):
    with pytest.raises(SystemExit) as exc:
        profile_cmd._profile_describe(_args(text="", auto=True))

    assert exc.value.code == 2
    assert "--text is mutually exclusive with --auto" in capsys.readouterr().err
    assert _stored(prof)["description"] == "keep me"


def test_non_empty_text_is_written(prof, capsys):
    with pytest.raises(SystemExit) as exc:
        profile_cmd._profile_describe(_args(text="runs the kanban lane"))

    assert exc.value.code == 0
    assert _stored(prof)["description"] == "runs the kanban lane"
    assert "Description updated for 'bot'." in capsys.readouterr().out
