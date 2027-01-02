"""`profile describe default` target resolution in multi-profile installs (#149281).

In a satellite-profile session (``HERMES_HOME`` = ``<root>/profiles/<name>``) ``default``
must resolve to the install root (the default HERMES_HOME, e.g. ``~/.hermes``), not the
*active* profile's directory. The metadata reader side (roster/UI) has always read
``<root>/profile.yaml``; the describe read path and the ``--text`` write path must agree
with it, otherwise ``--text`` silently overwrites the active profile's own description.
"""

from __future__ import annotations

import json as jsonlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import profile_cmd
from hermes_cli import profiles as profiles_mod
from hermes_cli import profile_describer as describer


@pytest.fixture
def multi_profile_env(tmp_path, monkeypatch):
    """Install root ``~/.hermes`` plus a satellite profile ``coach``, with the process
    anchored to the satellite (``HERMES_HOME`` = ``<root>/profiles/coach``) — the
    multi-profile layout from #149281, where the active home is NOT the install root."""
    root = tmp_path / ".hermes"
    coach = root / "profiles" / "coach"
    coach.mkdir(parents=True)
    # Real-home markers so the layout is indistinguishable from a live install.
    for marker in ("config.yaml", ".env", "state.db"):
        (root / marker).write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(coach))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return root, coach


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def _run_describe(**kwargs):
    """Drive the real ``profile describe`` handler; returns captured stdout+stderr."""
    args = SimpleNamespace(
        all_missing=kwargs.get("all_missing", False),
        auto=kwargs.get("auto", False),
        overwrite=False,
        text=kwargs.get("text"),
        profile_name=kwargs.get("profile_name"),
    )
    with pytest.raises(SystemExit) as excinfo:
        profile_cmd._profile_describe(args)
    assert excinfo.value.code == 0, f"describe exited {excinfo.value.code}"
    return args


# ---------------------------------------------------------------------------
# read path: `profile describe default`
# ---------------------------------------------------------------------------


def test_describe_default_read_resolves_install_root(multi_profile_env, capsys):
    root, coach = multi_profile_env
    profiles_mod.write_profile_meta(root, description="install-root description", description_auto=False)
    profiles_mod.write_profile_meta(coach, description="coach's own description", description_auto=False)

    _run_describe(profile_name="default")

    out = capsys.readouterr().out
    # The poison invariant: if `default` resolved to the active profile, this would
    # print coach's description instead of the install root's.
    assert "install-root description" in out
    assert "coach's own description" not in out


# ---------------------------------------------------------------------------
# --text write path
# ---------------------------------------------------------------------------


def test_describe_default_text_writes_install_root_not_active(multi_profile_env, capsys):
    root, coach = multi_profile_env
    coach_meta = {"description": "coach's own description", "description_auto": False}
    profiles_mod.write_profile_meta(coach, **coach_meta)
    coach_before = (coach / "profile.yaml").read_bytes()

    _run_describe(profile_name="default", text="cross-domain orchestration: nightly digest")
    assert "Description updated for 'default'." in capsys.readouterr().out

    # The write lands on the install root's profile.yaml ...
    root_meta = profiles_mod.read_profile_meta(root)
    assert root_meta["description"] == "cross-domain orchestration: nightly digest"
    assert root_meta["description_auto"] is False
    # ... and the active profile's own file is untouched.
    assert (coach / "profile.yaml").read_bytes() == coach_before
    assert profiles_mod.read_profile_meta(coach)["description"] == "coach's own description"


# ---------------------------------------------------------------------------
# --auto path (LLM describer resolves its own target dir)
# ---------------------------------------------------------------------------


def test_describe_default_auto_targets_install_root(multi_profile_env, capsys):
    root, coach = multi_profile_env
    coach_meta = {"description": "coach's own description", "description_auto": False}
    profiles_mod.write_profile_meta(coach, **coach_meta)
    coach_before = (coach / "profile.yaml").read_bytes()

    payload = jsonlib.dumps({"description": "install-root auto description"})
    with patch("agent.auxiliary_client.call_llm", return_value=_fake_aux_response(payload)):
        _run_describe(profile_name="default", auto=True)
    assert "Described 'default'" in capsys.readouterr().out

    root_meta = profiles_mod.read_profile_meta(root)
    assert root_meta["description"] == "install-root auto description"
    assert root_meta["description_auto"] is True
    # Coach had a user-authored description: if the describer had resolved `default`
    # to the active profile it would have refused instead of writing, and coach's
    # file must stay byte-identical either way.
    assert (coach / "profile.yaml").read_bytes() == coach_before


# ---------------------------------------------------------------------------
# control: non-default profiles keep resolving to their own directory
# ---------------------------------------------------------------------------


def test_describe_named_profile_writes_its_own_dir(multi_profile_env):
    root, coach = multi_profile_env
    _run_describe(profile_name="coach", text="coach's own description")
    assert profiles_mod.read_profile_meta(coach)["description"] == "coach's own description"
    assert not (root / "profile.yaml").exists()
