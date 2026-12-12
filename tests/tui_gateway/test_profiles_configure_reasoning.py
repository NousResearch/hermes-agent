"""The Bots profile editor reads and pins the profile's ``agent.reasoning_effort``.

The editor's model picker offers a reasoning level next to the model; ``profiles.describe``
must report the level the profile's sessions start at, and ``profiles.configure`` must write it
to the key the runtime reads (``agent.reasoning_effort``), or clear it back to the default.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import hermes_yaml as yaml

from tui_gateway import server


@pytest.fixture
def profile_dir(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "hermes_home"
    path = root / "profiles" / "bot"
    path.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    return path


def _call(method: str, params: dict) -> dict:
    resp = server._methods[method](1, {"name": "bot", **params})
    assert "error" not in resp, resp.get("error")
    return resp["result"]


def _on_disk(profile_dir: Path) -> dict:
    return yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8")) or {}


@pytest.mark.parametrize(("stored", "described"), [
    (None, ""), ("high", "high"), (False, "none"), ("disabled", "none"), ("bogus", ""),
])
def test_describe_reports_the_profile_reasoning_level(profile_dir, stored, described):
    cfg = {"model": {"provider": "openrouter", "default": "x"}}
    if stored is not None:
        cfg["agent"] = {"reasoning_effort": stored}
    (profile_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert _call("profiles.describe", {})["reasoning_effort"] == described


def test_configure_pins_then_clears_the_reasoning_level(profile_dir):
    (profile_dir / "config.yaml").write_text(yaml.safe_dump({"agent": {"max_turns": 7}}), encoding="utf-8")

    result = _call("profiles.configure", {"reasoning_effort": "xhigh"})
    assert result["applied"]["reasoning_effort"] is True
    assert _on_disk(profile_dir)["agent"]["reasoning_effort"] == "xhigh"
    assert _call("profiles.describe", {})["reasoning_effort"] == "xhigh"

    result = _call("profiles.configure", {"reasoning_effort": ""})
    assert result["applied"]["reasoning_effort"] is True
    agent = _on_disk(profile_dir)["agent"]
    assert "reasoning_effort" not in agent
    assert agent["max_turns"] == 7, "clearing the level must leave the rest of agent.* alone"
    assert _call("profiles.describe", {})["reasoning_effort"] == ""


def test_configure_refuses_an_unknown_level_without_writing(profile_dir):
    (profile_dir / "config.yaml").write_text(yaml.safe_dump({"agent": {"reasoning_effort": "low"}}), encoding="utf-8")

    result = _call("profiles.configure", {"reasoning_effort": "hgih"})

    assert result["applied"]["reasoning_effort"] is False
    assert result["ok"] is False
    assert _on_disk(profile_dir)["agent"]["reasoning_effort"] == "low"


def test_configure_without_the_key_leaves_reasoning_untouched(profile_dir):
    (profile_dir / "config.yaml").write_text(yaml.safe_dump({"agent": {"reasoning_effort": "low"}}), encoding="utf-8")

    result = _call("profiles.configure", {"soul": "hi"})

    assert "reasoning_effort" not in result["applied"]
    assert _on_disk(profile_dir)["agent"]["reasoning_effort"] == "low"
