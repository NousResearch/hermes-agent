"""Profile metadata writes must target the canonical profile, never the caller's home.

A named profile session exports ``HERMES_HOME=<root>/profiles/<name>``. Profile description
edits and auto-description in that scope must still resolve ``default`` to the shared root,
so editing Lenore never rewrites Paul's profile metadata (and vice versa).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from hermes_cli import profile_cmd, profile_describer
from hermes_cli import profiles as profiles_mod


def _make_homes(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    root = tmp_path / ".hermes"
    named = root / "profiles/orchestrator"
    root.mkdir()
    named.mkdir(parents=True)
    for home, display_name, description in (
        (root, "Lenore", "Lenore old"),
        (named, "Paul", "Paul old"),
    ):
        (home / "config.yaml").write_text("model:\n  default: test-model\n", encoding="utf-8")
        (home / "profile.yaml").write_text(
            f"display_name: {display_name}\n"
            f"description: {description}\n"
            "description_auto: false\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(named))
    return root, named


def test_describe_target_dir_maps_default_to_canonical_root_from_named_scope(tmp_path, monkeypatch):
    root, named = _make_homes(tmp_path, monkeypatch)

    assert profile_cmd._describe_target_dir("default") == root
    assert profile_cmd._describe_target_dir("orchestrator") == named


def test_describer_default_writes_root_not_named_profile_scope(tmp_path, monkeypatch):
    root, named = _make_homes(tmp_path, monkeypatch)
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = json.dumps({"description": "Lenore auto"})
    monkeypatch.setattr("agent.auxiliary_client.call_llm", lambda **_kwargs: response)

    outcome = profile_describer.describe_profile("default", overwrite=True)

    assert outcome.ok, outcome.reason
    assert profiles_mod.read_profile_meta(root)["description"] == "Lenore auto"
    assert profiles_mod.read_profile_meta(named)["description"] == "Paul old"


def test_kanban_description_saves_are_independent_across_profile_scopes(tmp_path, monkeypatch):
    root, named = _make_homes(tmp_path, monkeypatch)
    from plugins.kanban.dashboard import plugin_api

    plugin_api.update_profile_description("default", plugin_api.DescribeBody(description="Lenore new"))
    assert profiles_mod.read_profile_meta(root)["description"] == "Lenore new"
    assert profiles_mod.read_profile_meta(named)["description"] == "Paul old"

    plugin_api.update_profile_description("orchestrator", plugin_api.DescribeBody(description="Paul new"))
    assert profiles_mod.read_profile_meta(root)["description"] == "Lenore new"
    assert profiles_mod.read_profile_meta(named)["description"] == "Paul new"
