"""``hermes memory share``: only the picked USER.md entries reach the named profile, through its gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli.memory_share import run_share

DELIM = "\n§\n"


@pytest.fixture
def homes(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(default))
    made = {"default": default}
    for name in ("work", "family"):
        home = default / "profiles" / name
        (home / "memories").mkdir(parents=True)
        (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
        made[name] = home
    (default / "memories").mkdir(parents=True)
    (default / "memories" / "USER.md").write_text(
        DELIM.join(["Timezone: America/Los_Angeles", "Prefers short answers"]), encoding="utf-8")
    (default / "memories" / "MEMORY.md").write_text("Project Falcon notes: launch slips to May", encoding="utf-8")
    (made["family"] / "memories" / "USER.md").write_text("Time zone: Europe/Berlin", encoding="utf-8")
    return made


def _share(*to: str, entry=(1,), replace=False) -> int:
    return run_share(argparse.Namespace(to=list(to), entry=list(entry), list=False, replace=replace, yes=True))


def _user(home: Path) -> list[str]:
    path = home / "memories" / "USER.md"
    return path.read_text(encoding="utf-8").split(DELIM) if path.exists() else []


def test_only_the_chosen_entry_reaches_the_named_profile_and_conflicts_need_confirmation(homes):
    assert _share("work") == 0
    assert _user(homes["work"]) == ["Timezone: America/Los_Angeles"]
    copied = "".join(p.read_text(encoding="utf-8") for p in homes["work"].rglob("*") if p.is_file())
    assert "Falcon" not in copied and "Prefers short answers" not in copied
    assert _user(homes["family"]) == ["Time zone: Europe/Berlin"]  # never named: untouched

    assert _share("family") == 0  # same field, different value, not confirmed: skipped
    assert _user(homes["family"]) == ["Time zone: Europe/Berlin"]
    assert _share("family", replace=True) == 0
    assert _user(homes["family"]) == ["Timezone: America/Los_Angeles"]


def test_recipient_with_write_approval_gets_a_pending_record_not_a_write(homes):
    (homes["family"] / "config.yaml").write_text("memory:\n  write_approval: true\n", encoding="utf-8")
    assert _share("family", replace=True) == 0
    assert _user(homes["family"]) == ["Time zone: Europe/Berlin"]
    [record] = [json.loads(p.read_text(encoding="utf-8")) for p in (homes["family"] / "pending" / "memory").glob("*.json")]
    assert record["payload"]["operations"] == [{"action": "replace", "old_text": "Time zone: Europe/Berlin",
                                                "content": "Timezone: America/Los_Angeles",
                                                "matched_entry": "Time zone: Europe/Berlin"}]
    assert not (homes["default"] / "pending").exists()
