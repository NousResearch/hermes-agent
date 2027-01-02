"""A damaged hub state file: listing shows what is still readable, and a write never replaces it."""
import json

import pytest

from tools.skills_hub import HubLockFile, TapsManager

GOOD = {"install_path": "ok", "identifier": "a/b/ok"}


def test_one_malformed_record_hides_only_itself_and_stays_on_disk(tmp_path):
    lock_path, taps_path = tmp_path / "lock.json", tmp_path / "taps.json"
    lock_path.write_text(json.dumps({"version": 1, "installed": {"bad": "oops", "ok": GOOD}}), encoding="utf-8")
    taps_path.write_text(json.dumps({"taps": [1, {"path": "x/"}, {"repo": "a/b", "path": "s/"}]}), encoding="utf-8")
    lock, taps = HubLockFile(lock_path), TapsManager(taps_path)

    assert lock.list_installed() == [{"name": "ok", **GOOD}]
    assert lock.get_installed("bad") is None and set(lock.by_identifier()) == {"a/b/ok"}
    assert taps.list_taps() == [{"repo": "a/b", "path": "s/"}]

    lock.record_uninstall("ok")
    assert json.loads(lock_path.read_text(encoding="utf-8"))["installed"] == {"bad": "oops"}
    assert taps.add("c/d") and taps.remove("a/b")
    assert json.loads(taps_path.read_text(encoding="utf-8"))["taps"] == [1, {"path": "x/"}, {"repo": "c/d", "path": "skills/"}]


@pytest.mark.parametrize("damaged", [
    b'{"taps": [{"repo": "a/b"}], "installed": {"ok": {}},', b'{"taps": {}, "installed": []}', b'[]',
    b'{"taps": [{"repo": "\xff"}], "installed": {"\xff": {}}}',
], ids=["cut-off", "wrong-shape", "not-an-object", "not-utf8"])
def test_a_damaged_file_lists_as_empty_and_a_write_refuses_it(tmp_path, monkeypatch, damaged):
    from tools import skills_sync

    path = tmp_path / "skills" / ".hub" / "lock.json"
    for skill in (tmp_path / "optional" / "demo", tmp_path / "skills" / "demo"):  # what a skill sync would record
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: demo\n---\n", encoding="utf-8")
    monkeypatch.setattr(skills_sync, "_get_optional_dir", lambda: tmp_path / "optional")
    monkeypatch.setattr(skills_sync, "SKILLS_DIR", tmp_path / "skills")
    path.parent.mkdir()
    assert skills_sync._backfill_optional_provenance(quiet=True) == ["demo"]
    path.write_bytes(damaged)
    assert skills_sync._backfill_optional_provenance(quiet=True) == []
    lock, taps = HubLockFile(path), TapsManager(path)

    assert lock.list_installed() == [] and taps.list_taps() == []
    for write in (lambda: taps.add("c/d"), lambda: taps.remove("a/b"), lambda: lock.record_uninstall("ok")):
        with pytest.raises(ValueError, match="nothing was changed"):
            write()
    assert path.read_bytes() == damaged


def test_a_blank_file_holds_nothing_to_keep_and_is_written(tmp_path):
    (tmp_path / "taps.json").write_text("", encoding="utf-8")
    assert TapsManager(tmp_path / "taps.json").add("c/d") is True
