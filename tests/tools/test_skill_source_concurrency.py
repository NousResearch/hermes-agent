"""Concurrent ``hermes skills check`` runs and damaged baseline sidecars.

Two checks that start together both read ``.source_state.json`` before either writes.
Each must still land its own records: the write merges under the sidecar lock instead
of replacing the file with a stale whole-file snapshot. A sidecar or frontmatter
entry that is the wrong shape is ignored row by row, never the whole check.
"""

import json
import threading
from pathlib import Path

import pytest

from tools import skill_sources

SKILL = """\
---
name: {name}
description: Example skill for a sources concurrency test.
metadata:
  hermes:
    sources:
{entries}---

# Example
"""


def write_skill(name: str, entries: list[str]) -> None:
    skill_dir = skill_sources.get_skills_dir() / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    body = "".join(f"      - {line}\n        retrieved: 2026-10-22\n" for line in entries)
    (skill_dir / "SKILL.md").write_text(SKILL.format(name=name, entries=body), encoding="utf-8")


def local_source(tmp_path: Path, name: str) -> str:
    source = tmp_path / f"{name}.txt"
    source.write_text(f"notes for {name}\n", encoding="utf-8")
    return str(source)


def test_concurrent_checks_keep_each_others_records(tmp_path, monkeypatch):
    """Both checks read the sidecar before either writes; both skills' baselines survive,
    and a same-source record the other run wrote after our read is not overwritten."""
    write_skill("alpha", [f"path: {local_source(tmp_path, 'alpha')}"])
    write_skill("beta", [f"path: {local_source(tmp_path, 'beta')}"])

    barrier = threading.Barrier(2, timeout=10)
    real_check = skill_sources._check_entry

    def check_then_wait(entry, baseline):
        result = real_check(entry, baseline)
        barrier.wait()  # both runs have read the sidecar and checked before either saves
        return result

    monkeypatch.setattr(skill_sources, "_check_entry", check_then_wait)
    results: dict[str, list] = {}
    errors: list[BaseException] = []

    def run(name):
        try:
            results[name] = skill_sources.check_sources(name)
        except BaseException as exc:  # surfaced below; a thread must not swallow it
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(n,)) for n in ("alpha", "beta")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
    assert not errors
    assert [r["status"] for r in results["alpha"] + results["beta"]] == ["baseline_recorded"] * 2

    recorded = json.loads(skill_sources.state_path().read_text(encoding="utf-8"))["sources"]
    assert set(recorded) == {"alpha", "beta"}
    for name in ("alpha", "beta"):
        (record,) = recorded[name].values()
        assert record["last_status"] == "baseline_recorded" and record["hash"]

    # Same-source stale write: a check that read the old record must not clobber the
    # newer one another run stored for that source while it was checking.
    monkeypatch.setattr(skill_sources, "_check_entry", real_check)
    key = next(iter(recorded["alpha"]))
    stale_base = skill_sources.load_state()
    newer = json.loads(skill_sources.state_path().read_text(encoding="utf-8"))
    newer["sources"]["alpha"][key]["checked_at"] = "2099-01-01T00:00:00+00:00"
    skill_sources.save_state(newer)
    ours = skill_sources.load_state()
    ours["sources"]["alpha"][key]["last_detail"] = "stale"
    assert skill_sources.save_state(ours, base=stale_base)
    kept = skill_sources.load_state()["sources"]["alpha"][key]
    assert kept["checked_at"] == "2099-01-01T00:00:00+00:00" and kept["last_detail"] != "stale"


@pytest.mark.parametrize("sidecar", [
    pytest.param([], id="list"),
    pytest.param("text", id="not-json"),
    pytest.param({"version": 1, "sources": []}, id="sources-list"),
    pytest.param({"version": 1, "sources": {"alpha": [], "beta": {"path:/x": ["nested"], "path:/y": 3}}},
                 id="nested-wrong-shapes"),
    pytest.param({"version": 1, "sources": {"alpha": {"path:/x": {"hash": ["deep", {"x": [1]}]}}}},
                 id="nested-record-values"),
    pytest.param("[" * 100000 + "]" * 100000, id="deeply-nested"),
])
def test_malformed_sidecar_and_bad_url_entries_keep_other_rows(tmp_path, sidecar):
    alpha_src = local_source(tmp_path, "alpha")
    write_skill("alpha", ["url: https://[bad", f"path: {alpha_src}"])
    write_skill("beta", [f"path: {local_source(tmp_path, 'beta')}"])
    path = skill_sources.state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sidecar if isinstance(sidecar, str) else json.dumps(sidecar), encoding="utf-8")

    loaded = skill_sources.load_state()
    assert loaded["version"] == skill_sources.STATE_VERSION
    assert all(isinstance(v, dict) and all(isinstance(r, dict) for r in v.values())
               for v in loaded["sources"].values())

    rows = skill_sources.check_sources()
    assert sorted((r["skill"], r["source"]) for r in rows) == [
        ("alpha", alpha_src), ("beta", str(tmp_path / "beta.txt"))]
    recorded = skill_sources.load_state()["sources"]
    assert recorded["alpha"][f"path:{alpha_src}"]["hash"]
    assert set(recorded) >= {"alpha", "beta"}
