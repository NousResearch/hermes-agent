"""fetch-plugin-readmes.py: subdir-README existence cache, GitHub consulted only by the schedule.

The contract under test mirrors fetch-plugin-stars.py's rate-limit discipline: a deploy
(no ``--probe``) must never probe, the scheduled probe must record the subdir/root answers
extract-plugins.py acts on, and a failed probe must keep previous rows rather than
regressing a known 200 to an unprobed miss.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "website" / "scripts" / "fetch-plugin-readmes.py"
SHA = "38fe0fb53eff98d477f807432e965429e665ca33"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("fetch_plugin_readmes", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _catalog(tmp_path: Path, entries: list[dict]) -> Path:
    import hermes_yaml as yaml

    cat = tmp_path / "plugin-catalog"
    cat.mkdir()
    for i, entry in enumerate(entries):
        (cat / f"p{i}.yaml").write_text(yaml.safe_dump(entry), encoding="utf-8")
    return cat


def _entry(name: str, **overrides) -> dict:
    entry = {"name": name, "repo": f"https://github.com/example/{name}", "sha": SHA,
             "description": "d", "maintainer": "m", "subdir": "desktop-plugin"}
    entry.update(overrides)
    return entry


def test_deploy_reuses_the_cache_without_any_probe(mod, tmp_path, monkeypatch):
    cat = _catalog(tmp_path, [_entry("one")])
    out = tmp_path / "plugin-readmes.json"
    key = f"example/one@{SHA}|desktop-plugin"
    out.write_text(json.dumps({"fetched_at": "2026-01-01T00:00:00+00:00",
                               "entries": {key: {"subdir_readme": 404, "root_readme": 200}}}),
                   encoding="utf-8")

    def boom(*a, **k):
        raise AssertionError("GitHub must not be probed without --probe")
    monkeypatch.setattr(mod, "_head_status", boom)
    monkeypatch.setattr(mod, "_http_json", boom)

    assert mod.main(catalog_dir=cat, output=out, probe=False, live_url=None) == 0
    assert json.loads(out.read_text())["entries"][key]["root_readme"] == 200


def test_probe_records_subdir_and_root_answers_and_the_root_only_when_needed(mod, tmp_path, monkeypatch):
    cat = _catalog(tmp_path, [_entry("fallback"), _entry("subok")])
    out = tmp_path / "plugin-readmes.json"
    retired_key = f"example/retired@{'b' * 40}|old-subdir"
    out.write_text(json.dumps({"fetched_at": "2026-01-01T00:00:00+00:00",
                               "entries": {retired_key: {"subdir_readme": 200, "root_readme": None}}}),
                   encoding="utf-8")
    calls: list[str] = []

    def fake_head(url: str):
        calls.append(url)
        if "/desktop-plugin/README.md" in url:
            return 404 if "/fallback/" in url else 200
        return 200  # root
    monkeypatch.setattr(mod, "_head_status", fake_head)

    assert mod.main(catalog_dir=cat, output=out, probe=True, live_url=None, workers=2) == 0
    data = json.loads(out.read_text())
    assert data["entries"][f"example/fallback@{SHA}|desktop-plugin"] == {
        "subdir_readme": 404, "root_readme": 200}
    # Subdir 200: the root is never probed (recorded null = not needed).
    assert data["entries"][f"example/subok@{SHA}|desktop-plugin"] == {
        "subdir_readme": 200, "root_readme": None}
    assert not any("/subok/" in u and "/desktop-plugin/" not in u for u in calls)
    # Immutable-sha keys only ever accumulate: the retired entry's row survives.
    assert data["entries"][retired_key] == {"subdir_readme": 200, "root_readme": None}
    assert data["fetched_at"] > "2026-01-02"


def test_failed_probe_keeps_previous_rows_and_timestamp_and_warns(mod, tmp_path, monkeypatch, capsys):
    cat = _catalog(tmp_path, [_entry("one")])
    out = tmp_path / "plugin-readmes.json"
    key = f"example/one@{SHA}|desktop-plugin"
    previous = {"fetched_at": "2026-01-01T00:00:00+00:00",
                "entries": {key: {"subdir_readme": 404, "root_readme": 200}}}
    out.write_text(json.dumps(previous), encoding="utf-8")
    monkeypatch.setattr(mod, "_head_status", lambda url: None)

    assert mod.main(catalog_dir=cat, output=out, probe=True, live_url=None) == 0
    assert json.loads(out.read_text()) == previous
    assert "::warning::" in capsys.readouterr().out


def test_inconclusive_root_probe_keeps_the_previous_root_answer(mod, tmp_path, monkeypatch):
    cat = _catalog(tmp_path, [_entry("one")])
    out = tmp_path / "plugin-readmes.json"
    key = f"example/one@{SHA}|desktop-plugin"
    out.write_text(json.dumps({"fetched_at": "2026-01-01T00:00:00+00:00",
                               "entries": {key: {"subdir_readme": 404, "root_readme": 200}}}),
                   encoding="utf-8")

    def flaky(url: str):
        return 404 if "/desktop-plugin/" in url else None  # root HEAD inconclusive this run
    monkeypatch.setattr(mod, "_head_status", flaky)

    assert mod.main(catalog_dir=cat, output=out, probe=True, live_url=None) == 0
    # Not definitive, so the previous known root-200 row stands instead of regressing.
    assert json.loads(out.read_text())["entries"][key] == {"subdir_readme": 404, "root_readme": 200}


def test_targets_skip_optout_root_only_and_unknown_forge_entries(mod, tmp_path):
    cat = _catalog(tmp_path, [
        _entry("kept"),
        _entry("optout", readme=False),
        _entry("rootonly", subdir=""),
        _entry("twinsubdir", repo="https://codeberg.org/example/twinsubdir"),
        _entry("kept") | {"name": "kept-again"},  # same repo@sha|subdir: deduped by key
    ])
    targets = mod.catalog_targets(cat)
    assert [t[0] for t in targets] == [f"example/kept@{SHA}|desktop-plugin"]
    _key, subdir_url, root_url = targets[0]
    assert subdir_url == f"https://raw.githubusercontent.com/example/kept/{SHA}/desktop-plugin/README.md"
    assert root_url == f"https://raw.githubusercontent.com/example/kept/{SHA}/README.md"
