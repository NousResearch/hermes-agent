"""Plugin receipts: identity-only export, reconciliation against local install records."""

from __future__ import annotations

import json
from pathlib import Path

from hermes_cli.plugins_receipts import export_receipts, plan_restore

SHA_A = "a" * 40
SHA_B = "b" * 40


def _install(plugins: Path, name: str, source: str, revision: str) -> None:
    plugin = plugins / name
    (plugin / ".git").mkdir(parents=True)
    sidecar = plugins / ".install-metadata.json"
    rows = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    rows[name] = {"source": source, "revision": revision, "pinned": False,
                  "settings_token": "sk-secret", "granted": ["terminal"]}
    sidecar.write_text(json.dumps(rows))


def test_export_restore_matches_same_origin_and_carries_no_secrets(tmp_path):
    laptop, desktop = tmp_path / "laptop", tmp_path / "desktop"
    _install(laptop, "alpha", "https://user:tok@GitHub.com/acme/alpha.git", SHA_A)
    _install(laptop, "beta", "https://github.com/acme/beta", SHA_A)
    _install(desktop, "alpha", "git@github.com:acme/alpha", SHA_A)
    doc = export_receipts(laptop, {"alpha"})

    text = json.dumps(doc)
    assert "tok" not in text and "sk-secret" not in text and "granted" not in text
    assert {p["name"]: p["scope"] for p in doc["plugins"]} == {"alpha": "enabled", "beta": "installed"}

    steps = {s.name: s.action for s in plan_restore(doc, desktop)}
    # alpha: already there from the same origin -> one activation, no reinstall; beta: missing.
    assert steps == {"alpha": "match", "beta": "install"}


def test_preview_requires_a_reviewable_commit_and_strict_version(tmp_path):
    import pytest

    item = {"name": "reader", "origin": "https://git.example.test/team/tools"}
    with pytest.raises(ValueError):
        plan_restore({"version": True, "plugins": [item]}, tmp_path)
    step, = plan_restore({"version": 1, "plugins": [item]}, tmp_path)
    assert step.action == "conflict" and "revision" in step.detail
    pinned = dict(item, revision=SHA_A, pinned=True, scope="enabled")
    step, = plan_restore({"version": 1, "plugins": [pinned]}, tmp_path)
    assert step.action == "install" and SHA_A in step.detail
    assert "pinned" in step.detail and "enabled" in step.detail


def test_same_name_from_different_origin_is_a_conflict(tmp_path):
    local = tmp_path / "local"
    _install(local, "alpha", "https://github.com/acme/alpha", SHA_A)
    (local / "handmade").mkdir()
    doc = {"version": 1, "plugins": [
        {"name": "alpha", "origin": "https://github.com/evil/alpha", "revision": SHA_A},
        {"name": "handmade", "origin": "https://github.com/acme/handmade", "revision": SHA_A},
        {"name": "gamma", "origin": "https://github.com/acme/gamma", "revision": SHA_A},
        {"name": "gamma", "origin": "https://github.com/evil/gamma", "revision": SHA_B},
        {"name": "same", "origin": "https://github.com/acme/same", "revision": SHA_B},
    ]}
    _install(local, "same", "https://github.com/acme/same", SHA_A)
    steps = {s.name: s.action for s in plan_restore(doc, local)}
    assert steps == {"alpha": "conflict", "handmade": "conflict", "gamma": "conflict",
                     "same": "revision_differs"}


def test_restore_skips_unportable_rows_and_distinguishes_ports_and_subdirectories(tmp_path):
    _install(tmp_path, "alpha", "https://git.example.test/team/tools.git#alpha", SHA_A)
    _install(tmp_path, "beta", "https://git.example.test/team/tools?access_token=private", SHA_A)
    _install(tmp_path, "gamma", "https://git.example.test:8443/team/tools", SHA_A)
    assert "private" not in json.dumps(export_receipts(tmp_path, None))
    rows = [{"name": name, "origin": origin, "revision": SHA_A} for name, origin in [
        ("alpha", "https://git.example.test/team/tools.git#other"),
        ("gamma", "https://git.example.test/team/tools"),
        ("missing", "https://git.example.test/team/tools?key=private"),
        ("broken", "https://[invalid"),
        ("malformed", "https://git.example.test/team/tools"),
    ]]
    rows.insert(0, {"name": "bad", "origin": "local"})
    rows[-1]["revision"] = "bad"
    steps = plan_restore({"version": 1, "plugins": rows}, tmp_path)
    assert [s.action for s in steps] == ["skipped", "conflict", "conflict", "skipped", "skipped", "skipped"]
    assert "private" not in repr(steps)
    item = {"name": "x", "origin": "https://git.example.test/team/tools", "revision": SHA_A}
    duplicate = plan_restore({"version": 1, "plugins": [item, {**item, "revision": SHA_B}]}, tmp_path)
    assert [s.action for s in duplicate] == ["conflict", "conflict"]
