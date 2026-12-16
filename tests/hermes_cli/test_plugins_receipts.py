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
