"""``hermes doctor`` counts the Node a bundled launcher exports in ``HERMES_NODE`` (the Nix package's wrapper)."""

from __future__ import annotations

import stat

from hermes_cli import doctor_tools


def _node_line(monkeypatch, hermes_node: str | None) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(doctor_tools, "_pm_tool_path", lambda name: None)
    monkeypatch.setattr(doctor_tools, "_is_termux", lambda: False)
    monkeypatch.setattr(doctor_tools, "_check_chromium", lambda should_fix: None)
    monkeypatch.setattr(doctor_tools, "_check_lightpanda", lambda: None)
    monkeypatch.setattr(doctor_tools, "check_ok", lambda text, *a, **k: seen.append(("ok", text)))
    monkeypatch.setattr(doctor_tools, "check_warn", lambda text, *a, **k: seen.append(("warn", text)))
    if hermes_node is None:
        monkeypatch.delenv("HERMES_NODE", raising=False)
    else:
        monkeypatch.setenv("HERMES_NODE", hermes_node)
    doctor_tools._check_node_and_browser(False)
    return [entry for entry in seen if entry[1].startswith("Node.js")]


def test_runnable_hermes_node_counts_as_node(tmp_path, monkeypatch):
    node = tmp_path / "node"
    node.write_text("#!/bin/sh\necho v24.0.0\n")
    node.chmod(node.stat().st_mode | stat.S_IXUSR)
    assert _node_line(monkeypatch, str(node)) == [("ok", "Node.js")]


def test_missing_hermes_node_still_warns(tmp_path, monkeypatch):
    assert [kind for kind, _ in _node_line(monkeypatch, str(tmp_path / "absent"))] == ["warn"]
    assert [kind for kind, _ in _node_line(monkeypatch, None)] == ["warn"]
