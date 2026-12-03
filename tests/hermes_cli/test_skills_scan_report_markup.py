"""Scan reports quote skill source verbatim, so they must never be parsed as Rich markup.

A finding whose matched snippet contains a bracketed regex such as ``[/?#\\s)\\]`` used to
crash ``hermes skills update`` / ``install`` with ``rich.errors.MarkupError`` ("closing tag
... doesn't match any open tag") right after "Running security scan...".
"""

from io import StringIO

from rich.console import Console

import hermes_cli.skills_hub as cli_hub
from tools import skills_guard
from tools.skills_guard import Finding, ScanResult
from tools.skills_hub_models import SkillBundle

_SNIPPET = r'_PROSE_SEG_END = r"(?=[/?#\s)\]\"' + "'`,;:!]|$)"


def _result():
    finding = Finding("unicode_escape_chain", "medium", "obfuscation", "scripts/lib/resolve.py", 82,
                      _SNIPPET, "escape chain")
    return ScanResult(skill_name="x", source="community", trust_level="community",
                      verdict="caution", findings=[finding])


def _console(sink):
    return Console(file=sink, force_terminal=False, color_system=None, width=300)


def test_scan_quarantined_prints_bracketed_snippet_verbatim(tmp_path, monkeypatch):
    from tools import skills_hub

    monkeypatch.setattr(skills_hub, "HUB_DIR", tmp_path / "hub")
    prov = {"fresh": True, "scanner_version": "t", "bundle_hash": "h", "source_url": "u",
            "scanned_at": "now", "rules": []}
    monkeypatch.setattr(skills_guard, "scan_skill_cached", lambda *a, **k: (_result(), prov))
    bundle = SkillBundle(name="x", files={}, source="github", identifier="someone/repo/skills/x",
                         trust_level="community")
    sink = StringIO()

    cli_hub._scan_quarantined(_console(sink), tmp_path, bundle, None, "someone/repo/skills/x")

    assert r"[/?#\s)\]" in sink.getvalue()


def test_audit_prints_bracketed_snippet_verbatim(tmp_path, monkeypatch):
    from tools import skills_hub

    skills_dir = tmp_path / "skills"
    (skills_dir / "x").mkdir(parents=True)
    monkeypatch.setattr(skills_hub, "SKILLS_DIR", skills_dir)
    monkeypatch.setattr(skills_hub, "HubLockFile", lambda: type("Lock", (), {"list_installed": lambda self: [
        {"name": "x", "source": "github", "identifier": "someone/repo/skills/x", "install_path": "x"}]})())
    monkeypatch.setattr(skills_guard, "scan_skill", lambda *a, **k: _result())
    sink = StringIO()

    cli_hub.do_audit(console=_console(sink))

    assert r"[/?#\s)\]" in sink.getvalue()
