"""The office template gallery lists only well-formed, contained templates and never writes."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

_API = Path(__file__).resolve().parents[2] / "plugins" / "office-templates" / "dashboard" / "plugin_api.py"
_spec = importlib.util.spec_from_file_location("office_templates_plugin_api", _API)
api = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(api)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


def _template(home: Path, slug: str, manifest: dict, files: dict[str, bytes]) -> Path:
    folder = home / "office-templates" / slug
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


def _snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
    return {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(root.rglob("*")) if p.is_file()}


def test_lists_contract_templates_and_refuses_escapes(tmp_path):
    home = tmp_path / "home"
    helper = home / "skills" / "productivity" / "microsoft-office" / "scripts" / "docx_template.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("", encoding="utf-8")
    (tmp_path / "secret.docx").write_bytes(b"outside")
    good = {"version": 1, "title": "Weekly\u202e report", "format": "docx", "template": "weekly.docx",
            "fields": ["Week", "Owner"], "instructions": "One page.", "preview": "weekly.png"}
    weekly = _template(home, "weekly-report", good, {"weekly.docx": b"d", "weekly.png": PNG})
    # Windows editors can prepend a UTF-8 BOM to the approved manifest.
    manifest = weekly / "manifest.json"
    manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())
    _template(home, "deck", {**good, "format": "pptx", "template": "deck.pptx", "preview": None}, {})
    _template(home, "escape", {**good, "template": "../../secret.docx", "preview": "../x.png"}, {})
    _template(home, "abs", {**good, "template": str(tmp_path / "secret.docx")}, {})
    _template(home, "badver", {**good, "version": True}, {"weekly.docx": b"d"})
    _template(home, "badfmt", {**good, "format": "exe"}, {"weekly.docx": b"d"})
    link = _template(home, "linked", good, {})
    os.symlink(tmp_path / "secret.docx", link / "weekly.docx")
    (home / "office-templates" / "Not A Slug").mkdir()
    before = _snapshot(home)

    cards = {c["slug"]: c for c in api.list_templates(home)}

    assert _snapshot(home) == before  # listing never writes
    assert set(cards) == {"abs", "deck", "escape", "linked", "weekly-report"}
    weekly = cards["weekly-report"]
    assert weekly["title"] == "Weekly report" and weekly["fields"] == ["Week", "Owner"]
    assert weekly["available"] and weekly["has_preview"] and weekly["output"].startswith("Word")
    assert cards["deck"]["unavailable"] == ["template_missing", "helper_missing"]
    for slug in ("abs", "escape", "linked"):  # paths that leave the folder are never resolved
        assert "template_missing" in cards[slug]["unavailable"] and not cards[slug]["has_preview"]
    assert api.read_preview(home, "weekly-report").startswith("data:image/png;base64,")
    assert api.read_preview(home, "escape") is None
    assert api.read_preview(home, "../weekly-report") is None


@pytest.mark.parametrize("payload", [b"not json", b"[]", b"{" + b" " * (70 * 1024) + b"}"])
def test_malformed_manifest_is_skipped(tmp_path, payload):
    folder = tmp_path / "office-templates" / "bad"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_bytes(payload)
    assert api.list_templates(tmp_path) == []


def test_route_lists_the_requested_profiles_templates_only(_isolate_hermes_home):
    """Through the real app: the bundled router answers for the profile the request selects."""
    from starlette.testclient import TestClient

    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    from hermes_constants import get_hermes_home

    launch = get_hermes_home()
    manifest = {"version": 1, "format": "docx", "template": "t.docx", "fields": [], "instructions": ""}
    for name in ("alt", "empty"):
        (launch / "profiles" / name).mkdir(parents=True)
        (launch / "profiles" / name / "config.yaml").write_text("{}\n", encoding="utf-8")
    _template(launch, "mine", {**manifest, "title": "Launch"}, {"t.docx": b"d"})
    _template(launch / "profiles" / "alt", "theirs", {**manifest, "title": "Alt"}, {"t.docx": b"d"})
    client = TestClient(app, raise_server_exceptions=False, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})

    def titles(query: str) -> list[str]:
        resp = client.get(f"/api/plugins/office-templates/templates{query}")
        assert resp.status_code == 200, resp.text
        return [card["title"] for card in resp.json()["templates"]]

    assert titles("") == ["Launch"]
    assert titles("?profile=alt") == ["Alt"]
    assert titles("?profile=empty") == []
    assert titles("") == ["Launch"]
