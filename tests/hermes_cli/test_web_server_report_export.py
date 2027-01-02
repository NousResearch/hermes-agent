"""The Desktop preview's report export routes (/api/fs/export-report).

Preflight says which formats this host can write before anything is written,
and the export writes the text the preview showed, not whatever is on disk by
then. Runs the real bundled helper.
"""

import json
import sys

import pytest

from hermes_cli import web_server
from hermes_cli.web_routers import report_export

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient

APPROVED = """# Review

Handling time fell 32%.[1] See the [plan](https://example.org/plan).

| Metric | Value |
| --- | --- |
| Handling time | -32% [1] |

## Sources

[1] https://example.com/pilot — Pilot results
"""


@pytest.fixture
def client():
    previous = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        test_client.close()
        if previous is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "review.md"
    path.write_text(APPROVED.replace("32%", "30%"), encoding="utf-8")  # disk moved on since the preview
    return path


def test_without_a_documents_environment_markdown_is_kept_and_the_rest_explained(client, report):
    formats = client.get("/api/fs/export-report/preflight", params={"path": str(report)}).json()["formats"]
    assert formats["md"] == {"available": True}
    assert formats["docx"] == formats["pdf"] == {"available": False, "reason": "documents_env_missing"}

    resp = client.post("/api/fs/export-report", json={"path": str(report), "content": APPROVED})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    out = report.parent / "review-export"
    assert body["out_dir"] == str(out)
    assert (out / "review.md").read_text(encoding="utf-8") == APPROVED
    assert body["formats"]["docx"]["reason"] == "documents_env_missing"
    assert not (out / "review.docx").exists()
    assert not [p for p in report.parent.iterdir() if p.name.startswith(".hermes-export-")]
    # The same helper ran: its reopen check and manifest exist here too, naming files, not host paths.
    assert body["outputs"]["md"]["verified"] is True
    record = json.loads((out / "review.export.json").read_text(encoding="utf-8"))
    assert record["outputs"]["md"]["path"] == "review.md" and str(report.parent) not in json.dumps(record)


@pytest.mark.parametrize("dangling", [
    APPROVED.replace("fell 32%.[1]", "fell 32%.[2]"),
    "Finding [^1].\n\n[^1]: https://example.org/study — Pilot\n\nLimits:\n\n> Excludes rollout costs [37].",
])
def test_dangling_citation_is_refused_with_or_without_the_documents_environment(client, report, monkeypatch, dangling):
    for python in (lambda: None, lambda: sys.executable):
        monkeypatch.setattr(report_export, "_documents_python", python)
        resp = client.post("/api/fs/export-report", json={"path": str(report), "content": dangling})
        assert resp.status_code == 422 and "citations without a Sources entry" in resp.text, resp.text
        assert not list(report.parent.glob("review-export*"))


def test_every_helper_write_passes_the_save_checks(client, report):
    """The manifest is not a requested format, but a link planted at its path is refused all the same."""
    secret = report.parent / ".env"
    secret.write_text("OPENAI_API_KEY=sk-test\n", encoding="utf-8")
    out = report.parent / "review-export"
    out.mkdir()
    (out / "review.export.json").symlink_to(secret)
    resp = client.post("/api/fs/export-report", json={"path": str(report), "content": APPROVED})
    assert resp.status_code == 403, resp.text
    assert secret.read_text(encoding="utf-8") == "OPENAI_API_KEY=sk-test\n"
    assert not (out / "review.md").exists()  # refused before the helper started


def test_with_converters_every_format_is_built_from_the_snapshot(client, report, monkeypatch):
    pytest.importorskip("docx")
    monkeypatch.setattr(report_export, "_documents_python", lambda: sys.executable)
    resp = client.post("/api/fs/export-report", json={"path": str(report), "content": APPROVED,
                                                      "formats": ["docx", "pdf"]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["outputs"]["docx"]["verified"], body
    assert set(body["outputs"]["docx"]["link_targets"]) == {"https://example.com/pilot", "https://example.org/plan"}
    assert body["formats"]["pdf"]["available"] == ("pdf" in body["outputs"])
    assert not (report.parent / "review-export" / "review.md").exists()  # not selected


def test_export_refuses_unknown_formats_before_writing(client, report):
    resp = client.post("/api/fs/export-report", json={"path": str(report), "content": APPROVED,
                                                      "formats": ["odt"]})
    assert resp.status_code == 400
    assert not (report.parent / "review-export").exists()


def test_an_image_linked_to_a_secret_is_refused_in_every_mode(client, report, monkeypatch):
    """chart.png -> .env must never be copied under the picture's name, Markdown-only included."""
    secret = report.parent / ".env"
    secret.write_text("SYNTHETIC_TOKEN=not-a-real-value\n", encoding="utf-8")
    (report.parent / "chart.png").symlink_to(secret)
    content = APPROVED.replace("## Sources", "![chart](chart.png)\n\n## Sources")
    for python in (lambda: None, lambda: sys.executable):
        monkeypatch.setattr(report_export, "_documents_python", python)
        resp = client.post("/api/fs/export-report", json={"path": str(report), "content": content})
        assert resp.status_code in (403, 422), resp.text
        assert not (report.parent / "review-export").exists()

def test_no_unselected_fallback_or_replacement_on_retry(client, report):
    from pathlib import Path

    payload = {"path": str(report), "content": APPROVED, "formats": ["pdf"]}
    unavailable = client.post("/api/fs/export-report", json=payload)
    assert unavailable.status_code == 422 and "documents" in unavailable.text
    assert not (report.parent / "review-export").exists()
    payload["formats"] = ["md"]
    first = client.post("/api/fs/export-report", json=payload).json()
    payload["content"] = "# Updated"
    second = client.post("/api/fs/export-report", json=payload).json()
    assert first["out_dir"] != second["out_dir"]
    for result, expected in ((first, APPROVED), (second, "# Updated")):
        copy = Path(result["outputs"]["md"]["path"])
        assert copy.parent == Path(result["out_dir"]) and copy.read_text(encoding="utf-8") == expected


def test_invalid_chart_is_a_refusal_not_a_success_toast(client, report):
    (report.parent / "chart.png").write_bytes(b"not a real PNG")
    payload = {"path": str(report), "content": "![chart](chart.png)"}
    response = client.post("/api/fs/export-report", json=payload)
    assert response.status_code == 422 and "PNG" in response.text
    assert not (report.parent / "review-export").exists()
