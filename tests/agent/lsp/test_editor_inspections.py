"""Editor inspections: an editor's own diagnostics, labelled apart from disk LSP results."""
import json

from agent.lsp.editor_inspections import from_host_reply, render, unavailable


def _lsp(line, char, end_char, message, severity=1):
    return {"range": {"start": {"line": line, "character": char}, "end": {"line": line, "character": end_char}},
            "message": message, "severity": severity, "source": "YAML"}


def test_editor_only_warning_keeps_range_origin_and_version_and_duplicates_collapse():
    reply = json.dumps([{"uri": "file:///w/app.yaml", "version": 7, "diagnostics": [
        _lsp(2, 0, 4, "Map keys must be unique") | {"severity": "Error"},
        _lsp(5, 2, 9, "Unsaved: value shadows key", ) | {"severity": "Warning", "source": "IDE inspection"},
    ]}])
    inspection = from_host_reply("ide", "getDiagnostics", reply)
    out = render("app.yaml", [_lsp(2, 0, 4, "Map keys must be unique")], inspection, lsp_label="yaml-language-server")

    assert 'source="lsp:yaml-language-server" text="saved file on disk"' in out
    assert "ERROR [3:1-3:5] Map keys must be unique" in out and "also reported by the editor" in out
    assert 'source="editor:ide/getDiagnostics" text="editor buffer" version="7"' in out
    assert "WARN [6:3-6:10] Unsaved: value shadows key (IDE inspection)" in out
    assert out.count("Map keys must be unique") == 1  # the matching editor copy is deduplicated


def test_unavailable_host_is_reported_not_shown_as_clean():
    out = render("app.yaml", [], unavailable("ide", "server exposes no getDiagnostics or get_file_problems tool"),
                 lsp_label="yaml-language-server")
    assert "editor inspections unavailable (ide): server exposes no getDiagnostics or get_file_problems tool" in out
    assert "<editor-inspections" not in out
