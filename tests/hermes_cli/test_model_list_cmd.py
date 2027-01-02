"""``hermes model --list`` prints a provider catalog without a TTY."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading

import pytest

from hermes_cli.main import main


def _run(monkeypatch, capsys, argv):
    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit) as exc:
        main()
    out = capsys.readouterr()
    return exc.value.code, out.out, out.err


def test_model_list_prints_catalog_and_marks_configured_default(monkeypatch, capsys):
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        "model:\n  provider: gemini\n  default: gemini-2.5-flash\n", encoding="utf-8")
    monkeypatch.setattr("hermes_cli.model_list_cmd.provider_model_ids",
                        lambda provider, force_refresh=False: ["gemini-3-flash-preview", "gemini-2.5-flash"])

    code, out, _ = _run(monkeypatch, capsys, ["model", "--list", "--json"])
    assert code == 0
    assert json.loads(out) == {"schema_version": 1, "provider": "gemini", "current": "gemini-2.5-flash",
                               "models": ["gemini-3-flash-preview", "gemini-2.5-flash"]}

    code, out, _ = _run(monkeypatch, capsys, ["model", "--list"])
    assert code == 0
    assert "  * gemini-2.5-flash" in out and "    gemini-3-flash-preview" in out


def test_model_list_asks_only_the_named_endpoint(monkeypatch, capsys):
    """``--provider`` on either side of ``model`` names the endpoint; its own server supplies the list, afresh with
    ``--refresh``, and the main provider's server is never contacted. The main default is not marked."""
    served, asked = ["served-a", "served-b"], []

    class Models(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            body = json.dumps({"data": [{"id": model} for model in served]}).encode()
            self.send_response(200 if self.path.endswith("/v1/models") else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        f"model:\n  provider: custom\n  base_url: http://127.0.0.1:{server.server_port}/main/v1\n  default: served-a\n"
        "custom_providers:\n"
        f"  - {{name: Lab, base_url: 'http://127.0.0.1:{server.server_port}/lab/v1', api_key: local-key}}\n", encoding="utf-8")
    try:
        for argv in (["model", "--list", "--json", "--provider", "custom:lab"],
                     ["--provider", "custom:lab", "model", "--list", "--json"]):
            code, out, err = _run(monkeypatch, capsys, argv)
            assert code == 0, err
            assert json.loads(out) == {"schema_version": 1, "provider": "custom:lab", "current": None,
                                       "models": ["served-a", "served-b"]}
        served.append("served-c")
        code, out, _ = _run(monkeypatch, capsys, ["model", "--list", "--json", "--provider", "custom:lab", "--refresh"])
        assert (code, json.loads(out)["models"]) == (0, ["served-a", "served-b", "served-c"])
        assert {path.split("/")[1] for path in asked} == {"lab"}, asked
    finally:
        server.shutdown()
        server.server_close()

    code, out, err = _run(monkeypatch, capsys, ["model", "--list", "--provider", "no-such-provider"])
    assert (code, out) == (1, "") and "Unknown provider 'no-such-provider'" in err
