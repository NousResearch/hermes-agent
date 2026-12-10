"""``hermes cloud transfer``: the copy to a cloud agent and the create of a new one.

The copy runs against the real ``/api/ops/transfer/chunk`` route served over HTTP; the create
against a real HTTP server standing in for Nous Portal. Only the machine-pass mint is replaced.
"""

import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.waiting import wait_until


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def cloud_agent(tmp_path, monkeypatch):
    """The real transfer routes on 127.0.0.1. The first machine pass is refused (it expired), and
    the upload loses its tail once, as a cloud agent that restarted mid-copy would."""
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    from hermes_cli.web_routers import transfer as routes

    home = tmp_path / "cloud"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    seen = {"chunks": 0, "tokens": []}
    app = FastAPI()
    app.include_router(routes.router)

    @app.middleware("http")
    async def _gate(request: Request, call_next):
        token = request.headers.get("authorization", "")
        seen["tokens"].append(token)
        if token == "Bearer pass-1":
            return JSONResponse({"detail": "expired"}, status_code=401)
        seen["chunks"] += 1
        if seen["chunks"] == 3:
            (upload,) = (home / "backups").glob("transfer-upload-*.zip")
            with upload.open("r+b") as handle:
                handle.truncate(1024)
        return await call_next(request)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off", log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started or not thread.is_alive(), timeout=15, what="cloud agent serving")
    yield f"http://127.0.0.1:{port}", home, seen
    server.should_exit = True
    thread.join(timeout=10)


def test_the_copy_survives_an_expired_pass_and_a_lost_tail(cloud_agent, tmp_path, monkeypatch):
    from hermes_cli.cloud_agents import transfer

    url, home, _seen = cloud_agent
    minted: list[str] = []

    def mint(agent_id, rejected=""):
        minted.append(rejected)
        return {"access_token": f"pass-{len(minted)}"}

    monkeypatch.setattr(transfer.agents, "mint_agent_token", mint)
    monkeypatch.setattr(transfer, "CHUNK_BYTES", 1024)
    archive = tmp_path / "backup.zip"
    archive.write_bytes(os.urandom(5000))

    size, upload_id = transfer.copy_archive(transfer.AgentDashboard("a1", url), archive, lambda _f: None,
                                            sleep=lambda _s: None)

    assert size == 5000
    assert (home / "backups" / f"transfer-upload-{upload_id}.zip").read_bytes() == archive.read_bytes()
    assert minted == ["", "pass-1"]  # the refused pass is named, so it is never handed back


class _Portal(ThreadingHTTPServer):
    creates: list
    reads: int


@pytest.fixture
def portal():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server = self.server
            server.reads += 1
            ready = server.reads >= 2
            self._send(200, {"agent": {"id": "a1", "name": "vps", "status": "RUNNING" if ready else "PROVISIONING",
                                       "dashboardUrl": "https://a1.example" if ready else None}})

        def do_POST(self):
            server = self.server
            server.creates.append({"key": self.headers.get("Idempotency-Key"),
                                   "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
            if len(server.creates) == 1:  # the first answer was lost; the create is still running
                self._send(409, {"error": "create_in_progress", "error_description": "still running"})
            else:
                self._send(202, {"agent": {"id": "a1", "name": "vps", "status": "PROVISIONING", "dashboardUrl": None}})

        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = _Portal(("127.0.0.1", 0), Handler)
    server.creates, server.reads = [], 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()


def test_a_retried_create_reuses_its_key_and_waits_for_the_dashboard(portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, transfer
    from hermes_cli.cloud_agents.portal import Session

    session = Session("install-token", f"http://127.0.0.1:{portal.server_address[1]}")
    monkeypatch.setattr(accounts, "session_for", lambda _account: (object(), session))
    relisted: list = []
    monkeypatch.setattr(transfer.machines, "relist", lambda *args: relisted.append(args))

    agent = transfer.create_and_wait("vps", lambda _line: None, sleep=lambda _s: None)

    assert agent["dashboardUrl"] == "https://a1.example" and agent["status"] == "RUNNING"
    assert [c["body"] for c in portal.creates] == [{"name": "vps"}, {"name": "vps"}]
    assert portal.creates[0]["key"] and portal.creates[0]["key"] == portal.creates[1]["key"]
    assert len(relisted) == 1  # saved for Desktop, and listed so its pass can be minted


def test_the_backup_a_transfer_sends_carries_every_job_paused(tmp_path, monkeypatch):
    """A cloud agent older than the restore's own ``--routines-paused`` restores jobs as they are,
    so the archive itself must never carry a runnable copy; this machine keeps running its own."""
    import zipfile

    from cron import jobs as cron_jobs
    from hermes_cli.cloud_agents import transfer

    home = tmp_path / ".hermes"
    (home / "profiles" / "work").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model: {}\n")
    for store in (home, home / "profiles" / "work"):
        with cron_jobs.use_cron_store(store):
            cron_jobs.create_job("say hi", "every 1h", name=f"hourly-{store.name}")

    archive, paused = transfer.back_up(lambda _line: None)

    assert paused == 2
    with zipfile.ZipFile(archive) as zf:
        for member in ("cron/jobs.json", "profiles/work/cron/jobs.json"):
            (job,) = json.loads(zf.read(member))["jobs"]
            assert job["enabled"] is False and job["state"] == "paused"
    for store in (home, home / "profiles" / "work"):
        with cron_jobs.use_cron_store(store):
            assert [j["state"] for j in cron_jobs.list_jobs(include_disabled=True)] == ["scheduled"]


def test_a_restore_that_may_finish_on_a_second_run_lists_only_its_skipped_files_and_says_so(
        tmp_path, monkeypatch, capsys, install_memory_provider):
    """The text a failed transfer shows is the import's skipped files, not the guidance lines printed
    after them, and says that running the transfer again may finish a restore that installed memory
    provider plugins."""
    import zipfile
    from argparse import Namespace
    from pathlib import Path

    from hermes_cli.backup import run_import
    from hermes_cli.cloud_agents.transfer import failure_text

    home = tmp_path / "cloud"
    (home / ".hermes").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setattr(Path, "home", lambda: home)
    provider = install_memory_provider(tmp_path / "source", ".probemem") / "__init__.py"
    archive = tmp_path / "transfer.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "memory:\n  provider: probemem\n")
        zf.writestr("plugins/probemem/__init__.py", provider.read_text(encoding="utf-8"))
        zf.writestr("_external/.probemem/marker.txt", "marker\n")
    assert run_import(Namespace(zipfile=str(archive), force=True)) == 1

    text = failure_text(capsys.readouterr().out.splitlines()[-40:]).splitlines()

    assert text[0] == "Warnings (1 files skipped):"
    assert text[1].startswith("_external/.probemem/marker.txt: left out because no memory provider installed")
    assert text[2:] == [_RETRY_FINISHES]


_RETRY_FINISHES = ("Run the transfer again: this run installed memory provider plugins, and the next run may "
                   "restore these files.")


@pytest.mark.parametrize("closing, retry_finishes", [
    (["  hermes -p default import --force -- /b.zip", "Run the same import again; it may restore them."], True),
    (["  hermes -p default import --force -- /b.zip",
      "Fix the cause for the other 1, then run the same import again; it may restore the 1 left out for now."], False),
    (["Import incomplete: 2 file(s) were not restored (see Warnings above). Fix the cause and re-run the import."],
     False),
    (["Run the same import again; it may restore them.",
      "Import incomplete: 2 file(s) were not restored (see Warnings above). Fix the cause and re-run the import."],
     False),
    (["  hermes -p default import --force -- /b.zip", "Run the same import again; it may restore them.", "", ""], True),
], ids=["only-files-a-second-run-restores", "other-problems-too", "no-second-run", "the-line-before-the-last",
        "trailing-blank-lines"])
def test_a_failed_transfer_says_a_retry_finishes_it_only_when_nothing_else_went_wrong(closing, retry_finishes):
    """Running the transfer again may finish it only when the import's closing line (its last
    non-empty line) says every file it left out may be restored by that second run; the same text
    anywhere else in the log does not count. Otherwise the failure text is the import's own list."""
    from hermes_cli.cloud_agents.transfer import failure_text

    warnings = ["  Warnings (2 files skipped):", "  a: [Errno 13] Permission denied",
                "  _external/.m/b: left out because no memory provider installed when this import started declares "
                "this path; this import installed memory provider plugin 'm', so running the same import again may "
                "restore this file", ""]

    text = failure_text([*warnings, *closing]).splitlines()

    assert text[:3] == [line.strip() for line in warnings[:3]]
    assert text[3:] == ([_RETRY_FINISHES] if retry_finishes else [])
