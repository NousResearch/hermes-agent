"""A kept app's routine button (DEV-060), driven through the real authority dispatch.

Synthetic only: the routine is a job in a throwaway home's cron store and no scheduler ticks, so a
run is observed as the run-now cron recorded, never as a launched agent or a delivered message.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest


class _Transport:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


async def _gateway(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from tui_gateway import server

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setattr(server, "_db", None)
    store = SessionStore(home / "sessions", GatewayConfig())
    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False, adapters={},
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _peek_session_state=lambda key: None)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="owner")
    return SimpleNamespace(home=home, authority=authority)


def _connect(gw, *, native=True, operator=True):
    from gateway.session_controls import AuthorityConnection
    identity = {"user_id": "uid:1", "provider": "local", "profile_id": str(gw.home), "instance_id": "owner",
                "native_bootstrap": native}
    transport = _Transport()
    return SimpleNamespace(connection=AuthorityConnection(gw.authority, transport, identity, operator=operator),
                           transport=transport)


async def _call(peer, method, params):
    from tui_gateway.ws import _dispatch_request
    reply = await _dispatch_request(peer.connection, {"jsonrpc": "2.0", "id": 1, "method": method,
                                                      "params": params}, method, peer.transport)
    return reply.get("result"), (reply.get("error") or {}).get("message")


def _setup_app_and_routine():
    from cron.jobs import create_job
    from hermes_cli import kept_apps
    app = kept_apps.keep_app(title="Tracker", html="<p>t</p>", upkeep="stateful", network=False)
    job = create_job(prompt="Summarize open issues", schedule="every 1h", name="issue digest", deliver="local")
    return app["id"], job["id"]


@pytest.mark.asyncio
async def test_owner_approves_runs_once_and_every_pin_refuses_drift(tmp_path, monkeypatch):
    from cron.jobs import get_job, pause_job, remove_job, resume_job, update_job
    from hermes_cli import kept_apps
    gw = await _gateway(tmp_path, monkeypatch)
    owner = _connect(gw)
    app_id, job_id = _setup_app_and_routine()

    instructions = "Summarize open issues. " * 25 + "Include closed issues too."
    update_job(job_id, {"prompt": instructions})
    preview, err = await _call(owner, "apps.routine.preview", {"id": app_id, "routine": job_id})
    assert preview["routine"]["prompt"] == instructions
    assert err is None and preview["routine"]["destination"] == "local" and preview["agent"] == str(gw.home)
    bind = {"id": app_id, "routine": job_id, "label": "Digest now", "fingerprint": preview["fingerprint"],
            "app_revision": preview["app_revision"]}
    # An approval of something other than what was shown is refused.
    assert (await _call(owner, "apps.routine.bind", {**bind, "fingerprint": "0" * 64}))[1] == "routine_changed"
    got, err = await _call(owner, "apps.routine.bind", bind)
    binding = got["binding"]["id"]
    run = {"id": app_id, "binding": binding, "request_id": "click-0001"}

    # Only the pinned button: no prompt, destination or other value rides along.
    assert (await _call(owner, "apps.routine.run", {**run, "extra_prompt": "rm -rf"}))[1] == "invalid_params"
    assert get_job(job_id).get("manual_run_at") is None

    first, err = await _call(owner, "apps.routine.run", run)
    assert err is None and first["receipt"]["repeated"] is False
    stamped = get_job(job_id)["manual_run_at"]
    assert stamped and get_job(job_id)["manual_run_prompt"] is None
    again, _ = await _call(owner, "apps.routine.run", run)  # a double click / resent frame
    assert again["receipt"]["repeated"] is True and again["receipt"]["id"] == first["receipt"]["id"]
    assert get_job(job_id)["manual_run_at"] == stamped
    assert (await _call(owner, "apps.routine.run", {**run, "request_id": "click-0002"}))[1] == "run_pending"

    # Each drift refuses the run and shows on the button's status.
    update_job(job_id, {"manual_run_at": None})
    monkeypatch.setattr(kept_apps, "ROUTINE_RUN_COOLDOWN_MS", 0)
    update_job(job_id, {"deliver": "telegram"})
    listed, _ = await _call(owner, "apps.routine.list", {"id": app_id})
    assert listed["bindings"][0]["status"] == "routine_changed"
    assert (await _call(owner, "apps.routine.run", {**run, "request_id": "click-0003"}))[1] == "routine_changed"
    update_job(job_id, {"deliver": "local"})
    pause_job(job_id)
    assert (await _call(owner, "apps.routine.run", {**run, "request_id": "click-0004"}))[1] == "routine_paused"
    assert get_job(job_id)["enabled"] is False  # the refusal did not resume the schedule
    resume_job(job_id)
    app_meta = tmp_path / ".hermes" / "apps" / app_id / "app.json"
    app_meta.write_text(app_meta.read_text().replace('"revision": 1', '"revision": 2'))  # a page update
    assert (await _call(owner, "apps.routine.run", {**run, "request_id": "click-0005"}))[1] == "app_changed"
    remove_job(job_id)
    assert (await _call(owner, "apps.routine.run", {**run, "request_id": "click-0006"}))[1] == "routine_deleted"


@pytest.mark.asyncio
async def test_non_owner_connections_are_refused_before_any_read(tmp_path, monkeypatch):
    from cron.jobs import get_job
    from hermes_cli import kept_apps
    from tui_gateway import server
    gw = await _gateway(tmp_path, monkeypatch)
    app_id, job_id = _setup_app_and_routine()
    preview = kept_apps.preview_routine(app_id, job_id, agent=str(gw.home))
    binding = kept_apps.bind_routine(app_id, job_id, label="Digest", fingerprint=preview["fingerprint"],
                                     app_revision=preview["app_revision"], agent=str(gw.home))
    run = {"id": app_id, "binding": binding["id"], "request_id": "click-0001"}
    for peer in (_connect(gw, operator=False), _connect(gw, native=False)):
        for method, params in (("apps.routine.run", run), ("apps.routine.list", {"id": app_id}),
                               ("apps.routine.preview", {"id": app_id, "routine": job_id})):
            assert (await _call(peer, method, params))[1] == "permission_denied"
    assert get_job(job_id).get("manual_run_at") is None
    # No ungated twin: the legacy sidecar does not serve these verbs at all.
    assert not [name for name in server._methods if name.startswith("apps.routine.")]
    # A button approved for one agent does not run in another's.
    with pytest.raises(kept_apps.RoutineRefused, match="another agent"):
        kept_apps.run_routine(app_id, binding["id"], request_id="click-0002", agent="/elsewhere")


@pytest.fixture
def issue_receiver(monkeypatch):
    """A disposable loopback issues endpoint named as the synthetic rig's receiver. Records every
    POST; ``mode`` switches it to answer normally, drop the reply, or redirect."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = SimpleNamespace(hits=[], mode="ok")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.hits.append({"path": self.path, "auth": self.headers.get("Authorization"), **body})
            if state.mode == "drop":  # filed, but the reply never arrives
                self.close_connection = True
                self.connection.shutdown(2)
                return
            if state.mode == "redirect":
                self.send_response(307)
                self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            n = len(state.hits)
            reply = json.dumps({"number": n, "html_url": f"javascript:alert({n})"}).encode()
            self.send_response(201)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.api = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setenv("HERMES_KEPT_APPS_TEST_ISSUE_API", state.api)
    yield state
    httpd.shutdown()


@pytest.mark.asyncio
async def test_issue_button_files_at_most_one_issue_at_the_owner_destination(tmp_path, monkeypatch,
                                                                             issue_receiver):
    import asyncio
    gw = await _gateway(tmp_path, monkeypatch)
    owner = _connect(gw)
    app_id, _ = _setup_app_and_routine()
    bind = {"id": app_id, "label": "File issue", "repo": "acme/tracker", "app_revision": 1}
    # The page cannot pick the host: there is no destination field, and the repo is owner/name.
    assert (await _call(owner, "apps.issue.bind", {**bind, "api": "https://evil.example"}))[1] == "invalid_params"
    assert (await _call(owner, "apps.issue.bind", {**bind, "repo": "../x"}))[1] == "destination_refused"
    got, err = await _call(owner, "apps.issue.bind", bind)
    assert err is None and got["binding"]["api"] == issue_receiver.api
    binding = got["binding"]["id"]
    listed, _ = await _call(owner, "apps.issue.list", {"id": app_id})
    assert listed["bindings"][0]["status"] == "ready" and listed["filed"] == [] and issue_receiver.hits == []

    run = {"id": app_id, "binding": binding, "title": "Crash on save", "body": "from Tracker",
           "request_id": "click-0001"}
    (a, _), (b, _) = await asyncio.gather(_call(owner, "apps.issue.file", run),
                                          _call(owner, "apps.issue.file", run))
    assert sorted([a["receipt"]["repeated"], b["receipt"]["repeated"]]) == [False, True]
    assert a["receipt"]["number"] == b["receipt"]["number"] == 1 and a["receipt"]["status"] == "filed"
    assert a["receipt"]["url"] == ""  # only a github.com issue link is ever kept
    assert [(h["path"], h["title"], h["auth"]) for h in issue_receiver.hits] == [
        ("/repos/acme/tracker/issues", "Crash on save", None)]
    assert (await _call(owner, "apps.issue.file", {**run, "request_id": "click-0002",
                                                     "repo": "x/y"}))[1] == "invalid_params"
    for peer in (_connect(gw, operator=False), _connect(gw, native=False)):
        for method, params in (("apps.issue.file", {**run, "request_id": "click-0003"}),
                               ("apps.issue.bind", bind), ("apps.issue.list", {"id": app_id})):
            assert (await _call(peer, method, params))[1] == "permission_denied"
    assert len(issue_receiver.hits) == 1
    await _call(owner, "apps.issue.unbind", {"id": app_id, "binding": binding})
    assert (await _call(owner, "apps.issue.file", {**run, "request_id": "click-0004"}))[1] == "not_approved"
    listed, _ = await _call(owner, "apps.issue.list", {"id": app_id})
    assert listed["bindings"] == [] and [r["number"] for r in listed["filed"]] == [1]


@pytest.mark.asyncio
async def test_ambiguous_issue_failures_never_send_the_same_confirmation_twice(tmp_path, monkeypatch,
                                                                               issue_receiver):
    from hermes_cli import kept_apps
    gw = await _gateway(tmp_path, monkeypatch)
    owner = _connect(gw)
    app_id, _ = _setup_app_and_routine()
    binding = kept_apps.bind_issue_button(app_id, label="File", repo="acme/t", app_revision=1,
                                          agent=str(gw.home))["id"]
    run = {"id": app_id, "binding": binding, "title": "T", "request_id": "click-0001"}
    assert (await _call(owner, "apps.issue.file", {**run, "body": "x" * 4001}))[1] == "invalid_params"
    assert issue_receiver.hits == []  # overlong is refused, never truncated and sent

    issue_receiver.mode = "drop"
    first, _ = await _call(owner, "apps.issue.file", run)
    assert first["receipt"]["status"] == "unknown" and first["receipt"]["number"] is None
    issue_receiver.mode = "ok"
    again, _ = await _call(owner, "apps.issue.file", run)  # retry of the same confirmation
    assert again["receipt"]["repeated"] is True and len(issue_receiver.hits) == 1

    issue_receiver.mode = "redirect"
    moved, _ = await _call(owner, "apps.issue.file", {**run, "request_id": "click-0002"})
    assert moved["receipt"]["status"] == "unknown" and len(issue_receiver.hits) == 2  # not followed
