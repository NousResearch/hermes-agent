"""Text typed for a downloaded local model never reaches the user's outside ``providers.custom`` endpoint.

A real ``tui_gateway`` process against two servers that record every request body. The assertions read what the
outside endpoint received, not which model a chat claims to run."""
import json
import queue
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.fixtures.child_env import hermes_child_env
from tests.fixtures.local_and_custom_servers import HOLD, QWEN, REMOTE_MODEL, SPARK, OwnServer, StandIns

ROOT = Path(__file__).resolve().parents[2]


class _Tui:
    """One ``tui_gateway`` process: the app as it was started, restarted by building another."""

    def __init__(self, home: Path, entry: tuple[str, ...] = ("-m", "tui_gateway.entry")):
        env = hermes_child_env(("PATH", "LANG", "TZ"))
        user = str(home.parent / "user")
        env.update(HOME=user, USERPROFILE=user, HERMES_HOME=str(home), PYTHONPATH=str(ROOT),
                   PYTHONUNBUFFERED="1")
        self.proc = subprocess.Popen([sys.executable, *entry], cwd=ROOT, env=env, text=True,
                                     encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=1)
        self.lines, self.events, self.count = queue.Queue(), [], 0
        threading.Thread(target=lambda: [self.lines.put(line) for line in self.proc.stdout], daemon=True).start()

    def _read(self, deadline: float) -> dict:
        while time.monotonic() < deadline:
            try:
                return json.loads(self.lines.get(timeout=1))
            except (queue.Empty, ValueError):
                continue
        raise AssertionError(f"timed out; last events: {[e.get('params', {}).get('type') for e in self.events[-8:]]}")

    def call(self, method: str, **params) -> dict:
        self.count += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.count, "method": method, "params": params}) + "\n")
        deadline = time.monotonic() + 90
        while (message := self._read(deadline)).get("id") != self.count:
            self.events.append(message)
        return message

    def send(self, sid: str, text: str) -> None:
        reply = self.call("prompt.submit", session_id=sid, text=text)
        assert "result" in reply, reply

    def reply(self) -> dict:
        """The next finished turn's payload."""
        return self.event("message.complete")

    def event(self, kind: str) -> dict:
        """The next event of *kind*. The ones before it are dropped: a later wait is for something newer."""
        deadline = time.monotonic() + 90
        while True:
            for index, event in enumerate(self.events):
                if (event.get("params") or {}).get("type") == kind:
                    del self.events[:index + 1]
                    return event["params"]["payload"]
            self.events.append(self._read(deadline))

    def turn(self, sid: str, text: str) -> dict:
        self.send(sid, text)
        return self.reply()

    def finished_turn(self, sid: str, text: str) -> dict:
        """``turn``, and the chat is idle again. The reply is sent before that: a pick made in between is only
        queued for the next message, one made from here on is carried out or refused at once."""
        reply = self.turn(sid, text)
        while self.event("session.info").get("running") is not False:
            pass
        return reply

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait(timeout=10)


@pytest.fixture
def rig(tmp_path):
    home = tmp_path / "state"  # not <HOME>/.hermes: the test guard protects a user's own root
    home.mkdir()
    (tmp_path / "user").mkdir()
    servers, apps = StandIns(home), []

    def start(*entry):
        apps.append(_Tui(home, entry) if entry else _Tui(home))
        return apps[-1]
    yield servers, start
    for app in apps:
        app.close()
    servers.close()


def _forget_origin(home: Path) -> None:
    """The rows as a build before the stored origin wrote them."""
    with sqlite3.connect(home / "state.db") as db:
        for sid, text in db.execute("SELECT id, model_config FROM sessions").fetchall():
            config = json.loads(text or "{}")
            for record in (config, config.get("_context_route") or {}):
                record.pop("route_origin", None)
            db.execute("UPDATE sessions SET model_config=? WHERE id=?", (json.dumps(config), sid))


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("server", ["stopped", "moved"])
@pytest.mark.parametrize("default", ["llamacpp", "custom:custom", "old row"])
def test_a_second_local_model_typed_after_the_server_went_away(rig, server, default):
    """*default*: what the profile's default is by the time the app restarts. An old row has no origin: it is
    healed to that default, which is still Local here."""
    servers, start = rig
    servers.config("llamacpp")
    servers.start_local()
    app = start()
    created = app.call("session.create", cols=80)["result"]
    sid, key = created["session_id"], created["stored_session_id"]
    assert app.finished_turn(sid, "hello")["text"] == "answered by local"
    servers.stop_local()
    if server == "moved":
        servers.start_local()

    switched = app.call("config.set", session_id=sid, key="model", value=f"{QWEN} --session")
    app.send(sid, "PRIVATE one")
    # On a stopped server the chat keeps retrying its own model, so there is only a status to wait for.
    first = app.event("message.complete" if server == "moved" else "status.update")
    assert "PRIVATE" not in servers.custom_text()
    if server == "moved":
        assert switched["result"]["value"] == QWEN and first["text"] == "answered by local"
    else:
        assert "local model server" in switched["error"]["message"]
    app.close()

    servers.stop_local()
    servers.start_local()
    if default == "custom:custom":
        servers.config(default)
    elif default == "old row":
        _forget_origin(servers.home)
    app = start()  # the app restarted: only what was stored about the chat is left
    sid = app.call("session.resume", session_id=key, cols=80)["result"]["session_id"]
    app.send(sid, "PRIVATE two")
    while "PRIVATE two" not in servers.local_text():
        assert app.reply()["text"] == "answered by local"
    assert "PRIVATE" not in servers.custom_text()


@pytest.mark.platforms("linux")
def test_local_picked_during_a_reply_keeps_the_next_message_when_the_server_is_off(rig):
    servers, start = rig
    servers.config("custom:custom")
    app = start()
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    app.send(sid, HOLD)
    assert servers.custom.held.wait(60)
    picked = app.call("config.set", session_id=sid, key="model", value=f"{SPARK} --provider llamacpp --session")
    assert picked["result"]["deferred"] is True
    servers.custom.release.set()
    assert app.reply()["text"] == "answered by custom"

    # Not sent anywhere, and still refused when it is sent again.
    for text in ("PRIVATE one", "PRIVATE one again"):
        refused = app.turn(sid, text)
        assert "PRIVATE" not in servers.custom_text()
        assert refused["status"] == "error" and refused["error_surface"]["code"] == "local_runtime_unavailable", refused
        assert "local model server" in refused["text"]

    servers.start_local()
    assert app.turn(sid, "PRIVATE two")["text"] == "answered by local"
    assert "PRIVATE two" in servers.local_text() and "PRIVATE" not in servers.custom_text()


@pytest.mark.platforms("linux")
def test_another_model_picked_after_the_refusal_replaces_the_local_pick(rig):
    servers, start = rig
    servers.config("custom:custom")
    app = start()
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    app.send(sid, HOLD)
    assert servers.custom.held.wait(60)
    app.call("config.set", session_id=sid, key="model", value=f"{SPARK} --provider llamacpp --session")
    servers.custom.release.set()
    app.reply()
    assert app.turn(sid, "for the local model")["status"] == "error"
    app.call("config.set", session_id=sid, key="model", value="qwen3.6-plus --provider custom:custom --session")
    assert app.turn(sid, "for the remote model")["text"] == "answered by custom"


@pytest.mark.platforms("linux")
def test_an_open_chat_does_not_fall_back_when_the_default_became_local(rig):
    servers, start = rig
    servers.config("custom:custom")
    app = start()
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    assert app.turn(sid, "hello")["text"] == "answered by custom"
    servers.config("llamacpp")  # Settings -> Local, with the server off
    for text in ("PRIVATE one", "PRIVATE two"):
        refused = app.turn(sid, text)
        assert "PRIVATE" not in servers.custom_text()
        assert refused["status"] == "error"


@pytest.mark.platforms("linux")
def test_a_queued_local_pick_that_needs_a_confirmation_holds_the_message(rig):
    """The context passed the confirmation limit during the reply, after the pick was accepted."""
    servers, start = rig
    servers.config("custom:custom", confirm_tokens=100)
    servers.start_local()
    app = start()
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    app.send(sid, HOLD)
    assert servers.custom.held.wait(60)
    pick = f"{SPARK} --provider llamacpp --session"
    assert app.call("config.set", session_id=sid, key="model", value=pick)["result"]["deferred"] is True
    servers.custom.release.set()
    app.reply()
    refused = app.turn(sid, "PRIVATE one")
    assert "PRIVATE" not in servers.custom_text()
    assert refused["status"] == "error" and refused["error_surface"]["code"] == "local_pick_pending", refused
    app.call("config.set", session_id=sid, key="model", value=pick, confirm_expensive_model=True)
    assert app.turn(sid, "PRIVATE two")["text"] == "answered by local"
    assert "PRIVATE" not in servers.custom_text()


@pytest.mark.platforms("linux")
def test_a_missing_local_model_says_so_and_any_other_pick_frees_the_chat(rig):
    """The server runs; the picked file was deleted or its name mistyped."""
    servers, start = rig
    servers.config("custom:custom")
    servers.start_local()
    app = start()
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    app.send(sid, HOLD)
    assert servers.custom.held.wait(60)
    app.call("config.set", session_id=sid, key="model", value="no-such-model --provider llamacpp --session")
    servers.custom.release.set()
    app.reply()
    refused = app.turn(sid, "PRIVATE one")
    surface = refused["error_surface"]
    assert (surface["code"], surface["retryable"]) == ("local_model_not_found", False), refused
    assert "no-such-model" in refused["text"] and "not running" not in refused["text"]
    app.call("config.set", session_id=sid, key="model", value=f"{REMOTE_MODEL} --provider custom:custom --session")
    assert app.turn(sid, "for the remote model")["text"] == "answered by custom"
    # Not when it was sent, and not later as part of the chat's history.
    assert "PRIVATE" not in servers.custom_text()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("managed", ["off", "on"])
def test_a_chat_on_an_address_the_user_gave_stays_there(rig, managed):
    """An alias for ``llamacpp`` with an address of its own: as ``--provider llamacpp --base-url`` in the CLI."""
    servers, start = rig
    own = OwnServer()
    try:
        servers.config("custom:custom")
        path = servers.home / "config.yaml"
        config = json.loads(path.read_text())
        config["model_aliases"]["mine"] = {"model": "m1", "provider": "llamacpp", "base_url": own.url}
        path.write_text(json.dumps(config))
        if managed == "on":
            servers.start_local()
        app = start()
        created = app.call("session.create", cols=80)["result"]
        sid, key = created["session_id"], created["stored_session_id"]
        app.call("config.set", session_id=sid, key="model", value="mine --session")
        assert app.turn(sid, "own one")["text"] == "answered by own"
        app.call("config.set", session_id=sid, key="model", value="m2 --session")
        assert app.turn(sid, "own two")["text"] == "answered by own"
        app.close()
        app = start()
        sid = app.call("session.resume", session_id=key, cols=80)["result"]["session_id"]
        assert app.turn(sid, "own three")["text"] == "answered by own"
        assert (own.answered("own one"), own.answered("own two")) == ("m1", "m2")
        assert not any(f"own {n}" in servers.custom_text() + servers.local_text() for n in ("one", "two", "three"))
    finally:
        own.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("route", ["local", "typed", "plain", "entry"])
def test_a_reopened_local_chat_whose_models_are_all_deleted_is_refused(rig, route):
    """The server is off, no model is left and the default is an outside endpoint. The other routes still answer."""
    servers, start = rig
    own = OwnServer()
    try:
        servers.config("custom:custom")
        path = servers.home / "config.yaml"
        config = json.loads(path.read_text())
        config["model_aliases"]["mine"] = {"model": "m1", "provider": "llamacpp", "base_url": own.url}
        config["providers"]["other"] = {"base_url": own.url, "api_key": "own-key", "models": ["m2"]}
        path.write_text(json.dumps(config))
        servers.start_local()
        app = start()
        created = app.call("session.create", cols=80)["result"]
        sid, key = created["session_id"], created["stored_session_id"]
        pick = {"local": f"{SPARK} --provider llamacpp", "typed": "mine", "entry": "m2 --provider custom:other",
                "plain": f"{REMOTE_MODEL} --provider custom:custom"}[route]
        assert "result" in app.call("config.set", session_id=sid, key="model", value=f"{pick} --session")
        mine = {"local": "local", "plain": "custom"}.get(route, "own")
        assert app.turn(sid, "hello")["text"] == f"answered by {mine}"
        app.close()

        servers.stop_local()
        servers.delete_models()
        app = start()
        sid = app.call("session.resume", session_id=key, cols=80)["result"]["session_id"]
        for text in ("PRIVATE one", "PRIVATE two"):
            if route != "local":
                assert app.turn(sid, text)["text"] == f"answered by {mine}"
                continue
            refused = app.turn(sid, text)
            assert "PRIVATE" not in servers.custom_text() + "".join(own.bodies)
            assert refused["status"] == "error" and "local model server" in refused["text"], refused
    finally:
        own.close()


# The app itself, with the first build of a chat put at one exact point of the pick that is being resolved.
_PICK_ORDER = """
import sys, threading
from hermes_cli import model_switch
from tui_gateway import server
order, read, picked = sys.argv.pop(), threading.Event(), threading.Event()
resolve, kwargs, apply, load = (model_switch.switch_model, server._deferred_build_agent_kwargs,
                                server._apply_model_switch, server._load_resume_transcript)

def build_kwargs(*args):
    try:
        return kwargs(*args)
    finally:
        read.set()

def resolve_pick(**kw):
    result = resolve(**kw)
    if order in ("started", "finished") and not read.is_set():
        (sid, session), = server._sessions.items()
        server._start_agent_build(sid, session)
        assert (read if order == "started" else session["agent_ready"]).wait(60)
    return result

def apply_pick(*args, **kw):
    try:
        return apply(*args, **kw)
    finally:
        picked.set()

def load_history(*args, **kw):
    assert picked.wait(60)
    return load(*args, **kw)

model_switch.switch_model = resolve_pick
server._deferred_build_agent_kwargs, server._apply_model_switch = build_kwargs, apply_pick
server._schedule_agent_build = lambda *a, **k: None  # else a 50 ms timer picks the order
if order == "history":
    server._load_resume_transcript = load_history
from tui_gateway.entry import main
main()
"""


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("chat, order", [
    ("new", "not started"), ("new", "started"), ("new", "finished"),
    ("reopened", "not started"), ("reopened", "started"), ("reopened", "finished"), ("reopened", "history")])
def test_an_accepted_pick_is_what_the_next_message_runs_on_whenever_the_agent_is_built(rig, chat, order):
    """*order*: how far the chat's first build is when the pick to local is resolved. *history*: Desktop's reopen,
    whose build starts by itself once the transcript is loaded, here after the pick was answered."""
    servers, start = rig
    servers.config("custom:custom")
    servers.start_local()
    key = ""
    if chat == "reopened":
        app = start()
        created = app.call("session.create", cols=80)["result"]
        key = created["stored_session_id"]
        assert app.turn(created["session_id"], "hello")["text"] == "answered by custom"
        app.close()
    app = start("-c", _PICK_ORDER, order)
    opened = (app.call("session.resume", session_id=key, cols=80, defer_history=order == "history") if key
              else app.call("session.create", cols=80))
    sid = opened["result"]["session_id"]
    picked = app.call("config.set", session_id=sid, key="model", value=f"{SPARK} --provider llamacpp --session")
    assert picked["result"]["value"] == SPARK and not picked["result"]["confirm_required"], picked
    for text in ("PRIVATE one", "PRIVATE two"):
        assert app.turn(sid, text)["text"] == "answered by local"
    assert "PRIVATE" not in servers.custom_text()


_SENT_WHILE_SETTLING = """
import time
from tui_gateway import server
settle, calls = server._settle_unstarted_turn, []

def settle_after_the_next_message(sid, session, *args, **kw):
    calls.append(sid)
    end = time.monotonic() + 60
    while len(calls) == 1 and not session.get("queued_prompt") and time.monotonic() < end:
        time.sleep(0.01)
    return settle(sid, session, *args, **kw)

server._settle_unstarted_turn = settle_after_the_next_message
from tui_gateway.entry import main
main()
"""


@pytest.mark.platforms("linux")
def test_a_message_sent_as_the_refusal_of_the_last_one_appears_is_refused_too(rig):
    """It was queued behind the turn that was still ending, and stayed there without an answer."""
    servers, start = rig
    servers.config("llamacpp")
    app = start("-c", _SENT_WHILE_SETTLING)
    sid = app.call("session.create", cols=80)["result"]["session_id"]
    for text in ("PRIVATE one", "PRIVATE two"):
        refused = app.turn(sid, text)
        assert refused["status"] == "error" and "local model server" in refused["text"], refused
    assert "PRIVATE" not in servers.custom_text()


# The app itself: the switch queued first is held where it can lose a newer pick, until that one was accepted.
_NEWER_PICK_FIRST = """
import sys, threading
from hermes_cli import model_switch
from tui_gateway import server
older, stash, stashed, newer = sys.argv.pop(), server._stash_pending_model_switch, [], threading.Event()

def stash_pick(*args):
    answer = stash(*args)
    stashed.append(answer)
    if len(stashed) == 2:
        newer.set()
    return answer

def after_the_newer_pick(fn):
    def held(*args, **kw):
        if len(stashed) == 1:
            server._emit("test.applying", next(iter(server._sessions)), {})
            assert newer.wait(60)
        return fn(*args, **kw)
    return held

server._stash_pending_model_switch = stash_pick
if older == "reset":
    server._reset_session_model_override = after_the_newer_pick(server._reset_session_model_override)
else:
    model_switch.switch_model = after_the_newer_pick(model_switch.switch_model)
from tui_gateway.entry import main
main()
"""


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("older", ["switch", "reset"])
def test_a_queued_switch_that_finishes_keeps_the_local_pick_accepted_meanwhile(rig, older):
    servers, start = rig
    own = OwnServer()
    try:
        servers.config("custom:custom")
        path = servers.home / "config.yaml"
        config = json.loads(path.read_text())
        config["providers"]["other"] = {"base_url": own.url, "api_key": "own-key", "models": ["m1", "m2"]}
        path.write_text(json.dumps(config))
        servers.start_local()
        app = start("-c", _NEWER_PICK_FIRST, older)
        sid = app.call("session.create", cols=80)["result"]["session_id"]

        def pick(value):
            return app.call("config.set", session_id=sid, key="model", value=value)["result"]
        pick("m1 --provider custom:other --session")
        app.send(sid, HOLD)
        assert own.held.wait(60)
        assert pick("reset" if older == "reset" else "m2 --provider custom:other --session")["deferred"]
        own.release.set()
        assert app.reply()["text"] == "answered by own"

        app.send(sid, "for the older pick")
        app.event("test.applying")
        assert pick(f"{SPARK} --provider llamacpp --session")["deferred"]
        assert app.reply()["text"] == f"answered by {'custom' if older == 'reset' else 'own'}"
        assert app.turn(sid, "PRIVATE one")["text"] == "answered by local"
        assert "PRIVATE" not in servers.custom_text() + "".join(own.bodies)
    finally:
        own.close()
