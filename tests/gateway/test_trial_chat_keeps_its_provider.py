"""A chat started on the free trial leaves it once, for the first default the user connects, and then keeps its
provider; a model picked in it holds. A real gateway, the endpoints and the trial service on loopback."""
import asyncio
import base64
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until

pytestmark = pytest.mark.platforms("linux")


class _Endpoint(Model):
    def do_POST(self):
        self.server.keys.add(self.headers["Authorization"])
        super().do_POST()

    def do_GET(self):
        body = json.dumps({"data": [{"id": self.server.model}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def _endpoints():
    """The trial service and three endpoints, two of them serving a model of the trial's own name."""
    models = {"trial": "nous/welcome", "private": "nous/welcome", "office": "nous/welcome", "third": "third-model"}
    peers = {name: ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint) for name in models}
    for name, peer in peers.items():
        peer.model, peer.requests, peer.keys = models[name], [], set()
        peer.url = f"http://127.0.0.1:{peer.server_port}/v1"
        threading.Thread(target=peer.serve_forever, daemon=True).start()
    try:
        yield peers
    finally:
        for peer in peers.values():
            peer.shutdown()
            peer.server_close()


def _guest():
    """A claimed trial whose inference token is still good, so nothing calls the account service."""
    part = lambda claims: base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    token = ".".join((part({"alg": "none"}), part({"exp": int(time.time()) + 86400, "scope": "inference:invoke",
                                                   "account_tier": "anonymous"}), "sig"))
    return {"version": 1, "providers": {"nous": {
        "auth_method": "anonymous", "account_tier": "anonymous", "anon_token": "anon_test", "welcome_claim": True,
        "access_token": token, "scope": "inference:invoke", "expires_at": "2099-01-01T00:00:00+00:00"}}}


def _seed_replaced_pick(home, peer):
    """The one chat as an earlier build left it once a default had replaced its ``/model`` pick of *peer*:
    still marked, and the pick still in its policy."""
    with sqlite3.connect(home / "state.db") as db:
        [(key, raw)] = db.execute("SELECT key, value FROM state_meta WHERE key LIKE '%policy%'").fetchall()
        policy = (receipt := json.loads(raw))["policy"]
        config = json.loads(policy["config_json"])
        assert config["follow_adopted"] is True and policy["config_secret_ref"] is None
        config["model"] = {"provider": "private", "default": peer.model, "base_url": peer.url,
                           "selection_profile": ["", ""]}
        policy.update(model=peer.model, config_json=json.dumps(config))
        db.execute("UPDATE state_meta SET value=? WHERE key=?", (json.dumps(receipt), key))
        db.execute("UPDATE sessions SET model=?", (peer.model,))


def _replay(tmp_path, before, after, *, replaced_pick=False, claimed=True, **launch):
    """Run the steps *before* and *after* a gateway restart: ``"default <endpoint> [unnamed]"``, ``"<chat> pick <endpoint>"``
    or ``"<chat> <message>"``. Unless *claimed*, the trial is claimed only at the restart. *launch* is what every chat is created with. Returns the messages each endpoint was
    sent, in order, once it is known that each received its own key alone."""
    root, home, user = Path(__file__).resolve().parents[2], tmp_path / "state", tmp_path / "user"
    home.mkdir(mode=0o700)
    user.mkdir()

    def claim():
        (home / "auth.json").write_text(json.dumps(_guest()), encoding="utf-8")
    if claimed:
        claim()
    chats = {}

    def configure(peers, default=None, model=None):
        # As the custom endpoint page saves them; "Use for new chats" also names one in ``model:``.
        providers = {name: {"name": name, "base_url": peer.url, "model": peer.model, "key_env": "ENDPOINT_KEY"}
                     for name, peer in peers.items() if name != "trial"}
        route = {"provider": default, "default": peers[default].model, "base_url": peers[default].url} if default else {}
        if model == "unnamed":  # as a sign-in that names a provider and no model leaves it
            del route["default"]
        (home / "config.yaml").write_text(json.dumps({
            "gateway": {"multiplex_profiles": False}, "auxiliary": {"title_generation": {"enabled": False}},
            "providers": providers, "model": route}), encoding="utf-8")

    async def drive(desc, peers, steps):
        async with websocket(home, desc) as ws:
            async def call(method, **params):
                reply = await rpc(ws, method, **params)
                assert "result" in reply, reply
                return reply["result"]

            for chat, *step in map(str.split, steps):
                if chat == "default":
                    configure(peers, *step)
                    continue
                if chat not in chats:
                    created = await call("session.create", source="gui", request_id=chat, toolsets=[], **launch)
                    chats[chat] = created["session_id"]
                now = await call("session.resume", session_id=chats[chat])
                if step[0] == "pick":
                    await call("session.mutate", session_id=chats[chat], request_id=chat, operation="model",
                               payload={"model": peers[step[1]].model, "provider": step[1].replace("trial", "nous")},
                               expected_revision=now["revision"], expected_generation=now["execution_generation"])
                    continue
                await call("prompt.submit", session_id=chats[chat], input_id=step[0], text=step[0])

                def settled():
                    with sqlite3.connect(home / "state.db") as db:
                        return ("terminal",) in db.execute(
                            "SELECT status FROM session_admissions WHERE request_id=?", (step[0],)).fetchall()
                await async_wait_until(settled, timeout=40, what=f"{step[0]} terminal")

    with _endpoints() as peers:
        configure(peers)
        env = child_env()
        env.update(HOME=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root), PYTHONUNBUFFERED="1",
                   ENDPOINT_KEY="endpoint-key", HERMES_EXTRA_WELCOME_HOSTS="127.0.0.1",
                   NOUS_INFERENCE_BASE_URL=peers["trial"].url)
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(drive(desc, peers, before))
        if replaced_pick:
            _seed_replaced_pick(home, peers["private"])
        claim()
        with daemon(root, home, env, barrier=False) as (_, desc):
            asyncio.run(drive(desc, peers, after))
        for name in ("private", "office", "third"):
            assert peers[name].keys <= {"Bearer endpoint-key"}, name
            assert not peers[name].requests or peers[name].requests[-1]["model"] == peers[name].model, name
        return {name: [next(m["content"] for m in reversed(r["messages"]) if m["role"] == "user")
                       for r in peer.requests] for name, peer in peers.items()}


def test_a_trial_chat_leaves_the_trial_once_and_a_pick_in_it_holds(tmp_path):
    """Picking the trial's own model on the trial (``free``) is not a way off it: that chat still moves once. Picked
    after a default took the chat (``back``), it holds. A default naming no model yet does not settle ``late``."""
    sent = _replay(tmp_path, [
        "plain p1", "free f1", "free pick trial", "free f2", "picked k1", "picked pick private", "picked k2",
        "back b1", "late l1", "default office", "back pick trial", "back b2", "plain p2", "free f3", "picked k3",
        "default third", "back b3", "plain p3", "free f4", "picked k4",
    ], ["plain p5", "free f5", "picked k5", "back b4", "default third unnamed", "late l2", "default third", "late l3"])
    assert sent == {"trial": ["p1", "f1", "f2", "k1", "b1", "l1", "b2", "b3", "b4"], "private": ["k2", "k3", "k4", "k5"],
                    "office": ["p2", "f3", "p3", "f4", "p5", "f5"], "third": ["l2", "l3"]}


def test_a_pick_an_earlier_build_already_replaced_stays_replaced(tmp_path):
    """Both endpoints serve one model name, so the model the chat last ran does not say which it was on."""
    sent = _replay(tmp_path, ["chat c1", "default office"], ["chat c2", "default third", "chat c3"], replaced_pick=True)
    assert sent == {"trial": ["c1"], "private": [], "office": ["c2", "c3"], "third": []}


def test_a_key_given_at_launch_never_reaches_the_default_the_chat_moves_to(tmp_path):
    sent = _replay(tmp_path, ["chat c1", "default third", "chat c2"], ["chat c3"], provider="nous", api_key="launch-key")
    assert sent == {"trial": ["c1"], "private": [], "office": [], "third": ["c2", "c3"]}


def test_a_chat_begun_with_no_provider_that_the_trial_then_answered_takes_the_first_default(tmp_path):
    sent = _replay(tmp_path, ["chat c1"], ["chat c2", "default office", "chat c3", "default third", "chat c4"],
                   claimed=False)
    assert sent == {"trial": ["c2"], "private": [], "office": ["c3", "c4"], "third": []}
