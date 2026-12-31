"""The terminal app's side of ``tests/gateway/test_changed_custom_address.py``: a real ``tui_gateway`` process."""
import pytest

from tests.fixtures.local_and_custom_servers import OwnServer
from tests.gateway import test_changed_custom_address as gateway_side
from tests.gateway.test_changed_custom_address import _configure, _origin
from tests.tui_gateway import test_local_chat_text_stays_local as local_chat
from tests.waiting import wait_until

rig, two_servers = local_chat.rig, gateway_side.two_servers


def _turn(app, sid, text, *servers):
    """Send *text* and wait for the reply to it: an earlier turn may still owe a ``message.complete`` of its own."""
    app.send(sid, text)
    while not any(server.answered(text) for server in servers):
        app.reply()


def _pick(app, sid, model):
    """``/model`` once the turn before it has ended: until then it only queues, and is resolved at the next message."""
    wait_until(lambda: not app.call("config.set", session_id=sid, key="model", value=f"{model} --session")["result"].get(
        "deferred"), timeout=60, what=f"the pick of {model}")


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("old_server, restart", [("on", False), ("off", False), ("on", True)])
def test_an_open_chat_follows_the_changed_entry(rig, two_servers, old_server, restart):
    (servers, start), (old, new) = rig, two_servers
    servers.config("custom:custom")
    _configure(servers.home, old.url)
    app = start()
    created = app.call("session.create", cols=80)["result"]
    sid, key = created["session_id"], created["stored_session_id"]
    _turn(app, sid, "PRIVATE one", old, new)
    # A pick of its own pins the chat to the address config had, across the change.
    _pick(app, sid, "m2")
    _configure(servers.home, new.url, "new-key")
    _turn(app, sid, "PRIVATE two", old, new)
    assert old.answered("PRIVATE two") == "m2" and _origin(servers.home, key) is None
    if old_server == "off":
        old.close()
    if restart:
        app.close()
        app = start()
        sid = app.call("session.resume", session_id=key, cols=80)["result"]["session_id"]
    _pick(app, sid, "m1")
    _turn(app, sid, "PRIVATE three", old, new)
    assert (new.answered("PRIVATE three"), new.last_key) == ("m1", "new-key")
    assert not old.answered("PRIVATE three")


@pytest.mark.platforms("linux")
def test_a_typed_address_ignores_the_changed_entry(rig, two_servers):
    (servers, start), (entry, moved) = rig, two_servers
    own = OwnServer()
    try:
        servers.config("custom:custom")
        _configure(servers.home, entry.url, model_aliases={"mine": {"model": "m3", "provider": "custom", "base_url": own.url}})
        app = start()
        created = app.call("session.create", cols=80)["result"]
        sid, key = created["session_id"], created["stored_session_id"]
        _pick(app, sid, "mine")
        _turn(app, sid, "PRIVATE one", own, entry, moved)
        _configure(servers.home, moved.url)
        _pick(app, sid, "m2")
        _turn(app, sid, "PRIVATE two", own, entry, moved)
        app.close()
        app = start()
        sid = app.call("session.resume", session_id=key, cols=80)["result"]["session_id"]
        _pick(app, sid, "m1")
        _turn(app, sid, "PRIVATE three", own, entry, moved)
        assert [own.answered(t) for t in ("PRIVATE one", "PRIVATE two", "PRIVATE three")] == ["m3", "m2", "m1"]
        assert not entry.bodies and not moved.bodies
    finally:
        own.close()
