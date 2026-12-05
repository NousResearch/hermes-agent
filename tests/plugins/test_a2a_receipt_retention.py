"""Journal-only controls, separate from the real gateway and restart witnesses."""
import pytest

from plugins.platforms.a2a import protocol, receipts, tools


def test_sender_cap_is_per_route_and_cached_expiry_does_not_make_a_call(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(receipts, "ROUTE_CAP", 1)
    now = [1700000000]
    monkeypatch.setattr(receipts, "_now", lambda: now[0])
    route_a = ["one", "unused", "unused", "", ""]
    route_b = ["two", "unused", "unused", "", ""]
    ref = receipts.reference("first", "ctx", "one")
    other = receipts.reference("next", "ctx", "two")
    assert receipts.reserve("out", ref, route_a, "one")[0]
    receipts.finish("out", ref, protocol.STATE_COMPLETED, "public cached reply")
    now[0] += receipts.RETENTION_SECONDS + 1
    receipts.maintain()

    def unexpected_probe(*_args, **_kwargs):
        pytest.fail("reading an expired local terminal called a peer")

    monkeypatch.setattr(tools, "_bound_post", unexpected_probe)
    reply = tools.a2a_history({"context_id": "ctx", "request_id": "first"})
    assert "expired" in reply and "do not resend" in reply and "public cached reply" not in reply
    with pytest.raises(receipts.RouteFull, match="capacity"):
        receipts.reserve("out", other, route_a, "two")
    assert receipts.reserve("out", other, route_b, "two")[0]
    fresh, row = receipts.reserve("out", ref, route_a, "one")
    assert not fresh and row["expired"] and row["text"] == ""


def test_first_receipt_owns_its_conversation_before_gateway_dispatch(tmp_path, monkeypatch):
    """The accepted reservation cannot be overtaken while its gateway callback is scheduling."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    route = ["public", "", ""]
    first, second, next_job = (receipts.reference(r, "ctx", r) for r in ("one", "two", "next"))
    assert receipts.reserve("in", first, route, "one")[0]
    should_dispatch, refused = receipts.reserve("in", second, route, "two")
    assert not should_dispatch and refused["state"] == protocol.STATE_REJECTED
    assert refused["message"] == "two" and "busy" in refused["text"].lower()
    assert receipts.finish("in", first, protocol.STATE_COMPLETED, "first public answer")
    new, same = receipts.reserve("in", second, route, "two")
    assert not new and same["state"] == protocol.STATE_REJECTED
    assert receipts.reserve("in", next_job, route, "next")[0]
