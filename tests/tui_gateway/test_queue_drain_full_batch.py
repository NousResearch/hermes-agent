"""One queue pop runs EVERY waiting message as a single turn (FIFO), split only where the sender changes.

Before, ``_drain_queued_prompt`` claimed only the queue head, so N messages typed (or injected) while the
agent was busy cost N back-to-back turns, each answering a stale slice of what the user said.
"""

import threading
import types

from persistence.conversation.messages import ConversationRequest, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages
from tests.tui_gateway.test_queued_prompt_persistence import _active_rows, _busy, _desktop_session, _run_turn
from tui_gateway import server


def test_one_pop_runs_every_queued_prompt_with_images_as_one_durable_turn(monkeypatch, tmp_path):
    """Three busy accepts (image, text, image) drain as ONE turn: texts joined in arrival order, every
    image attached in order, one active combined user row after reply A, accept-time rows retired
    (kept inactive), and a cold reopen keeps the combined row (it is unmarked)."""
    db = open_persistence(profile_scope(home=tmp_path))
    sid, key = _desktop_session(monkeypatch, db)
    session = server._sessions[sid]
    try:
        server._ensure_session_db_row(session)
        seed_messages(db, key, {"role": "user", "content": "prompt A"})
        _busy(session)
        for text, images in (("B BATCH", ["/tmp/b.png"]), ("C BATCH", []), ("D BATCH", ["/tmp/d.png"])):
            session["attached_images"] = list(images)
            assert server._handle_busy_submit("r", sid, session, text, "ws-1", queued=True,
                                              display_kind=None)["result"]["status"] == "queued"
        seed_messages(db, key, {"role": "assistant", "content": "reply A"})
        with session["history_lock"]:
            session["running"] = False
            server._clear_inflight_turn(session)
        calls = []

        def run(rid, s, sess, text, **kw):
            calls.append((text, kw.get("image_paths")))
            _run_turn(sess, db, key, text, "reply BCD")
        monkeypatch.setattr(server, "_run_prompt_submit", run)

        assert server._drain_queued_prompt("r2", sid, session) is True
        assert calls == [("B BATCH\n\nC BATCH\n\nD BATCH", ["/tmp/b.png", "/tmp/d.png"])]
        assert not session.get("queued_prompt") and not session.get("queued_prompts")
        with session["history_lock"]:
            session["running"] = False
        assert server._drain_queued_prompt("r3", sid, session) is False

        expected = [("user", "prompt A"), ("assistant", "reply A"),
                    ("user", "B BATCH\n\nC BATCH\n\nD BATCH"), ("assistant", "reply BCD")]
        assert [(r["role"], r["content"]) for r in _active_rows(db, key)] == expected
        every = conversation(db, key, ConversationRequest(view=TranscriptView.ALL, include_row_ids=True))
        for part in ("B BATCH", "C BATCH", "D BATCH"):  # each accept-time row survives inactive, never deleted
            assert any(r["content"] == part for r in every)
        with open_persistence(profile_scope(home=tmp_path)) as fresh:  # restart: reopen retires only marked rows
            fresh.sessions.reopen(key)
            assert [(r["role"], r["content"]) for r in _active_rows(fresh, key)] == expected
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_each_queued_prompt_runs_as_the_window_it_was_sent_from(monkeypatch):
    """HUD and app prompts queued behind one turn run as separate turns, each with its own origin, in either
    order; a later submit or an accepted steer changes neither."""
    ran = []
    monkeypatch.setattr(server, "_run_prompt_submit",
                        lambda rid, s, sess, text, **kw: ran.append((text, sess.pop("hud_turn", False))))
    monkeypatch.setattr(server, "_load_busy_input_mode", lambda: "steer")
    for first, second in (("hud", "desktop"), ("desktop", "hud")):
        session = {"agent": types.SimpleNamespace(steer=lambda text: True), "session_key": "k", "history": [],
                   "history_lock": threading.Lock(), "history_version": 0, "running": True, "transport": None,
                   "attached_images": []}
        monkeypatch.setitem(server._sessions, "sid", session)
        ran.clear()
        for text, surface, queued in (("a", first, True), ("b", first, True), ("c", second, True), ("now", first, False)):
            reply = server._methods["prompt.submit"](
                "r", {"session_id": "sid", "text": text, "queued": queued, "surface": surface})
            assert reply["result"]["status"] == ("queued" if queued else "steered")
        while session.get("queued_prompt"):
            session["running"] = False
            assert server._drain_queued_prompt("d", "sid", session) is True
        assert ran == [("a\n\nb", first == "hud"), ("c", second == "hud")]


def test_batches_split_at_sender_changes_and_stop_restores_the_whole_batch(monkeypatch):
    """[X1, X2, Y1]: a Stop landing while the pop claims X1+X2 restores the queue exactly; the next pop
    runs X1+X2 as X's turn, leaving Y1 queued; the pop after runs Y1 as Y's turn."""
    x, y = {"id": "bot-x", "is_bot": True}, {"id": "bot-y", "is_bot": True}
    x1, x2, y1 = ({"text": t, "transport": None, "turn_author": a} for t, a in (("x1", x), ("x2", x), ("y1", y)))
    session = {"agent": types.SimpleNamespace(), "session_key": "k", "history": [], "history_lock": threading.Lock(),
               "history_version": 0, "running": False, "transport": None, "attached_images": [],
               "queued_prompt": x1, "queued_prompts": [x2, y1]}
    calls = []
    monkeypatch.setattr(server, "_run_prompt_submit",
                        lambda rid, s, sess, text, **kw: calls.append((text, kw.get("turn_author"))))
    real_uses_host = server._session_uses_compute_host

    def stop_during_claim(sess, *a):
        sess["_queued_prompt_generation"] = int(sess.get("_queued_prompt_generation", 0)) + 1
        return real_uses_host(sess, *a)
    monkeypatch.setattr(server, "_session_uses_compute_host", stop_during_claim)
    assert server._drain_queued_prompt("stop", "sid", session) is True
    assert calls == [] and session["running"] is False
    assert [session["queued_prompt"], *session["queued_prompts"]] == [x1, x2, y1]

    monkeypatch.setattr(server, "_session_uses_compute_host", real_uses_host)
    assert server._drain_queued_prompt("d1", "sid", session) is True
    assert calls == [("x1\n\nx2", x)]
    assert session["queued_prompt"] == y1 and not session.get("queued_prompts")
    session["running"] = False
    assert server._drain_queued_prompt("d2", "sid", session) is True
    assert calls == [("x1\n\nx2", x), ("y1", y)]
