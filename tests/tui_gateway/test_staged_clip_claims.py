"""A staged audio file or video (``session['attached_media']``) is claimed, carried and refused exactly like
a staged image: it rides the compute-host frame, a busy submit queues it with the prompt it was attached
to (never leaving it for the next, unrelated one), and a prompt carrying one is not forwarded to an owner
that cannot take it."""

from __future__ import annotations

import threading
import types

from tui_gateway import owner_forward, server


def _session(**extra):
    return {"agent": types.SimpleNamespace(), "session_key": "k", "history": [], "history_lock": threading.Lock(),
            "history_version": 0, "running": True, "transport": None, "attached_images": [], **extra}


def test_compute_host_frame_carries_the_staged_clip():
    session = _session(attached_media=["/cache/clip.mp4"])

    frame = server._compute_host_turn_frame("r1", "sid", session, "what happens?")

    carried = [*frame.get("attached_images", []), *frame.get("attached_media", [])]
    assert "/cache/clip.mp4" in carried


def test_busy_submit_queues_the_clip_with_its_prompt(monkeypatch):
    monkeypatch.setattr(server, "_load_busy_input_mode", lambda: "queue")
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda session: False)
    session = _session(attached_images=["/cache/photo.jpg"], attached_media=["/cache/clip.mp4"])

    resp = server._handle_busy_submit("r1", "sid", session, "compare these", "ws-1")

    assert resp["result"]["status"] == "queued"
    assert session["queued_prompt"]["image_paths"] == ["/cache/photo.jpg", "/cache/clip.mp4"]
    assert not session.get("attached_media")  # nothing left over for the next prompt


def test_owner_forwarding_refuses_a_prompt_with_a_staged_clip():
    refusal = types.SimpleNamespace(ledger_status=next(iter(owner_forward.FORWARDABLE_LEDGER_STATES)))

    assert owner_forward.forwardable(refusal, _session(), "hi", {}) is True
    assert owner_forward.forwardable(refusal, _session(attached_media=["/cache/clip.mp4"]), "hi", {}) is False
