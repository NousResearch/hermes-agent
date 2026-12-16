"""A 413 for too many BYTES gets a local byte remedy, not a text summary (HACORE-873).

Six screenshots under the 4 MiB per-image cap still overran a 10 MB request cap, and the 413
recovery ran text compactions over them. Now this turn's uploads are re-encoded as JPEG at full
resolution and the request is resent once: no compaction, no tool image evicted, one status line.
The renditions are latched for the session, so later requests send them without another 413.
"""

import copy
import io
import random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from agent.message_sanitization import serialized_messages_bytes

_LIMIT = 10_000_000
_SHOT_COUNT = 6


def _png_data_url(seed: int, side: int = 900) -> str:
    """A noisy PNG that deflate cannot squeeze (~2.7 MB as base64) but JPEG can."""
    import base64

    rnd = random.Random(seed)
    bands = [Image.frombytes("L", (side, side), rnd.randbytes(side * side)).point(lambda v: 160 + v // 4)
             for _ in range(3)]
    buf = io.BytesIO()
    Image.merge("RGB", bands).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture(scope="module")
def shots():
    urls = [_png_data_url(i) for i in range(_SHOT_COUNT)]
    assert all(len(u) < 4 * 1024 * 1024 for u in urls) and sum(map(len, urls)) > _LIMIT
    return urls


def _make_agent():
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="fx", base_url="https://openrouter.ai/api/v1", provider="openrouter",
            model="anthropic/claude-opus-4.6", quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
    agent.client = MagicMock()
    agent.compression_enabled = True
    return agent


def _ok(content="Six screenshots received."):
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model="m", usage=None)


def _err_413(message="Request Entity Too Large"):
    err = Exception(message)
    err.status_code = 413
    return err


def _tool_image_history():
    tool_image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "Q" * 3000}}
    return [
        {"role": "user", "content": "open the dashboard"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_v", "type": "function", "function": {"name": "browser_vision", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_v", "name": "browser_vision",
         "content": [{"type": "text", "text": "dashboard screenshot"}, tool_image]},
        {"role": "assistant", "content": "The dashboard is open."},
    ]


def _image_urls(messages, role):
    return [p["image_url"]["url"] for m in messages if m.get("role") == role and isinstance(m.get("content"), list)
            for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"]


def _run(agent, user_message, history, provider, statuses):
    with (
        patch.object(agent, "_interruptible_api_call", side_effect=provider),
        patch.object(agent, "_model_supports_vision", return_value=True),
        patch.object(agent, "_compress_context", side_effect=lambda msgs, *a, **k: (msgs, "compressed")) as compress,
        patch.object(agent, "_emit_status", side_effect=statuses.append),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.model_metadata.get_model_context_length", return_value=200_000),
    ):
        result = agent.run_conversation(user_message, conversation_history=history)
    return result, compress


def _capped_provider(calls, error=_err_413):
    def provider(api_kwargs):
        calls.append(copy.deepcopy(api_kwargs["messages"]))
        if serialized_messages_bytes(api_kwargs["messages"]) > _LIMIT:
            raise error()
        return _ok()
    return provider


def test_six_screenshots_fit_locally_with_one_resend(shots):
    agent, calls, statuses = _make_agent(), [], []
    upload = [{"type": "text", "text": "compare these"}] + [{"type": "image_url", "image_url": {"url": u}} for u in shots]

    result, compress = _run(agent, upload, _tool_image_history(), _capped_provider(calls), statuses)

    assert result["completed"] is True and result["final_response"] == "Six screenshots received."
    assert len(calls) == 2  # one 413, one resend
    compress.assert_not_called()
    resent = _image_urls(calls[1], "user")
    assert len(resent) == _SHOT_COUNT and all(u.startswith("data:image/jpeg;base64,") for u in resent)
    # Full resolution: the fit changed the encoding, not the pixels.
    import base64
    assert Image.open(io.BytesIO(base64.b64decode(resent[0].split(",", 1)[1]))).size == (900, 900)
    assert _image_urls(calls[1], "tool") == _image_urls(calls[0], "tool") != []  # no tool image evicted
    shrink_lines = [s for s in statuses if "Shrank" in s]
    assert len(shrink_lines) == 1 and "Shrank 6 image(s)" in shrink_lines[0]
    # Canonical history keeps the originals; only the wire copy carries renditions.
    assert _image_urls(result["messages"], "user") == shots
    # Session latch is keyed by SHA-256 hex digest, never pinning raw multi-MB original data URLs.
    from agent.conversation_compression_image_shrink import fitted_renditions
    renditions = fitted_renditions(agent)
    assert len(renditions) == _SHOT_COUNT and all(len(k) == 64 and not k.startswith("data:") for k in renditions)

    # Next turn of the same session: the latched renditions go out first, so no second 413.
    calls.clear()
    result, compress = _run(agent, "and the third one?", result["messages"], _capped_provider(calls), [])
    assert result["completed"] is True and len(calls) == 1
    compress.assert_not_called()
    assert all(u.startswith("data:image/jpeg;base64,") for u in _image_urls(calls[0], "user"))


def test_fit_leaves_room_for_tool_definitions(shots):
    """Greptile #167701: the provider's cap covers the whole request, so the fit subtracts the tool
    definitions before sharing room among uploads; the request it reports as SHRUNK fits with them."""
    from agent.conversation_compression_image_shrink import fit_turn_uploads
    from agent.message_sanitization import serialized_messages_bytes
    from agent.turn.decide.request_bytes import Fit

    agent = _make_agent()
    agent.tools = [{"type": "function", "function": {"name": "big", "description": "x" * 3_000_000, "parameters": {}}}]
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]}]
    fit = fit_turn_uploads(agent, msgs, f"limit is {_LIMIT} bytes")
    assert fit is not None and fit.verdict is Fit.SHRUNK
    assert serialized_messages_bytes(msgs) + serialized_messages_bytes(agent.tools) == fit.after <= _LIMIT


def test_uploads_that_cannot_shrink_end_the_turn_with_the_session_intact(shots):
    agent, calls = _make_agent(), []
    upload = [{"type": "text", "text": "compare"}] + [{"type": "image_url", "image_url": {"url": u}} for u in shots]
    # Only a limit the provider quotes proves the uploads cannot fit (a guessed one falls back to compaction).
    quoting = _capped_provider(calls, error=lambda: _err_413(f"Request size exceeds the limit of {_LIMIT} bytes"))

    with patch("tools.vision_tools._resize_image_for_vision", side_effect=lambda *a, **k: ""):
        result, compress = _run(agent, upload, [], quoting, [])

    assert len(calls) == 1
    compress.assert_not_called()
    assert result["failed"] is True and result["failure_reason"] == "payload_too_large"
    assert not result.get("compression_exhausted")
    assert "images attached to this message are too large" in result["final_response"]
    # Rejected uploads are stripped from persisted history so a follow-up turn does not replay them.
    assert _image_urls(result["messages"], "user") == []
    calls.clear()
    next_result, next_compress = _run(agent, "ok, let's just talk about text", result["messages"], _capped_provider(calls), [])
    assert next_result["completed"] is True and len(calls) == 1
    next_compress.assert_not_called()


def test_fitted_uploads_rejected_again_end_the_turn_without_compaction(shots):
    """2c on #167701: a bare 413 (no quoted limit) from a proxy whose real cap is far below the
    half-size guess. The guessed shrink is resent and rejected again: that is the provider's
    ruling, so the turn ends with the uploads stripped instead of summarising history in vain and
    leaving the latched renditions to wedge every later turn."""
    agent, calls = _make_agent(), []
    upload = [{"type": "text", "text": "compare"}] + [{"type": "image_url", "image_url": {"url": u}} for u in shots]

    def proxy(api_kwargs):
        calls.append(copy.deepcopy(api_kwargs["messages"]))
        if serialized_messages_bytes(api_kwargs["messages"]) > 500_000:
            raise _err_413()
        return _ok()

    result, compress = _run(agent, upload, [], proxy, [])

    assert len(calls) == 2  # the original and one guessed shrink
    compress.assert_not_called()
    assert result["failed"] is True and result["failure_reason"] == "payload_too_large"
    assert _image_urls(result["messages"], "user") == []
    calls.clear()
    next_result, next_compress = _run(agent, "ok, text only", result["messages"], proxy, [])
    assert next_result["completed"] is True and len(calls) == 1
    next_compress.assert_not_called()


def test_a_reattached_fitted_image_does_not_strip_the_turn(shots):
    """Gate on #167701: only our own resend of a SHRUNK fit is the provider's ruling. An image fitted
    in an earlier turn and attached again (swapped to its rendition) alongside new uploads must
    not end the turn: the new uploads are fitted and the request resent."""
    from agent.conversation_compression_image_shrink import fit_turn_uploads, fitted_renditions
    from agent.turn.decide.request_bytes import Fit

    agent = _make_agent()
    first = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shots[0]}}]}]
    assert fit_turn_uploads(agent, first, f"limit is {_LIMIT} bytes").verdict is Fit.SHRUNK
    (rendition,) = fitted_renditions(agent).values()

    urls = [rendition, *shots[1:]]
    turn = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in urls]}]
    fit = fit_turn_uploads(agent, turn, f"limit is {_LIMIT} bytes")
    assert fit is not None and fit.verdict is Fit.SHRUNK and fit.count == len(shots) - 1
    assert _image_urls(turn, "user")[0] == rendition


def test_fewer_messages_with_no_fewer_bytes_is_not_413_progress():
    """Compaction that drops rows but not bytes must not restart the request (it would 413 again)."""
    agent, calls = _make_agent(), []
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(6)]
    summary = {"role": "user", "content": "summary " + "x" * 50_000}

    def provider(api_kwargs):
        calls.append(api_kwargs["messages"])
        if len(calls) == 1:
            raise _err_413()
        return _ok()

    with patch.object(agent, "_interruptible_api_call", side_effect=provider), \
            patch.object(agent, "_compress_context", return_value=([summary], "compressed")) as compress, \
            patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
            patch.object(agent, "_cleanup_task_resources"):
        result = agent.run_conversation("hello", conversation_history=history)

    compress.assert_called_once()
    assert len(calls) == 1
    assert result["failed"] is True


def test_fitted_renditions_survive_compaction_session_id_rotation(shots):
    """Compaction rotates agent.session_id to a child ID; content-addressed renditions must stay latched."""
    from agent.conversation_compression_image_shrink import (
        apply_fitted_renditions, fit_turn_uploads, fitted_renditions,
    )

    agent = _make_agent()
    agent.session_id = "sess-parent"
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]}]
    fit = fit_turn_uploads(agent, [dict(m, content=list(m["content"])) for m in msgs], f"limit is {_LIMIT} bytes")
    assert fit is not None and fitted_renditions(agent)

    # Compaction rotates session_id before the retried request is assembled.
    agent.session_id = "sess-child-after-compact"
    rebuilt = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]}]
    swapped = apply_fitted_renditions(agent, rebuilt)
    assert swapped == len(shots)
    assert all(u.startswith("data:image/jpeg;base64,") for u in _image_urls(rebuilt, "user"))


def test_turn_too_large_does_not_latch_and_strips_replay_sidecars(shots):
    """TURN_TOO_LARGE leaves fitted_renditions empty and drops replay sidecars on the stripped message."""
    from agent.context_compressor import _DB_PERSISTED_MARKER
    from agent.conversation_compression_image_shrink import (
        fit_turn_uploads, fitted_renditions, strip_turn_uploads,
    )
    from agent.turn.decide.request_bytes import Fit

    agent = _make_agent()
    msg = {
        "role": "user",
        "content": [{"type": "text", "text": "compare"}] + [{"type": "image_url", "image_url": {"url": u}} for u in shots],
        "api_content": "stale sidecar",
        "codex_message_items": [{"type": "input_image", "image_url": shots[0]}],
        _DB_PERSISTED_MARKER: True,
    }
    raw_b64 = shots[0].split(",", 1)[1]
    barely_shorter = raw_b64[:-40]
    with patch("tools.vision_tools._resize_image_for_vision", side_effect=lambda *a, **k: barely_shorter):
        fit = fit_turn_uploads(agent, [dict(msg, content=list(msg["content"]))], f"limit is {_LIMIT} bytes")
    assert fit is not None and fit.verdict is Fit.TURN_TOO_LARGE
    assert fitted_renditions(agent) == {}

    removed = strip_turn_uploads([msg], model="test/vision-model")
    assert removed == len(shots)
    assert "api_content" not in msg and "codex_message_items" not in msg and _DB_PERSISTED_MARKER not in msg


def test_fit_turn_uploads_returns_none_when_vision_tools_unavailable(shots, monkeypatch):
    """Missing tools.vision_tools falls back to normal 413 handling instead of stripping user images."""
    import builtins
    from agent.conversation_compression_image_shrink import fit_turn_uploads

    real_import = builtins.__import__

    def _block_vision(name, *args, **kwargs):
        if name == "tools.vision_tools":
            raise ImportError("no pillow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_vision)
    agent = _make_agent()
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shots[0]}}]}]
    assert fit_turn_uploads(agent, msgs, f"limit is {_LIMIT} bytes") is None


def test_rendition_latch_never_evicts_images_still_live_in_history_and_prunes_dropped():
    """Exceeding _MAX_FITTED_RENDITIONS must keep renditions still referenced in api_messages
    (whether original or already-swapped fitted URLs) and prune entries dropped by compaction."""
    from agent.conversation_compression_image_shrink import (
        _MAX_FITTED_RENDITIONS, _latch_rendition, apply_fitted_renditions, fitted_renditions,
    )

    agent = _make_agent()
    total = _MAX_FITTED_RENDITIONS + 5
    originals = [f"data:image/png;base64,orig-{i:04d}-" + ("A" * 80) for i in range(total)]
    fitted = [f"data:image/jpeg;base64,fit-{i:04d}" for i in range(total)]
    for orig, fit in zip(originals, fitted):
        _latch_rendition(agent, orig, fit)

    # All 37 fitted URLs still live in history → apply_fitted_renditions evicts none.
    history = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f}}]} for f in fitted]
    assert apply_fitted_renditions(agent, history) == 0
    assert len(fitted_renditions(agent)) == total
    replay = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}}]} for u in originals]
    assert apply_fitted_renditions(agent, replay) == total

    # Once compaction drops the older turns, inactive entries above the cap are pruned.
    trimmed = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": originals[-1]}}]}]
    assert apply_fitted_renditions(agent, trimmed) == 1
    assert len(fitted_renditions(agent)) == _MAX_FITTED_RENDITIONS


def test_fit_turn_uploads_returns_none_when_pillow_missing(shots, monkeypatch):
    """When Pillow itself is absent (_import_pillow_for_resize returns None), fit_turn_uploads
    returns None with a warning instead of returning TURN_TOO_LARGE and stripping images."""
    from agent.conversation_compression_image_shrink import fit_turn_uploads

    monkeypatch.setattr("tools.vision_tools._import_pillow_for_resize", lambda: None)
    agent = _make_agent()
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": shots[0]}}]}]
    assert fit_turn_uploads(agent, msgs, f"limit is {_LIMIT} bytes") is None


def test_strip_turn_uploads_clears_tui_list_persist_override(shots):
    """P1 regression: on TUI/desktop paths, agent._persist_user_message_override is a list holding
    the original multimodal parts. strip_turn_uploads must strip it too so durable_user_row_content
    does not write the rejected images back into SQLite."""
    from agent.conversation_compression_image_shrink import strip_turn_uploads
    from agent.session_persistence import durable_user_row_content

    agent = _make_agent()
    parts = [{"type": "text", "text": "compare"}] + [{"type": "image_url", "image_url": {"url": u}} for u in shots]
    agent._persist_user_message_override = list(parts)
    msg = {"role": "user", "content": list(parts)}

    removed = strip_turn_uploads([msg], model="test/vision-model", agent=agent)
    assert removed == len(shots)

    persisted_content, _ = durable_user_row_content(agent, msg, msg["content"], None)
    assert isinstance(persisted_content, list)
    assert not any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in persisted_content
    ), persisted_content
    assert any("image(s) not sent" in str(p.get("text", "")) for p in persisted_content if isinstance(p, dict))


def test_tool_loop_iterations_do_not_refit_or_strip_accepted_uploads(shots):
    """Once an assistant message follows the user message (tool-loop iteration 2+), the provider
    already accepted those uploads; fit_turn_uploads and strip_turn_uploads must leave them untouched."""
    from agent.conversation_compression_image_shrink import fit_turn_uploads, strip_turn_uploads

    agent = _make_agent()
    msgs = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": shots[0]}}]},
        {"role": "assistant", "content": "calling tool"},
        {"role": "tool", "tool_call_id": "t1", "content": "x" * 1000},
    ]
    assert fit_turn_uploads(agent, msgs, f"limit is {_LIMIT} bytes") is None
    assert strip_turn_uploads(msgs, model="test/vision-model", agent=agent) == 0
    assert msgs[0]["content"][0]["image_url"]["url"] == shots[0]


def test_branch_reset_keeps_fitted_renditions_and_new_session_drops_them(shots):
    """Greptile P1 #4906329450: /branch calls reset_session_state() while keeping copied history
    with its original oversized images; fitted renditions must still swap on the branch, and a
    subsequent /new session without those images must evict them immediately."""
    from agent.conversation_compression_image_shrink import (
        apply_fitted_renditions, fit_turn_uploads, fitted_renditions,
    )
    from agent.turn.decide.request_bytes import Fit

    agent = _make_agent()
    turn = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]}]
    fit = fit_turn_uploads(agent, turn, f"limit is {_LIMIT} bytes")
    assert fit is not None and fit.verdict is Fit.SHRUNK
    assert len(fitted_renditions(agent)) == len(shots)

    # /branch calls reset_session_state() with no carry_over_context arg, then sends copied history.
    agent.session_id = "sess-branch"
    agent.reset_session_state()
    branched = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]}]
    assert apply_fitted_renditions(agent, branched) == len(shots)
    assert all(u.startswith("data:image/jpeg;base64,") for u in _image_urls(branched, "user"))

    # /new starts a fresh session without those images → unreferenced renditions are evicted at once.
    agent.session_id = "sess-new"
    agent.reset_session_state()
    assert apply_fitted_renditions(agent, [{"role": "user", "content": "fresh session"}]) == 0
    assert fitted_renditions(agent) == {}


def test_select_context_omit_then_restore_preserves_fitted_renditions(shots):
    """Greptile P1 #4909870891: when select_context() temporarily omits older images for one
    request while retained history still holds them, fitted renditions must survive the omission
    and still swap in when those images return on a later turn."""
    from agent.conversation_compression_image_shrink import (
        apply_fitted_renditions, fit_turn_uploads, fitted_renditions,
    )
    from agent.turn.decide.request_bytes import Fit

    agent = _make_agent()
    retained = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "follow up without images"},
    ]
    # Fit a per-call copy, as production does, so retained history still holds the originals.
    fit = fit_turn_uploads(agent, [copy.deepcopy(retained[0])], f"limit is {_LIMIT} bytes")
    assert fit is not None and fit.verdict is Fit.SHRUNK
    assert len(fitted_renditions(agent)) == len(shots)
    assert _image_urls(retained, "user") == list(shots)

    # Request 1: select_context() omits the older image message, sending only the latest text turn.
    selected_subset = [retained[2]]
    assert apply_fitted_renditions(agent, selected_subset, retained_messages=retained) == 0
    assert len(fitted_renditions(agent)) == len(shots)

    # Request 2: the omitted image turn returns in the selected request → fitted JPEGs still swap in.
    restored = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "now compare them again"},
    ]
    assert apply_fitted_renditions(agent, restored, retained_messages=restored) == len(shots)
    assert all(u.startswith("data:image/jpeg;base64,") for u in _image_urls(restored, "user"))


def test_assemble_api_request_keeps_renditions_through_select_context_omission(shots, monkeypatch):
    """Wiring for Greptile P1 #4909870891: assemble_api_request must hand the pre-selection list to
    apply_fitted_renditions, so an engine that drops the image turn for one request does not evict
    the fitted copies, and the next full request still sends JPEGs instead of the originals."""
    import logging

    from agent import conversation_loop
    from agent.conversation_compression_image_shrink import (
        _iter_image_urls, fit_turn_uploads, fitted_renditions,
    )
    from agent.turn_request_assembly import assemble_api_request

    agent = _make_agent()
    agent._current_turn_timestamp = 1.0
    history = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": u}} for u in shots]},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "follow up without images"},
    ]
    assert fit_turn_uploads(agent, [copy.deepcopy(history[0])], f"limit is {_LIMIT} bytes") is not None
    assert len(fitted_renditions(agent)) == len(shots)

    def _assemble():
        return assemble_api_request(
            agent, messages=history, current_turn_user_idx=len(history) - 1, _ext_prefetch_cache="",
            _plugin_user_context="", active_system_prompt="sys", pending_moa_prepared_request=None,
            request_logger=logging.getLogger(__name__),
        ).api_messages

    def _drop_image_turns(_agent, api_messages, _messages, _incoming, *, logger):
        with_images = {id(m) for m, _i, _u in _iter_image_urls(api_messages)}
        return [m for m in api_messages if id(m) not in with_images]

    monkeypatch.setattr(conversation_loop, "_apply_context_engine_selection", _drop_image_turns)
    _assemble()
    assert len(fitted_renditions(agent)) == len(shots)

    monkeypatch.undo()
    sent = _image_urls(_assemble(), "user")
    assert len(sent) == len(shots)
    assert all(u.startswith("data:image/jpeg;base64,") for u in sent)
    # Swaps land on the per-call copy only; persisted history keeps the originals.
    assert _image_urls(history, "user") == list(shots)
