"""The iteration-limit summary sends the loop's own projection of the turn (AGT-08 / D3): one
``project_wire_messages`` builds both, so the summary's rows are the loop's last request plus the
summary nudge. Two hand-kept copies drifted (canonicalization, image replay, codex replay state,
the cross-protocol drop); each case below diverged when the summary built its rows by hand."""

import base64
import copy
import io
import json
import logging
import time

import pytest
from PIL import Image

from agent.chat_completion_helpers import _iteration_summary_api_messages
from agent.compaction.context_compressor import MAX_ITERATIONS_SUMMARY_REQUEST
from agent.image_replay import retain_tool_image
from agent.turn_request_assembly import assemble_api_request
from run_agent import AIAgent
from tests.agent.test_image_replay import _config

_PROMPT = "You are Hermes."


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def _make(base_url="https://api.groq.com/openai/v1", provider="custom", model="m"):
        agent = AIAgent(api_key="k", base_url=base_url, provider=provider, model=model, quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
        agent._cached_system_prompt = "stale session prompt"  # the turn's active prompt wins in both
        agent._use_prompt_caching = False  # the cache plan is loop-only decoration, compared elsewhere
        agent._current_turn_timestamp = time.time()
        return agent
    return _make


def _call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def _loop_rows(agent, messages, idx):
    agent._empty_response_retry_hint = None
    return assemble_api_request(
        agent, messages=messages, current_turn_user_idx=idx, _ext_prefetch_cache="", _plugin_user_context="",
        active_system_prompt=_PROMPT, pending_moa_prepared_request=None, request_logger=logging.getLogger("t"),
    ).api_messages


def _assert_summary_is_loop_plus_nudge(agent, history, idx):
    before = copy.deepcopy(history)
    loop = _loop_rows(agent, copy.deepcopy(history), idx)
    summary = _iteration_summary_api_messages(
        agent, [*history, {"role": "user", "content": MAX_ITERATIONS_SUMMARY_REQUEST}],
        current_turn_user_idx=idx, active_system_prompt=_PROMPT)
    assert summary[:-1] == loop
    assert summary[-1]["role"] == "user" and summary[-1]["content"] == MAX_ITERATIONS_SUMMARY_REQUEST
    assert history == before  # send-path rewrites never reach the transcript
    return loop


def _png(shade):
    out = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 40, 90)).save(out, "PNG")
    return out.getvalue()


def test_resumed_history_is_canonicalized_like_the_loop(make_agent):
    """A resumed prefix (an interrupted tool tail, an expired dangerous confirmation) is rewritten on
    read; the summary must carry the same bytes or its prefix diverges mid-cache."""
    agent = make_agent()
    stale = agent._current_turn_timestamp - 3600
    history = [
        {"role": "user", "content": "reboot the box", "timestamp": stale},
        {"role": "assistant", "content": "Type `confirm reboot` to proceed.", "timestamp": stale},
        {"role": "user", "content": "confirm reboot", "timestamp": stale},
        {"role": "assistant", "content": "", "tool_calls": [_call("old", "terminal", '{"cmd": "reboot"}')]},
        {"role": "user", "content": [{"type": "text", "text": "  now check the logs  "},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"role": "assistant", "content": "  reading  ", "tool_calls": [_call("t1", "read_file", '{"path": "a", "limit": 5}')],
         "finish_reason": "tool_calls", "tool_name": "x"},
        {"role": "tool", "tool_call_id": "t1", "name": "read_file", "content": "  log  "},
    ]
    loop = _assert_summary_is_loop_plus_nudge(agent, history, idx=4)
    rows = json.dumps(loop)  # the loop really did canonicalize the prefix
    assert "has EXPIRED" in rows and '"tool_call_id": "old"' in rows  # confirmation expired, tail closed
    current = next(m for m in loop if m.get("tool_calls") and m["tool_calls"][0]["id"] == "t1")
    assert current["tool_calls"][0]["function"]["arguments"] == '{"limit":5,"path":"a"}'


def test_db_rebuilt_tool_image_is_replayed_like_the_loop(make_agent):
    """A tool row rebuilt from the session DB is text plus a ``[screenshot]`` marker; the loop re-attaches
    the kept image, so the summary must too."""
    _config()
    agent = make_agent(base_url="https://openrouter.ai/api/v1", provider="openrouter", model="anthropic/claude-sonnet-4.5")
    agent._use_prompt_caching = False
    _, hint = retain_tool_image("data:image/png;base64," + base64.b64encode(_png(3)).decode())
    history = [
        {"role": "user", "content": "look at the label"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "vision_analyze", "{}")]},
        {"role": "tool", "tool_call_id": "c1", "content": f"{hint}\n[screenshot]"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c2", "read_file", '{"path": "b"}')]},
        {"role": "tool", "tool_call_id": "c2", "content": "text"},
    ]
    loop = _assert_summary_is_loop_plus_nudge(agent, history, idx=0)
    assert "base64," in json.dumps(loop)  # the loop really replayed the image


def test_codex_route_keeps_arguments_as_written_and_replay_state_like_the_loop(make_agent):
    """Official Codex replays tool-call arguments byte for byte (#179151) and keeps its reasoning items;
    both builders now share the one closing pass that decides it."""
    agent = make_agent(base_url="https://chatgpt.com/backend-api/codex", provider="openai-codex", model="gpt-5.5")
    assert agent.api_mode == "codex_responses"
    written = '{"path": "a",  "limit": 5}'
    history = [
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "", "tool_calls": [_call("t1", "read_file", written)],
         "codex_reasoning_items": [{"type": "reasoning", "id": "rs_1", "encrypted_content": "enc"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "r"},
    ]
    loop = _assert_summary_is_loop_plus_nudge(agent, history, idx=0)
    assistant = next(m for m in loop if m.get("tool_calls"))
    assert assistant["tool_calls"][0]["function"]["arguments"] == written
    assert assistant.get("codex_reasoning_items")


def test_cross_protocol_drops_codex_replay_state_like_the_loop(make_agent):
    """After a Codex stall falls over to Chat Completions the loop drops the opaque replay items and the
    Codex-only continuation nudge; the summary used to keep the nudge."""
    from agent.conversation_loop import _CODEX_INCOMPLETE_NUDGE

    agent = make_agent()
    history = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "codex_reasoning_items": [{"type": "reasoning", "id": "rs", "encrypted_content": "e"}]},
        {"role": "user", "content": _CODEX_INCOMPLETE_NUDGE},
        {"role": "assistant", "content": "", "tool_calls": [_call("t1", "f", "{}")]},
        {"role": "tool", "tool_call_id": "t1", "content": "r"},
    ]
    loop = _assert_summary_is_loop_plus_nudge(agent, history, idx=0)
    assert _CODEX_INCOMPLETE_NUDGE not in json.dumps(loop)

def test_context_engine_selection_trims_summary_media_like_the_loop(make_agent, monkeypatch):
    """An engine that trims replayed media from the loop's requests trims it from the summary too (an
    unselected summary re-attached it and overflowed with no recovery); dropping the summary request is
    undone, since that row is what the call answers."""
    _config()
    agent = make_agent(base_url="https://openrouter.ai/api/v1", provider="openrouter", model="anthropic/claude-sonnet-4.5")
    agent._use_prompt_caching = False
    _, hint = retain_tool_image("data:image/png;base64," + base64.b64encode(_png(5)).decode())

    def _select(rows, **_kw):
        return [m for m in rows if "base64," not in json.dumps(m) and m.get("content") != MAX_ITERATIONS_SUMMARY_REQUEST]
    monkeypatch.setattr(agent.context_compressor, "select_context", _select, raising=False)
    history = [
        {"role": "user", "content": "look at the label"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c1", "vision_analyze", "{}")]},
        {"role": "tool", "tool_call_id": "c1", "content": f"{hint}\n[screenshot]"},
        {"role": "assistant", "content": "", "tool_calls": [_call("c2", "read_file", '{"path": "b"}')]},
        {"role": "tool", "tool_call_id": "c2", "content": "text"},
    ]
    loop = _assert_summary_is_loop_plus_nudge(agent, history, idx=0)
    assert "base64," not in json.dumps(loop)  # the engine really trimmed the loop's media
