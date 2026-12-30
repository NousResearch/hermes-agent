"""The max-iterations summary call treats ``reasoning_details`` per api_mode: the
anthropic_messages converter rebuilds signed thinking blocks from it, so the summary messages
must keep it; a strict chat-completions route drops it on the wire via the same kwargs
builder the main loop uses (hermes-agent#70233)."""

import copy
import json
import logging
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from agent import prompt_cache_boundary
from agent.anthropic_message_convert import convert_tools_to_anthropic
from agent.anthropic_thinking_replay import remember_rejected_thinking
from agent.chat_completion_helpers import _build_api_kwargs_for_mode, _iteration_summary_api_messages
from agent.prompt_cache_boundary import register_stable_prefix
from agent.turn_request_assembly import assemble_api_request
from run_agent import AIAgent

_HISTORY: list[dict] = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
     "reasoning_details": [{"type": "thinking", "thinking": "x", "signature": "SIG"}]},
    {"role": "tool", "tool_call_id": "t1", "content": "r"},
]


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def _make(base_url, provider, model="m"):
        agent = AIAgent(api_key="k", base_url=base_url, provider=provider, model=model, quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
        agent._cached_system_prompt = "SYS"
        return agent
    return _make


@pytest.mark.parametrize("provider, base_url, keep", [
    ("gemini", "https://proxy.example/v1", True),
    ("vertex-ai", "https://proxy.example/v1", True),
    ("custom", "https://generativelanguage.googleapis.com/v1beta/openai", True),
    ("custom", "https://api.groq.com/openai/v1", False),
])
def test_text_signature_on_aliased_route(make_agent, provider, base_url, keep):
    from agent.reasoning_carriers import CARRIER_TYPE

    agent = make_agent(base_url, provider)
    signature = {"google": {"thought_signature": "SIG"}}
    history = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "live", "extra_content": signature},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "resumed",
         "reasoning_details": [{"type": CARRIER_TYPE, "extra_content": signature}]},
    ]
    before = copy.deepcopy(history)
    wire = _build_api_kwargs_for_mode(agent, history)["messages"]
    assert [m.get("extra_content") for m in wire if m["role"] == "assistant"] == [signature if keep else None] * 2
    assert all("reasoning_details" not in m for m in wire)
    assert history == before


@pytest.mark.parametrize("api_mode, replies, sealed", [
    ("chat_completions", ["part one\npart two"], []),
    ("codex_responses", ["part one", "part two"], ["ENC-1", "ENC-2"]),
])
def test_codex_interim_rows_merge_only_on_chat_completions(make_agent, api_mode, replies, sealed):
    agent = make_agent("https://proxy.example/v1", "custom")
    agent.api_mode = api_mode
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "part one", "finish_reason": "incomplete",
         "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "ENC-1"}]},
        {"role": "assistant", "content": "part two", "finish_reason": "stop",
         "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "ENC-2"}]},
        {"role": "user", "content": "next"},
    ]
    before = copy.deepcopy(history)
    agent._current_turn_timestamp = 1.0
    turn = assemble_api_request(
        agent, messages=history, current_turn_user_idx=3, _ext_prefetch_cache="", _plugin_user_context="",
        active_system_prompt="SYS", pending_moa_prepared_request=None, request_logger=logging.getLogger(__name__),
    ).api_messages
    for wire in (turn, _iteration_summary_api_messages(agent, history)):
        assert [m["content"] for m in wire if m["role"] == "assistant"] == replies
    assert [i["encrypted_content"] for m in turn for i in m.get("codex_reasoning_items", ())] == sealed
    assert history == before


def test_strict_chat_route_summary_wire_drops_reasoning_details(make_agent):
    agent = make_agent("https://api.groq.com/openai/v1", "custom")
    assert agent.api_mode == "chat_completions"
    api_messages = _iteration_summary_api_messages(agent, [dict(m) for m in _HISTORY])
    kwargs = _build_api_kwargs_for_mode(agent, api_messages)
    assert all("reasoning_details" not in m for m in kwargs["messages"])


@pytest.mark.parametrize("provider, base_url, keep", [
    ("gemini", "https://proxy.example/v1", True),
    ("custom", "https://generativelanguage.googleapis.com/v1beta/openai", True),
    ("custom", "https://api.groq.com/openai/v1", False),
])
def test_summary_replays_signatures_by_route_for_model_aliases(make_agent, provider, base_url, keep):
    agent = make_agent(base_url, provider)
    history = copy.deepcopy(_HISTORY)
    signature = {"google": {"thought_signature": "sig"}}
    history[1]["tool_calls"][0]["extra_content"] = signature
    before = copy.deepcopy(history)

    messages = _iteration_summary_api_messages(agent, history)
    wire = _build_api_kwargs_for_mode(agent, messages)["messages"]
    call = next(m for m in wire if m.get("tool_calls"))["tool_calls"][0]
    if keep:
        assert call["extra_content"] == signature
    else:
        assert "extra_content" not in call
    assert history == before


class TestSummaryPrefixParity:
    """The summary request must close with the same normalization the main send
    path applies (assemble_api_request): canonical tool-call argument JSON and
    stripped string content — otherwise the summary's prefix diverges from every
    prior request and prefix-caching providers re-read the whole conversation
    (hermes-agent#123002)."""

    def test_canonicalizes_tool_call_arguments_and_strips_content(self, make_agent):
        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        history = [
            {"role": "user", "content": "  q  "},
            {"role": "assistant", "content": "  thinking out loud  ", "tool_calls": [
                {"id": "t1", "type": "function",
                 "function": {"name": "f", "arguments": '{"b": 1, "a": 2}'}},
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "  r  "},
        ]
        snapshot = copy.deepcopy(history)
        out = _iteration_summary_api_messages(agent, history)

        assistant = next(m for m in out if m.get("role") == "assistant")
        args = assistant["tool_calls"][0]["function"]["arguments"]
        assert args == json.dumps({"a": 2, "b": 1}, separators=(",", ":"), sort_keys=True)

        # Same whitespace contract as the main path: string content stripped on the
        # wire copy, history untouched.
        by_role = {m["role"]: m for m in out if m.get("role") in {"user", "tool"}}
        assert by_role["user"]["content"] == "q"
        assert by_role["tool"]["content"] == "r"
        assert history == snapshot  # send-path rewrites never reach the transcript

    def test_strips_lone_surrogates_like_the_send_path(self, make_agent):
        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        history = [
            {"role": "user", "content": "clip \ud800 paste"},
            {"role": "assistant", "content": "ok \ud83d", "tool_calls": [
                {"id": "t1", "type": "function",
                 "function": {"name": "f", "arguments": '{"k": "v\ud800"}'}},
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "r"},
            {"role": "user", "content": [{"type": "text", "text": "part \ud800"}]},
        ]
        snapshot = copy.deepcopy(history)
        out = _iteration_summary_api_messages(agent, history)
        # Main path's third pass rewrites lone surrogates to U+FFFD; anything else diverges the
        # prefix or makes the SDK's ensure_ascii=False utf-8 encode raise.
        assert next(m for m in out if m["role"] == "user")["content"] == "clip \ufffd paste"
        assistant = next(m for m in out if m["role"] == "assistant")
        assert assistant["content"] == "ok \ufffd"
        # Canonicalization runs first and leaves the lone half literal, so the same pass repairs it.
        assert assistant["tool_calls"][0]["function"]["arguments"] == '{"k":"v\ufffd"}'
        assert out[-1]["content"][0]["text"] == "part \ufffd"
        json.dumps(out, ensure_ascii=False).encode("utf-8")
        # The sanitizer is in-place and list-content parts are shared nested dicts:
        # history must keep its stored bytes.
        assert history == snapshot


@pytest.mark.parametrize("route", ["openrouter", "moa-fallback", "moa-prepared"])
def test_chat_summary_keeps_cache_breakpoints_off_stored_history(make_agent, monkeypatch, route):
    agent = make_agent("https://openrouter.ai/api/v1", "openrouter", model="anthropic/claude-sonnet-4-5")
    assert agent.api_mode == "chat_completions" and agent._use_prompt_caching
    if route.startswith("moa"):
        agent.provider = "moa"
        completions = SimpleNamespace()
        if route == "moa-prepared":
            def prepare(messages):
                rows = copy.deepcopy(messages)
                rows[0]["cache_control"] = {"type": "ephemeral"}
                return {"messages": rows}

            completions.prepare = prepare
            from agent.moa_loop import MoAChatCompletions
            completions.rebase_prepared_request = MoAChatCompletions.rebase_prepared_request.__get__(completions)
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    sent = []

    def capture(request, callback, **kwargs):
        sent.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Summary", tool_calls=None), finish_reason="stop")])

    monkeypatch.setattr("agent.relay_llm.execute_current", capture)
    history = copy.deepcopy(_HISTORY)
    assert agent._handle_max_iterations(history, 60) == "Summary"
    prepared = route == "moa-prepared"
    assert ("_moa_prepared_request" in sent[0]) == prepared
    if prepared:
        assert '"cache_control"' not in json.dumps(sent[0]["_moa_prepared_request"]["messages"])
    else:
        assert '"cache_control"' in json.dumps(sent[0]["messages"])
    assert history[:len(_HISTORY)] == _HISTORY


def _texts(content):
    """Block texts, or the string itself: block boundaries are compared, cache markers are not."""
    return [content] if isinstance(content, str) else [block["text"] for block in content]


class TestAnthropicSummaryThinkingBinding:
    """Models that preserve thinking replay the tool loop's signed blocks in the summary request,
    and Anthropic checks each one against the system text, the tool definitions and every earlier
    message the loop sent. A difference there 400s ("Invalid `signature` in `thinking` block") and
    the turn ends without a summary. So the summary keeps the loop's tools and its durable
    rejected-thinking suppression, and it also keeps the loop's tool_choice and prompt-cache parts
    so that it reads the loop's cached prefix."""

    _STATIC = "You are Hermes.\n\nStable instructions."
    _VOLATILE = "\n\nSession details."
    _SCAFFOLD = "[Skill: triage]\n\nInspect the report carefully.\n\n"
    _TAIL = "ticket=42"
    _TOOL = {"type": "function", "function": {  # lone surrogate: the kept tools must pass the outbound scrub
        "name": "f", "description": "lone surrogate \ud83d here", "parameters": {"type": "object", "properties": {}}}}

    @pytest.fixture
    def anthropic_agent(self, make_agent, monkeypatch):
        agent = make_agent("https://api.anthropic.com", "anthropic", model="claude-opus-5-5")
        assert agent._use_prompt_caching and agent._use_native_cache_layout
        agent.tools = [copy.deepcopy(self._TOOL)]
        agent._cached_system_prompt = self._STATIC + self._VOLATILE
        agent._cached_system_prompt_static = self._STATIC
        monkeypatch.setattr(prompt_cache_boundary, "_prefixes", OrderedDict())  # an isolated scaffold registry
        register_stable_prefix(self._SCAFFOLD)  # as the skill and cron builders do
        return agent

    def _summary_request(self, agent, monkeypatch):
        sent = []

        def execute_current(request, callback, **kwargs):
            sent.append(request)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text="Summary")], stop_reason="end_turn")

        monkeypatch.setattr("agent.relay_llm.execute_current", execute_current)
        history = [{"role": "user", "content": self._SCAFFOLD + self._TAIL}, *copy.deepcopy(_HISTORY[1:])]
        original = copy.deepcopy(history)
        assert agent._handle_max_iterations(history, 60) == "Summary"
        assert history[:len(original)] == original
        return sent[-1], original

    def test_summary_request_keeps_the_loops_prefix(self, anthropic_agent, monkeypatch):
        from agent.turn_api_request import build_request_payload

        kw, history = self._summary_request(anthropic_agent, monkeypatch)
        from agent.compaction.context_compressor import MAX_ITERATIONS_SUMMARY_REQUEST
        history.append({"role": "user", "content": MAX_ITERATIONS_SUMMARY_REQUEST})
        anthropic_agent._empty_content_retries = 0
        loop = build_request_payload(
            anthropic_agent, api_messages=[{"role": "system", "content": self._STATIC + self._VOLATILE}, *history],
            _moa_prepared_request=None, tools_for_api=anthropic_agent.tools,
            system_message=self._STATIC + self._VOLATILE, api_call_count=1, api_request_id="loop",
            effective_task_id="child", turn_id="turn").api_kwargs

        def markers(request):
            parts = {key: request[key] for key in ("tools", "system")}
            parts.update({i: m["content"] for i, m in enumerate(request["messages"]) if isinstance(m["content"], list)})
            return [(part, i, block["cache_control"]) for part, blocks in parts.items()
                    for i, block in enumerate(blocks) if "cache_control" in block]

        expected = markers(loop)
        assert expected and markers(kw) == expected
        # The loop's tools, scrubbed at the loop's outbound chokepoint (#50959 class), and the loop's tool_choice.
        expected_tools = convert_tools_to_anthropic(anthropic_agent.tools)
        expected_tools[0]["description"] = "lone surrogate \ufffd here"
        assert [{k: v for k, v in t.items() if k != "cache_control"} for t in kw.get("tools", [])] == expected_tools
        assert kw.get("tool_choice") == {"type": "auto"}
        assert _texts(kw["system"]) == [self._STATIC, self._VOLATILE]
        assert _texts(kw["messages"][0]["content"]) == [self._SCAFFOLD, self._TAIL]
        # Stripping thinking is not the fix: the API asks for the in-flight tool loop's thinking back.
        first = next(m for m in kw["messages"] if m["role"] == "assistant")["content"][0]
        assert (first["type"], first.get("signature")) == ("thinking", "SIG")

    def test_summary_skips_thinking_already_rejected(self, anthropic_agent, monkeypatch):
        # A signature 400 earlier in the session recorded the block, so the main loop no longer sends it.
        remember_rejected_thinking(anthropic_agent, copy.deepcopy(_HISTORY))
        kw, _ = self._summary_request(anthropic_agent, monkeypatch)
        blocks = [b for m in kw["messages"] if isinstance(m["content"], list) for b in m["content"]]
        assert "SIG" not in [b.get("signature") for b in blocks]
        assert {"tool_use", "tool_result"} <= {b["type"] for b in blocks}

    def test_summary_retry_keeps_ephemeral_max_tokens_and_applies_cached_image_shrinks(self, anthropic_agent, monkeypatch):
        from agent.compaction import media as img_shrink

        shrink_calls = []
        monkeypatch.setattr(img_shrink, "apply_cached_image_shrinks", lambda ag, msgs: shrink_calls.append(len(msgs)) or 0)
        anthropic_agent._ephemeral_max_output_tokens = 1234
        seen = []

        def fake_call(kwargs):
            seen.append(dict(kwargs))
            return SimpleNamespace(content=[], stop_reason="end_turn", usage=None)

        monkeypatch.setattr(anthropic_agent, "_interruptible_api_call", fake_call)
        anthropic_agent._handle_max_iterations(copy.deepcopy(_HISTORY), 2)

        assert len(seen) == 2
        assert [req["max_tokens"] for req in seen] == [1234, 1234]
        assert len(shrink_calls) == 1


class TestSummaryDuplicateToolCallIds:
    """Iteration-limit summaries must disambiguate colliding same-turn tool-call IDs
    before stripping persistence metadata and tool_name/name, matching the normal
    send path (AGT-08)."""

    def test_summary_preserves_both_uid_disambiguated_calls_matching_normal_path(self, make_agent):
        from agent.message_metadata import PERSISTENCE_ONLY_MESSAGE_FIELDS
        from session_rules.recovery import alias_duplicate_occurrence_wire_ids
        from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS

        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        history = [
            {"role": "user", "content": "read a and b"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                    {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b"}'}},
                ],
                TOOL_CALL_UIDS: {"same": ["occ1", "occ2"]},
            },
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ1", "content": "A-bytes"},
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ2", "content": "B-bytes"},
        ]
        before = copy.deepcopy(history)

        normal = alias_duplicate_occurrence_wire_ids(copy.deepcopy(history))
        summary = [m for m in _iteration_summary_api_messages(agent, history) if m.get("role") != "system"]

        normal_call_ids = [tc["id"] for tc in normal[1]["tool_calls"]]
        summary_call_ids = [tc["id"] for tc in summary[1]["tool_calls"]]
        assert len(summary_call_ids) == 2
        assert len(set(summary_call_ids)) == 2
        assert summary_call_ids == normal_call_ids

        summary_tools = [(m["tool_call_id"], m["content"]) for m in summary if m.get("role") == "tool"]
        normal_tools = [(m["tool_call_id"], m["content"]) for m in normal if m.get("role") == "tool"]
        assert summary_tools == normal_tools
        assert [c for _, c in summary_tools] == ["A-bytes", "B-bytes"]
        assert all(PERSISTENCE_ONLY_MESSAGE_FIELDS.isdisjoint(m) for m in summary)
        assert history == before

    def test_summary_preserves_name_disambiguated_calls_and_strips_tool_name(self, make_agent):
        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        history = [
            {"role": "user", "content": "read and search"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                    {"id": "call_0", "type": "function", "function": {"name": "search_files", "arguments": '{"q":"b"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "tool_name": "read_file", "name": "read_file", "content": "A-bytes"},
            {"role": "tool", "tool_call_id": "call_0", "tool_name": "search_files", "name": "search_files", "content": "B-bytes"},
        ]
        before = copy.deepcopy(history)

        summary = [m for m in _iteration_summary_api_messages(agent, history) if m.get("role") != "system"]
        call_ids = [tc["id"] for tc in summary[1]["tool_calls"]]
        tool_rows = [m for m in summary if m.get("role") == "tool"]
        assert len(call_ids) == 2 and len(set(call_ids)) == 2
        assert [(m["tool_call_id"], m["content"]) for m in tool_rows] == [
            (call_ids[0], "A-bytes"),
            (call_ids[1], "B-bytes"),
        ]
        assert all("tool_name" not in m and "name" not in m for m in tool_rows)
        assert history == before

    def test_handle_max_iterations_wire_payload_keeps_both_duplicate_id_results(self, make_agent, monkeypatch):
        from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS

        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        sent = []

        def fake_execute(request, callback, **kwargs):
            sent.append(request)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Summary ok", tool_calls=None), finish_reason="stop")]
            )

        monkeypatch.setattr("agent.relay_llm.execute_current", fake_execute)
        history = [
            {"role": "user", "content": "read a and b"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                    {"id": "same", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b"}'}},
                ],
                TOOL_CALL_UIDS: {"same": ["occ1", "occ2"]},
            },
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ1", "content": "A-bytes"},
            {"role": "tool", "tool_call_id": "same", TOOL_CALL_UID: "occ2", "content": "B-bytes"},
        ]

        assert agent._handle_max_iterations(history, 10) == "Summary ok"
        assert len(sent) == 1
        wire_msgs = sent[0]["messages"]
        wire_tools = [m["content"] for m in wire_msgs if m.get("role") == "tool"]
        assert wire_tools == ["A-bytes", "B-bytes"]

    def test_distinct_ids_stay_unchanged_in_summary(self, make_agent):
        from session_rules.turns import TOOL_CALL_UID, TOOL_CALL_UIDS

        agent = make_agent("https://api.groq.com/openai/v1", "custom")
        history = [
            {"role": "user", "content": "read a and b"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
                    {"id": "t2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b"}'}},
                ],
                TOOL_CALL_UIDS: {"t1": ["occ1"], "t2": ["occ2"]},
            },
            {"role": "tool", "tool_call_id": "t1", TOOL_CALL_UID: "occ1", "content": "A-bytes"},
            {"role": "tool", "tool_call_id": "t2", TOOL_CALL_UID: "occ2", "content": "B-bytes"},
        ]
        summary = [m for m in _iteration_summary_api_messages(agent, history) if m.get("role") != "system"]
        assert [tc["id"] for tc in summary[1]["tool_calls"]] == ["t1", "t2"]
        assert [(m["tool_call_id"], m["content"]) for m in summary if m.get("role") == "tool"] == [
            ("t1", "A-bytes"),
            ("t2", "B-bytes"),
        ]
