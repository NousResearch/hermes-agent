"""Recall protection over the request a real AIAgent sends (astra-169946-bf67cef5-r7).

The whole lifecycle runs: ``run_conversation`` (prologue, memory prefetch, ``pre_llm_call`` plugin context), the real
``assemble_api_request`` (prefills, the thinking-only drop and adjacent-user merge, sanitizers) and the Codex Responses
transport with the native gate's own ``context_management``; the provider answers with a native checkpoint, so the
continuation request must cut the pre-checkpoint user item to the 64,000-token retention budget.

The oracle is main's original composition (``[lead][block]["\\n\\n" + plugin]``, the block before the plugin context) cut
by main's own retention functions under the same budget: the request must keep exactly the same characters (so the same
cost), the same plugin prefix and the whole recall block wherever the original keeps it, with the recall last (the
newest fence). Merged prefills, historical rows (live, reloaded), a merge of two turns, changed or absent plugin context,
plugin and user imitations, genuine overflow and the threshold either side of it.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from agent.compaction.modes.native import _text_within_budget, _truncate_input_text_parts, prune_pre_checkpoint_items
from agent.memory_context import build_memory_context_block
from agent.quoted_memory_block import relabel_imitated_memory_block

CODEX = "https://chatgpt.com/backend-api/codex"
BUDGET = 64_000
C149, C36 = "- channel 149", "- channel 36"
PLUGIN = ("Plugin context: router-7 telemetry. " + "uptime nominal; " * 30)[:400]
LEAD = "CURRENT ASK: "
_FENCE = re.compile(r"<memory-context>\n.*?\n\n(.*?)\n</memory-context>", re.DOTALL)


def _ask(size: int) -> str:
    return LEAD + "A" * (size - len(LEAD))


def _provider(recall: str) -> Any:
    from agent.memory_provider import MemoryProvider

    class Scripted(MemoryProvider):
        name = "scripted"  # type: ignore[assignment]

        def is_available(self):
            return True

        def initialize(self, session_id, **kwargs):
            pass

        def get_tool_schemas(self):
            return []

        def prefetch(self, query, *, session_id=""):
            return recall

    return Scripted()


def _agent(home: Any, recall: str, prefill: str = "") -> Any:
    from agent.memory_manager import MemoryManager
    import run_agent

    (home / "config.yaml").write_text("compression:\n  codex_responses_native: true\n  codex_responses_compact_threshold: 2048\n")
    with patch("tools.schemas.get_tool_definitions", lambda **kw: []), patch("tools.schemas.check_toolset_requirements", dict):
        agent = run_agent.AIAgent(model="gpt-5.6-codex", provider="openai-codex", api_mode="codex_responses", base_url=CODEX,
                                  api_key="test-key", quiet_mode=True, skip_context_files=True, skip_memory=True,
                                  enabled_toolsets=[], max_iterations=6)
    agent._cleanup_task_resources = lambda task_id: None
    agent._save_trajectory = lambda *a, **k: None
    agent.context_compressor.threshold_tokens = 10 ** 9
    with patch("hermes_cli.config.load_config", return_value={"memory": {}}):
        agent._memory_manager = MemoryManager()
        agent._memory_manager.add_provider(_provider(recall))
    if prefill:
        agent.prefill_messages = [{"role": "user", "content": prefill}]
    return agent


def _checkpoint() -> Any:
    return SimpleNamespace(output=[SimpleNamespace(type="compaction", encrypted_content="cp")], status="completed",
                           usage=SimpleNamespace(input_tokens=9, output_tokens=1, total_tokens=10), model="gpt-5.6-codex")


def _message(text: str) -> Any:
    return SimpleNamespace(output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text=text)])],
                           usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8), status="completed",
                           model="gpt-5.6-codex")


def _run(agent: Any, user: Any, history: Any, plugin: str, responses: list) -> tuple[dict, list[dict]]:
    sent: list[dict] = []

    def call(kwargs):
        sent.append(copy.deepcopy(kwargs))
        return responses.pop(0)

    with patch.object(agent, "_interruptible_api_call", call), \
            patch("agent.turn_context._collect_pre_llm_call_context", lambda *a, **k: plugin):
        result = agent.run_conversation(user, conversation_history=copy.deepcopy(history) if history is not None else None)
    return result, sent


def _texts(item: dict) -> list[str]:
    c = item.get("content")
    return [c] if isinstance(c, str) else [p.get("text", "") for p in c or []]


def _target(request: dict) -> list[str]:
    """The texts of the user item carrying the big ask in what the provider received."""
    users = [i for i in request["input"] if i.get("role") == "user"]
    return next(_texts(u) for u in users if any(LEAD in t for t in _texts(u)))


def _plugin_kept(plugin: str, text: str) -> int:
    lo, hi = 0, len(plugin)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if plugin[:mid] in text else (lo, mid - 1)
    return lo


def _like_original(sent: list[str], original: list[str], recall: str, plugin: str) -> None:
    """``sent`` keeps what main's ``original`` keeps: per part the same characters, the same plugin prefix, and the whole
    genuine block, last, wherever the original keeps it whole."""
    assert [sorted(t) for t in sent] == [sorted(t) for t in original]
    flat, ctl = "".join(sent), "".join(original)
    if plugin:
        assert _plugin_kept(plugin, flat) == _plugin_kept(plugin, ctl)
    block = build_memory_context_block(recall)
    if block in ctl:
        assert block in flat and _FENCE.findall(flat)[-1] == recall  # the newest fence the request carries
    else:
        assert block not in flat  # a genuine overflow stays an overflow (no false protection)


def _original_list(prefill: str, ask: str, recall: str, plugin: str, budget: int = BUDGET) -> list[str]:
    parts = [*([{"type": "input_text", "text": prefill}] if prefill else []), {"type": "input_text", "text": ask}]
    if recall or plugin:
        ctx = "\n\n".join(x for x in (build_memory_context_block(recall) if recall else "", plugin) if x)
        parts.append({"type": "input_text", "text": ctx})
    return [p["text"] for p in _truncate_input_text_parts(parts, budget, tail=False)]


def _original_string(prefill: str, ask: str, recall: str, plugin: str, budget: int = BUDGET) -> list[str]:
    row = "\n\n".join(x for x in (ask, build_memory_context_block(recall) if recall else "", plugin) if x)
    return [_text_within_budget("\n\n".join(x for x in (prefill, row) if x), budget, tail=False)]


BLOCK149 = len(build_memory_context_block(C149))


@pytest.mark.parametrize("layout", ["list", "string"])
@pytest.mark.parametrize("delta", [-2, -1, 0, 1, 2, 40])
def test_a_merged_prefill_keeps_the_original_retention_and_the_recall_last(tmp_path, monkeypatch, layout, delta):
    """astra r7 finding 1: a user-role prefill merges into the current row, the merged item keeps the prefill's fields.
    ``delta`` places the cut from inside the block (genuine overflow, -2..0) to inside the plugin context."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(tmp_path, C149, prefill="demo")
    room = BUDGET * 4 - 4 - BLOCK149 - delta
    if layout == "list":
        ask = _ask(room)
        _, sent = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
        original = _original_list("demo", ask, C149, PLUGIN)
    else:
        ask = _ask(room - 6)  # "demo\n\n" + ask + "\n\n" + block: the same remaining bytes
        _, sent = _run(agent, ask, None, PLUGIN, [_checkpoint(), _message("done")])
        original = _original_string("demo", ask, C149, PLUGIN)
    assert sent[-1]["input"][0]["type"] == "compaction" and sent[-1].get("context_management")
    _like_original(_target(sent[-1]), original, C149, PLUGIN)
    assert not any(k.startswith("_") for i in sent[-1]["input"] for k in i)  # nothing internal reaches the provider


@pytest.mark.parametrize("variant", ["live", "reload", "plugin-changed", "plugin-absent"])
@pytest.mark.parametrize("layout", ["list", "string"])
def test_a_historical_row_keeps_the_original_retention_and_the_recall_last(tmp_path, monkeypatch, layout, variant):
    """astra r7 finding 2: the row is cut on a later turn (its request copy is historical), replayed live, after a reload
    of the stored rows, and with the plugin context changed or gone on the later turn."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 240) if layout == "list" else _ask(BUDGET * 4 - 242)
    user = [{"type": "text", "text": ask}] if layout == "list" else ask
    first, _ = _run(_agent(tmp_path, C149), user, None, PLUGIN, [_checkpoint(), _message("done")])
    rows = json.loads(json.dumps(first["messages"], default=str)) if variant == "reload" else first["messages"]
    later = {"plugin-changed": "Plugin context: a different hook now. " * 4, "plugin-absent": ""}.get(variant, PLUGIN)
    _, sent = _run(_agent(tmp_path, ""), "short follow-up", rows, later, [_message("again")])
    original = (_original_list if layout == "list" else _original_string)("", ask, C149, PLUGIN)
    _like_original(_target(sent[-1]), original, C149, PLUGIN)


@pytest.mark.parametrize("delta", [-1, 2, 60])
def test_an_older_turn_cut_at_the_boundary_keeps_the_original_retention(tmp_path, monkeypatch, delta):
    """Multi-turn: the current row fits and the budget left runs out inside the older turn's injection, so the older row
    (historical, its own recall and plugin) is the cut one."""
    from agent.compaction.modes.native import _approx_tokens

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    older = "OLDER ASK: router-7 drops on 5 GHz"
    first, _ = _run(_agent(tmp_path, C36), older, None, PLUGIN, [_message("noted")])
    head = "\n\n".join([older, build_memory_context_block(C36)])
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 2 - len(PLUGIN) - len(head) - delta - 8)
    _, sent = _run(_agent(tmp_path, C149), [{"type": "text", "text": ask}], first["messages"], PLUGIN,
                   [_checkpoint(), _message("done")])
    users = [i for i in sent[-1]["input"] if i.get("role") == "user"]
    current = _target(sent[-1])
    assert current == [ask, PLUGIN + "\n\n" + build_memory_context_block(C149)]  # retained whole, in the request's order
    left = BUDGET - sum(_approx_tokens(t) for t in current)
    original = [_text_within_budget(head + "\n\n" + PLUGIN, left, tail=False)]
    _like_original(_texts(users[0]), original, C36, PLUGIN)


@pytest.mark.parametrize("cut", [40, 90, 200])
def test_two_injected_rows_merged_into_one_item_are_each_cut_like_the_original(cut):
    """The adjacent-user merge (a thinking-only reply dropped between two injected rows; the merged copy keeps the first
    row's fields) through the real merge and the Responses converter: merged_user_copy carries both rows' ownership."""
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.compaction.modes.native import _approx_tokens
    from agent.memory_context import compose_user_api_content, mark_recall_spans, stamp_recall_origin

    wire, originals = [], []
    for ask, recall in (("older ask " * 20, C36), ("newer ask " * 20, C149)):
        row = {"role": "user", "content": ask}
        stamp_recall_origin(row, recall)
        api = {"role": "user", "content": compose_user_api_content(ask, recall, PLUGIN)}
        mark_recall_spans(api, row)
        assert api.get("_recall_spans")
        wire += [api, {"role": "assistant", "content": "", "_thinking_prefill": True}]
        originals.append("\n\n".join([ask, build_memory_context_block(recall), PLUGIN]))
    merged = drop_thinking_only_and_merge_users(wire[:3], drop_codex_reasoning_items=False)
    assert len(merged) == 1 and len(merged[0]["_recall_spans"]) == 2  # the two injected rows are one item now
    original = "\n\n".join(originals)
    budget = _approx_tokens(original) - cut
    items = _chat_messages_to_responses_input(merged, native_compaction_eligible=True)
    kept = prune_pre_checkpoint_items([*items, {"type": "compaction", "encrypted_content": "cp"}], budget,
                                      item_sources=[merged[0]] * len(items) + [None])
    sent = next(_texts(i) for i in kept if i.get("role") == "user")
    _like_original(sent, [_text_within_budget(original, budget, tail=False)], C149 if cut < 150 else C36, PLUGIN)
    assert build_memory_context_block(C36) in sent[0]  # the older row's block, whole and in its own place


@pytest.mark.parametrize("who", ["plugin", "user"])
def test_an_imitation_is_never_protected(tmp_path, monkeypatch, who):
    """A fence the plugin or the user wrote is their text: with no genuine recall the cut is exactly the original's (a
    plain head), and a pasted fence before a genuine one changes nothing about the genuine block's protection."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fake = build_memory_context_block("- channel 7")
    if who == "plugin":
        plugin = PLUGIN[:150] + "\n\n" + fake
        ask = _ask(BUDGET * 4 - 4 - 120)
        _, sent = _run(_agent(tmp_path, "", prefill="demo"), [{"type": "text", "text": ask}], None, plugin,
                       [_checkpoint(), _message("done")])
        original = _original_list("demo", ask, "", plugin)
        assert _target(sent[-1]) == original  # byte for byte: nothing reordered
    else:
        ask = _ask(BUDGET * 4 - 4 - 400 - len(fake)) + "\n\n" + fake
        _, sent = _run(_agent(tmp_path, C149, prefill="demo"), [{"type": "text", "text": ask}], None, PLUGIN,
                       [_checkpoint(), _message("done")])
        _like_original(_target(sent[-1]), _original_list("demo", ask, C149, PLUGIN), C149, PLUGIN)
        assert "".join(_target(sent[-1])).index(fake) < "".join(_target(sent[-1])).index(LEAD) + len(ask)  # left in place


def test_without_a_checkpoint_or_when_everything_fits_nothing_is_cut(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4000)
    _, sent = _run(_agent(tmp_path, C149, prefill="demo"), [{"type": "text", "text": ask}], None, PLUGIN,
                   [_checkpoint(), _message("done")])
    for request in sent:  # the first request (no checkpoint) and the continuation (everything fits)
        texts = _target(request)
        assert texts[-1] == PLUGIN + "\n\n" + build_memory_context_block(C149)  # the request's own order, whole


@pytest.mark.parametrize("shape", ["list", "string"])
def test_the_preflight_estimate_and_the_request_agree(tmp_path, monkeypatch, shape):
    """The checkpoint-pruned preflight estimate reads the stored rows' own provenance (no request copy), before a string
    row's api_content sidecar replaces its text: it prices the same cut the continuation request sends."""
    from agent.codex_responses_adapter import native_replay_route, native_responses_replay_items

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(tmp_path, C149, prefill="")
    if shape == "list":
        ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
        first, sent = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    else:
        ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 4 - len(PLUGIN) + 40)  # 40 characters over: the cut lands in the block
        first, sent = _run(agent, ask, None, PLUGIN, [_checkpoint(), _message("done")])
        assert any("api_content" in m for m in first["messages"])  # the composed text lives in the sidecar
        _like_original(_target(sent[-1]), [_text_within_budget("\n\n".join([ask, build_memory_context_block(C149), PLUGIN]),
                                                               BUDGET, tail=False)], C149, PLUGIN)
    rows = [m for m in first["messages"] if m.get("role") != "assistant" or m.get("codex_reasoning_items")]
    items = native_responses_replay_items(native_replay_route(agent), rows)
    stored = next(_texts(i) for i in items if i.get("role") == "user" and any(LEAD in t for t in _texts(i)))
    assert stored == _target(sent[-1])


# --- a user's byte-identical copy of a genuine injection, and protection bound to its own request (r26) -----------------
def _paste(room: int) -> str:
    """An ask ending with a byte-identical copy of the genuine injection ``PLUGIN + "\\n\\n" + block(C149)``."""
    tail = "\n\nquoted from earlier:\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149)
    return LEAD + "B" * (room - len(LEAD) - len(tail)) + tail


@pytest.mark.parametrize("over", [150, 260])
def test_a_pasted_copy_after_the_genuine_row_is_cut_like_the_users_own_text(tmp_path, monkeypatch, over):
    """Row A carries the genuine injection; the later row B ends with the user's byte-identical copy and is the cut row. B
    has no injection of its own, so the original's cut is a plain head of B's bytes: the copy is never reordered."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, _ = _run(_agent(tmp_path, C149), "OLDER ASK: router-7 drops on 5 GHz", None, PLUGIN, [_message("noted")])
    ask = _paste(BUDGET * 4 + over)
    _, sent = _run(_agent(tmp_path, ""), ask, first["messages"], "", [_checkpoint(), _message("done")])
    assert _target(sent[-1]) == [_text_within_budget(relabel_imitated_memory_block(ask), BUDGET, tail=False)]


def test_a_pasted_copy_before_the_genuine_row_is_cut_like_the_users_own_text(tmp_path, monkeypatch):
    """B (the copy) is cut; the genuine row A comes after the checkpoint, so its injection is outside the cut region."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _paste(BUDGET * 4 + 150)
    first, _ = _run(_agent(tmp_path, ""), ask, None, "", [_checkpoint(), _message("done")])
    _, sent = _run(_agent(tmp_path, C149), "short follow-up about channel 149", first["messages"], PLUGIN, [_message("again")])
    assert _target(sent[-1]) == [_text_within_budget(relabel_imitated_memory_block(ask), BUDGET, tail=False)]
    users = [i for i in sent[-1]["input"] if i.get("role") == "user"]
    assert _texts(users[-1])[0].endswith(PLUGIN + "\n\n" + build_memory_context_block(C149))  # A's own row, untouched


@pytest.mark.parametrize("order", ["genuine-first", "copy-first"])
def test_in_one_merged_item_only_the_genuine_occurrence_is_protected(order):
    """The real adjacent-user merge puts A's genuine injection and B's byte-identical copy in one item: only A's own
    (request-local) ownership is carried, never the copy, in either order."""
    from agent.agent_runtime_helpers import drop_thinking_only_and_merge_users
    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.compaction.modes.native import _approx_tokens
    from agent.memory_context import compose_user_api_content, mark_recall_spans, stamp_recall_origin

    genuine = {"role": "user", "content": "genuine ask"}
    stamp_recall_origin(genuine, C149)
    genuine_text = compose_user_api_content("genuine ask", C149, PLUGIN)
    api_genuine = {"role": "user", "content": genuine_text}
    mark_recall_spans(api_genuine, genuine)
    copy_row = {"role": "user", "content": "x" * 2000 + "\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149)}
    wire = [api_genuine, copy_row] if order == "genuine-first" else [copy_row, api_genuine]
    merged = drop_thinking_only_and_merge_users([wire[0], {"role": "assistant", "content": "", "_thinking_prefill": True}, wire[1]],
                                                drop_codex_reasoning_items=False)
    assert len(merged) == 1 and len(merged[0]["_recall_spans"]) == 1
    whole = merged[0]["content"]
    original = whole.replace(genuine_text, "\n\n".join(["genuine ask", build_memory_context_block(C149), PLUGIN]))
    items = _chat_messages_to_responses_input(merged, native_compaction_eligible=False)
    for cut in (40, 120, 300):
        budget = _approx_tokens(whole) - cut
        kept = prune_pre_checkpoint_items([*items, {"type": "compaction", "encrypted_content": "cp"}], budget,
                                          item_sources=[merged[0]] * len(items) + [None])
        sent = next(_texts(i) for i in kept if i.get("role") == "user")[0]
        ctl = _text_within_budget(original, budget, tail=False)
        assert sorted(sent) == sorted(ctl)  # the original's characters, so its cost
        if order == "copy-first":  # the copy is left as typed wherever the cut lands; A is cut like the original
            n = min(len(sent), len(copy_row["content"]))
            assert sent[:n] == ctl[:n] == whole[:n]
            if build_memory_context_block(C149) in ctl[len(copy_row["content"]):]:
                assert sent.endswith(build_memory_context_block(C149))  # A's block whole and last
            else:
                assert sent == ctl  # A's block not kept whole (or A not reached): the original's own head
        else:  # the cut lands in B's copy: a plain head of B's bytes after A's whole row
            assert sent == _text_within_budget(whole, budget, tail=False).replace(
                genuine_text, "genuine ask\n\n" + PLUGIN + "\n\n" + build_memory_context_block(C149))


def test_another_request_with_byte_identical_user_text_but_no_provenance_is_cut_as_typed(tmp_path, monkeypatch):
    """The real assembly marks ownership on its own row copies. Another request on the same agent whose user text is
    byte-identical but built from rows without provenance owns nothing: its copy is cut as typed (the agent holds no
    protection a later request could read)."""
    from agent.turn_request_assembly import assemble_api_request

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    agent._current_turn_timestamp = 0.0
    asm = assemble_api_request(agent, messages=first["messages"], current_turn_user_idx=0, _ext_prefetch_cache="",
                               _plugin_user_context="", active_system_prompt="", pending_moa_prepared_request=None,
                               request_logger=logging.getLogger(__name__))
    rebuilt = [{k: copy.deepcopy(v) for k, v in m.items() if k != "_recall_spans"} for m in asm.api_messages]
    assert [m.get("content") for m in rebuilt] == [m.get("content") for m in asm.api_messages]  # identical user text
    kwargs = agent._build_api_kwargs(rebuilt)                          # the real kwargs builder and converter
    item = next(i for i in kwargs["input"] if i.get("role") == "user" and any(LEAD in t for t in _texts(i)))
    whole = [p["text"] for p in next(m for m in rebuilt if m.get("role") == "user")["content"]]
    assert _texts(item) == [t["text"] for t in _truncate_input_text_parts(
        [{"type": "input_text", "text": t} for t in whole], BUDGET, tail=False)]  # a plain head: nothing reordered
    kwargs = agent._build_api_kwargs(asm.api_messages)                 # the request itself: its own row is protected
    item = next(i for i in kwargs["input"] if i.get("role") == "user" and any(LEAD in t for t in _texts(i)))
    _like_original(_texts(item), _original_list("", ask, C149, PLUGIN), C149, PLUGIN)
    assert len([m for m in asm.api_messages if m.get("_recall_spans")]) == 1  # owned by the request's own row copy
    assert not any(k.startswith("_recall") for k in vars(agent))      # and nothing on the agent


def test_manual_native_compaction_protects_the_stored_rows_by_their_own_provenance(tmp_path, monkeypatch):
    """Manual /compress sends the stored rows through the transport with no request protection: the converter names the
    genuine injections from the rows' own provenance, so the retained row keeps what the original keeps."""
    native = pytest.importorskip("agent.compaction.modes.native")
    if not hasattr(native, "try_native_manual_compaction"):
        pytest.skip("main's manual native compaction is not on this base")
    from agent.transports.codex import ResponsesApiTransport

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    captured: dict = {}
    real = ResponsesApiTransport.build_kwargs

    def spy(self, *args, **kwargs):
        captured["input"] = real(self, *args, **kwargs).get("input")
        raise RuntimeError("stop before the network")

    with patch.object(ResponsesApiTransport, "build_kwargs", spy):
        native.try_native_manual_compaction(agent, first["messages"], system_message="sys", force=True, focus_topic=None)
    assert captured, "the manual compaction payload was not built"
    _like_original(_target({"input": captured["input"]}), _original_list("", ask, C149, PLUGIN), C149, PLUGIN)


def test_a_prefill_carrying_a_copy_is_never_protected(tmp_path, monkeypatch):
    """A configured user-role prefill ending with a byte-identical copy of this turn's genuine injection, merged into the
    row: the retention cut lands inside the prefill's copy, which is cut as written, exactly as the original cuts it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    copy_text = PLUGIN + "\n\n" + build_memory_context_block(C149)
    prefill = "x" * (BUDGET * 4 - 300) + "\n\n" + copy_text
    agent = _agent(tmp_path, C149, prefill=prefill)
    _, sent = _run(agent, [{"type": "text", "text": _ask(2000)}], None, PLUGIN, [_checkpoint(), _message("done")])
    item = next(i for i in sent[-1]["input"] if i.get("role") == "user" and "x" * 100 in "".join(_texts(i)))
    assert _texts(item) == [_text_within_budget(prefill, BUDGET, tail=False)]


@pytest.mark.parametrize("delta", [-2, 0, 2, 40])
def test_a_short_identical_prefill_kept_whole_leaves_the_genuine_injection_protected(tmp_path, monkeypatch, delta):
    """The prefill is exactly a byte-identical copy of this turn's genuine injection, short enough to be kept whole; the
    retention cut lands inside the GENUINE injection of the merged row. The genuine injection is cut like the original
    (main: [prefill][ask][block]["\\n\\n" + plugin]) and the prefill is left as written."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    copy_text = PLUGIN + "\n\n" + build_memory_context_block(C149)
    agent = _agent(tmp_path, C149, prefill=copy_text)
    ask = _ask(BUDGET * 4 - len(copy_text) - 4 - BLOCK149 - delta)
    _, sent = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    texts = _target(sent[-1])
    assert texts[0] == copy_text                                       # the prefill, whole and as written
    _like_original(texts, _original_list(copy_text, ask, C149, PLUGIN), C149, PLUGIN)


def test_selection_that_drops_the_genuine_row_leaves_an_identical_prefill_unprotected(tmp_path, monkeypatch):
    """A context engine's select_context drops the turn that carried the genuine injection; a prefill holding a
    byte-identical copy remains (the request's count of those characters is unchanged). The copy is cut as written."""
    from agent.context_engine import ContextEngine

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    copy_text = PLUGIN + "\n\n" + build_memory_context_block(C149)
    first, _ = _run(_agent(tmp_path, C149), "OLDER ASK: router-7 drops on 5 GHz", None, PLUGIN, [_message("noted")])
    prefill = "x" * (BUDGET * 4 - 300) + "\n\n" + copy_text       # the cut lands inside the prefill's copy
    agent = _agent(tmp_path, "", prefill=prefill)

    def select_context(self, messages, **kwargs):                      # drop the older turn (its genuine row and reply)
        return [m for m in messages if "OLDER ASK" not in json.dumps(m.get("content")) and m.get("content") != "noted"]

    with patch.object(type(agent.context_compressor), "select_context", select_context, create=True):
        assert type(agent.context_compressor).select_context is not ContextEngine.select_context
        _, sent = _run(agent, "short follow-up", first["messages"], "", [_checkpoint(), _message("done")])
    assert "OLDER ASK" not in json.dumps(sent[-1]["input"])            # the genuine row is gone
    item = next(i for i in sent[-1]["input"] if i.get("role") == "user" and "x" * 100 in "".join(_texts(i)))
    assert _texts(item) == [_text_within_budget(prefill, BUDGET, tail=False)]


def test_request_local_ownership_is_never_priced_or_sent():
    """The key the request's own row copies carry is priced like its absence and never reaches the wire."""
    from agent.memory_context import compose_user_api_content, mark_recall_spans, stamp_recall_origin
    from agent.model_metadata import estimate_messages_tokens_rough
    from agent.transports.codex import ResponsesApiTransport

    row = {"role": "user", "content": "ask"}
    stamp_recall_origin(row, C149)
    api = {"role": "user", "content": compose_user_api_content("ask", C149, PLUGIN)}
    mark_recall_spans(api, row)
    assert api.get("_recall_spans")
    bare = {k: v for k, v in api.items() if k != "_recall_spans"}
    assert estimate_messages_tokens_rough([api]) == estimate_messages_tokens_rough([bare])
    kwargs = ResponsesApiTransport().build_kwargs("gpt-5.6-codex", [api], base_url=CODEX, is_codex_backend=True, session_id="s")
    assert "_recall_spans" not in json.dumps(kwargs)


# --- request-only marks originate with Hermes' request copies (r29) -----------------------------------------------------
def _copy_text() -> str:
    return PLUGIN + "\n\n" + build_memory_context_block(C149)


def _foreign_marks() -> dict:
    """``_recall_spans`` values a caller can hand in: one matching the row's own tail, one for other characters, malformed,
    and an instance of Hermes' own mark type the caller made itself (matching)."""
    from agent.memory_context import injection_digest

    c, old = _copy_text(), PLUGIN + "\n\n" + build_memory_context_block(C36)
    owned = len(build_memory_context_block(C149))
    return {"matching": [[0, 0, len(c), owned, injection_digest(c)]],
            "stale": [[0, 0, len(old), len(build_memory_context_block(C36)), injection_digest(old)]],
            "short-span": [[0, 0, len(c)]], "non-int": [["0", 0, len(c), owned, injection_digest(c)]], "string": "garbage",
            "int": 7, "dict": {"part": 0}, "none-span": [None], "nones": [[None] * 5], "own-type": _OwnType(c, owned)}


class _OwnType:
    """Built on first use: an instance of Hermes' own mark type (a revision without it raises there, not at import)."""

    def __init__(self, c: str, owned: int) -> None:
        self.args = (c, owned)

    def build(self) -> Any:
        from agent.memory_context import RecallSpans, injection_digest

        c, owned = self.args
        return RecallSpans(((0, 0, len(c), owned, injection_digest(c)),))


FOREIGN = ["matching", "stale", "short-span", "non-int", "string", "int", "dict", "none-span", "nones", "own-type"]


def _with_mark(row: dict, mark: Any) -> dict:
    mark = mark.build() if isinstance(mark, _OwnType) else mark
    return {**row, "_recall_spans": mark} if mark is not None else row


@pytest.mark.parametrize("mark", [None, *FOREIGN])
def test_a_mark_handed_in_with_the_history_is_never_trusted(tmp_path, monkeypatch, mark):
    """A conversation_history row (an in-process caller's) ends with a byte-identical copy of a genuine injection and
    carries a ``_recall_spans`` value: whatever it is, the request is the one the same rows send without it (a plain head
    of the user's text), nothing raises, and the caller's rows are not written."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _paste(BUDGET * 4 + 150)
    first, _ = _run(_agent(tmp_path, ""), ask, None, "", [_checkpoint(), _message("done")])
    history = copy.deepcopy(first["messages"])
    history[0] = _with_mark(history[0], _foreign_marks().get(mark))
    before = copy.deepcopy(history)
    sent: list[dict] = []

    def call(kwargs):
        sent.append(copy.deepcopy(kwargs))
        return _message("done")

    agent = _agent(tmp_path, "")
    with patch.object(agent, "_interruptible_api_call", call), patch("agent.turn_context._collect_pre_llm_call_context", lambda *a, **k: ""):
        agent.run_conversation("next question", conversation_history=history)  # the caller's own list, not a copy
    assert _target(sent[-1]) == [_text_within_budget(relabel_imitated_memory_block(ask), BUDGET, tail=False)]
    assert history == before and all(type(a.get("_recall_spans")) is type(b.get("_recall_spans")) for a, b in zip(history, before))
    assert "_recall_spans" not in json.dumps(sent, default=str)


@pytest.mark.parametrize("mark", [None, *FOREIGN])
def test_a_mark_on_a_prefill_is_ignored_and_never_breaks_the_merge(tmp_path, monkeypatch, mark):
    """A configured prefill ending with the copy and carrying a ``_recall_spans`` value merges (the real adjacent-user
    merge) with this turn's genuine row: the merge never reads it, the cut inside the prefill is a plain head, the
    configured prefill is not written."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    tail = "\n\nquoted:\n\n" + _copy_text()
    prefill = "PREFILL " + "Q" * (BUDGET * 4 + 150 - 8 - len(tail)) + tail
    agent = _agent(tmp_path, C149)
    agent.prefill_messages = [_with_mark({"role": "user", "content": prefill}, _foreign_marks().get(mark))]
    before = copy.deepcopy(agent.prefill_messages)
    _, sent = _run(agent, [{"type": "text", "text": LEAD + "short ask"}], None, PLUGIN, [_checkpoint(), _message("done")])
    item = next(_texts(u) for u in sent[-1]["input"] if u.get("role") == "user" and any("PREFILL" in t for t in _texts(u)))
    assert item[0] == _text_within_budget(prefill, BUDGET, tail=False) and len(item) == 1
    assert agent.prefill_messages == before


def _manual_payload(agent: Any, rows: list, marker: str) -> list[str]:
    native = pytest.importorskip("agent.compaction.modes.native")
    if not hasattr(native, "try_native_manual_compaction"):
        pytest.skip("main's manual native compaction is not on this base")
    from agent.transports.codex import ResponsesApiTransport

    captured: dict = {}
    real = ResponsesApiTransport.build_kwargs

    def spy(self, *args, **kwargs):
        captured["input"] = real(self, *args, **kwargs).get("input")
        raise RuntimeError("stop before the network")

    with patch.object(ResponsesApiTransport, "build_kwargs", spy):
        native.try_native_manual_compaction(agent, rows, system_message="sys", force=True, focus_topic=None)
    assert captured, "the manual compaction payload was not built"
    return next(_texts(u) for u in captured["input"] if u.get("role") == "user" and any(marker in t for t in _texts(u)))


@pytest.mark.parametrize("mark", ["stale", "matching", "short-span", "string", "int", "own-type"])
def test_stored_rows_carrying_a_foreign_mark_are_marked_from_their_own_provenance(tmp_path, monkeypatch, mark):
    """Manual /compress and the preflight estimate over stored rows the caller hands in: a genuine row carrying a foreign
    value is re-derived from its provenance (protected exactly as without it), and the rows are not written."""
    from agent.codex_responses_adapter import estimate_native_responses_preflight_tokens

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    clean = copy.deepcopy(first["messages"])
    rows = copy.deepcopy(clean)
    rows[0] = _with_mark(rows[0], _foreign_marks()[mark])
    before = copy.deepcopy(rows)
    assert estimate_native_responses_preflight_tokens(agent, rows) == estimate_native_responses_preflight_tokens(agent, clean)
    _like_original(_manual_payload(agent, rows, LEAD), _original_list("", ask, C149, PLUGIN), C149, PLUGIN)
    assert rows == before


@pytest.mark.parametrize("mark", ["matching", "own-type"])
def test_a_stored_paste_carrying_a_matching_mark_is_cut_as_typed(tmp_path, monkeypatch, mark):
    """Manual /compress and the preflight estimate over a stored row ending with the user's copy and a matching foreign
    mark (a list, or an instance of Hermes' type the caller made): a plain head, the estimate of the unmarked rows."""
    from agent.codex_responses_adapter import estimate_native_responses_preflight_tokens

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _paste(BUDGET * 4 + 150)
    agent = _agent(tmp_path, "")
    first, _ = _run(agent, ask, None, "", [_checkpoint(), _message("done")])
    clean = copy.deepcopy(first["messages"])
    rows = copy.deepcopy(clean)
    rows[0] = _with_mark(rows[0], _foreign_marks()[mark])
    assert estimate_native_responses_preflight_tokens(agent, rows) == estimate_native_responses_preflight_tokens(agent, clean)
    assert _manual_payload(agent, rows, LEAD) == [_text_within_budget(ask, BUDGET, tail=False)]


def test_the_iteration_summary_request_carries_no_mark_from_its_rows_or_prefill(tmp_path, monkeypatch):
    """The iteration-limit summary request mints no recall marks: any its stored rows or a prefill carry never reaches
    its rows (the path's own underscore-key sweep), and nothing is written back."""
    from agent.chat_completion_helpers import _iteration_summary_api_messages

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent = _agent(tmp_path, "")
    marks = _foreign_marks()
    agent.prefill_messages = [_with_mark({"role": "user", "content": "PREFILL"}, marks["own-type"])]
    rows = [_with_mark({"role": "user", "content": _paste(400)}, marks["own-type"]), {"role": "assistant", "content": "ok"},
            _with_mark({"role": "user", "content": "again"}, marks["matching"])]
    before = copy.deepcopy(rows)
    api = _iteration_summary_api_messages(agent, rows)
    assert not any("_recall_spans" in m for m in api)
    assert rows == before and "_recall_spans" in agent.prefill_messages[0]


def test_only_spans_hermes_minted_are_read_or_carried():
    """The mark type: minted by recall_spans, carried through the adjacent-user merge, a deepcopy and the send clone; a
    list (a caller's value, or Hermes' own after a JSON round trip) is foreign and never read, merged or unpacked."""
    from agent.conversation_loop import _clone_message_for_send
    from agent.memory_context import (RecallSpans, compose_user_api_content, mark_recall_spans, owned_recall_spans,
                                      resolve_recall_spans, stamp_recall_origin)
    from agent.message_metadata import merged_user_copy

    row = {"role": "user", "content": "ask"}
    stamp_recall_origin(row, C149)
    api = {"role": "user", "content": compose_user_api_content("ask", C149, PLUGIN), "_recall_spans": [[9, 9, 9, 9, "x"]]}
    mark_recall_spans(api, row)
    spans = owned_recall_spans(api)
    assert type(spans) is RecallSpans and resolve_recall_spans(api["content"], spans)
    assert "_recall_spans" not in row  # the source row is never written
    for carried in (copy.deepcopy(api), _clone_message_for_send(api), {**api}):
        assert owned_recall_spans(carried) == spans
    replayed = json.loads(json.dumps(api))
    assert replayed["_recall_spans"] == [list(s) for s in spans] and owned_recall_spans(replayed) is None
    foreign = {"role": "user", "content": "PREFILL", "_recall_spans": "garbage"}
    merged = merged_user_copy(foreign, api, "PREFILL\n\n" + api["content"])
    assert owned_recall_spans(merged) == spans  # the second row's minted spans stand; the foreign value is gone
    assert merged_user_copy(api, foreign, api["content"] + "\n\nX").get("_recall_spans")[0][1] == len("\n\nX")
    assert "_recall_spans" not in merged_user_copy(foreign, {"role": "user", "content": "b", "_recall_spans": [None]}, "a\n\nb")


@pytest.mark.parametrize("mark", ["stale", "matching", "short-span"])
def test_rows_converted_directly_are_marked_from_their_own_provenance(tmp_path, monkeypatch, mark):
    """Stored rows handed straight to the request builder (agent._build_api_kwargs, native gate on; no assembly in between):
    a genuine row carrying a foreign value converts exactly as without it, and the rows are not written."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    ask = _ask(BUDGET * 4 - 4 - BLOCK149 - 40)
    agent = _agent(tmp_path, C149)
    first, _ = _run(agent, [{"type": "text", "text": ask}], None, PLUGIN, [_checkpoint(), _message("done")])
    clean = copy.deepcopy(first["messages"])
    rows = copy.deepcopy(clean)
    rows[0] = _with_mark(rows[0], _foreign_marks()[mark])
    before = copy.deepcopy(rows)
    marked, plain = agent._build_api_kwargs(rows), agent._build_api_kwargs(clean)
    assert marked["input"] == plain["input"] and marked.get("context_management") and rows == before
    _like_original(_target(marked), _original_list("", ask, C149, PLUGIN), C149, PLUGIN)


def test_native_retention_reads_only_spans_hermes_minted():
    """prune_pre_checkpoint_items itself: an item source carrying a list under the key (not Hermes' type) is cut as typed,
    the same spans as Hermes' type are honoured."""
    from agent.memory_context import RecallSpans, injection_digest

    c = _copy_text()
    content = "x" * (BUDGET * 4 - 450) + "\n\n" + c  # cut like the control, the block (before the plugin text) fits
    span = (0, 0, len(c), len(build_memory_context_block(C149)), injection_digest(c))
    item = {"type": "message", "role": "user", "content": content}
    checkpoint = {"type": "compaction", "encrypted_content": "cp"}

    def cut(spans: Any) -> str:
        return prune_pre_checkpoint_items([item, checkpoint], item_sources=[{"role": "user", "content": content, "_recall_spans": spans},
                                                                          None])[1]["content"]

    plain = _text_within_budget(content, BUDGET, tail=False)
    assert build_memory_context_block(C149) not in plain and cut([list(span)]) == plain
    assert build_memory_context_block(C149) in cut(RecallSpans((span,)))  # the block kept whole: the spans were read
