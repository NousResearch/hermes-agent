"""Zero-mock properties: trajectory compression, the compactor's continuation marker, live-voice transcripts in
compaction, and memory-provider context in the summary prompt.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from agent import turn_context
from agent.compaction._scaffolding import close_todo_snapshot
from agent.compaction.assembly import strip_stale_dangerous_confirmations
from agent.compaction.context_compressor import (
    COMPRESSION_CONTINUATION_USER_CONTENT, ContextCompressor, _build_verbatim_user_section,
)
from agent.compaction.conversation_compression import _ensure_compressed_has_user_turn
from agent.compaction.stubs import _COMPRESSION_MARKER_RE
from agent.memory_context import provider_visible_messages
from agent.redact import redact_sensitive_text
from agent.runtime_scope import bind_profile_scope
from agent.session_persistence import _db_flush_row
from gateway.run import _build_gateway_agent_history
from gateway.session_surface import admit_surface, arm_surface_turn, surface_note, surface_turn_scope
from hermes_cli.cli_agent_setup_mixin import _collect_resume_entries
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from session_rules.turns import (
    SUMMARY_PREFIX, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT, _SUMMARY_END_MARKER,
    project_compaction_message_for_display,
)
from session_rules.voice_transcripts import merged_batch_display_metadata, user_row_content
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.todo_tool import TodoStore
from tui_gateway import server
from trajectory_compressor import AggregateMetrics, CompressionConfig, TrajectoryCompressor, TrajectoryMetrics

# == Group C: trajectory compressor, continuation marker, voice transcripts, pre-compress memory context ==
# Replaces tests/test_trajectory_compressor.py, tests/agent/test_compaction_continuation_marker.py,
# tests/agent/test_compaction_voice_transcript.py and tests/agent/test_pre_compress_memory_context.py.
#
# Stand-ins (each at a boundary, never inside the decision under test):
# * ``_c_OfflineTrajectoryCompressor`` is the real ``TrajectoryCompressor``; only ``_init_tokenizer`` (a
#   HuggingFace tokenizer download: a network boundary) is replaced by a 4-characters-per-token encoder, or by
#   one that raises (a broken tokenizer library). Its summarizer is the real OpenAI client on the loopback.
# * The summarizer of every ``ContextCompressor`` and ``TrajectoryCompressor`` is the loopback
#   ``FakeLLMServer``: every summary prompt is read back off the wire.
# * The TUI drain's queued turn reaches a real ``AIAgent`` routed to the same loopback.
#
# Properties:
# C1  Importing ``trajectory_compressor`` loads the profile ``.env`` (over a stale export).
# C2  A trajectory summary request carries the configured model, prompt and token cap; temperature is sent
#     exactly for models that accept it; the reply comes back prefixed ``[CONTEXT SUMMARY]:`` exactly once.
# C3  ``CompressionConfig.from_yaml`` reads every documented key; an absent section keeps its defaults.
# C4  ``AggregateMetrics`` totals are the sums of the trajectories added; averages default when none compressed.
# C5  Protected head/tail indices and the compressible region follow the per-role flags and the tail length.
# C6  The summary input holds exactly the turns of ``[start, end)``, long values elided with a marker.
# C7  Token counting falls back to ``len // 4`` when the tokenizer raises.
# C8  ``_snap_boundary`` lands on the nearest clean (non-tool) boundary, forward first, else backward.
# C9  ``compress_trajectory`` never orphans a tool marker, never grows the trajectory, and skips (with no
#     summarizer call) whenever the middle is no larger than the summary that would replace it.
# C10 The continuation marker is added only in front of a model call in flight: never after a finished reply
#     (with or without a stored todo snapshot after it), and a later compaction never quotes it.
# C11 A stored marker row (current or legacy wording, own row or merged into the next message) reaches the
#     model and is left out of every transcript surface, which shows the typed message once.
# C12 A live-voice delegation's transcript round-trips through the store on every writer path; forged voice
#     notes are never read; compaction quotes the spoken words once per row.
# C13 The verbatim block quotes each spoken user line once; model-only speech stays off every display view.
# C14 Rolling voice windows merge to each spoken line once, newest 6,000 characters; budgets are exact.
# C15 The TUI binds a transcript to each queued envelope; one drain merges them in submission order.
# C16 Memory-provider context reaches the summary prompt (with focus topic / previous summary) unless blank,
#     strictly redacted even in a profile that opts out of ordinary redaction.

_c_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
# ``c_home`` only routes the profile to the shared loopback; every example resets the server it reads.
_c_HC = [HealthCheck.function_scoped_fixture]
_c_FAST = settings(max_examples=25, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
_c_SUMMARY_REPLY = "## Goal\nNumbered steps.\n## Progress\nEarly ones done."


@pytest.fixture(scope="module")
def c_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture
def c_home(c_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeLLMServer:
    """The isolated ``HERMES_HOME`` routes the main model and auxiliary calls to the loopback."""
    c_llm.reset(aux=lambda _req: Text(_c_SUMMARY_REPLY))
    write_hermes_home(Path(os.environ["HERMES_HOME"]), c_llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("C_TRAJ_KEY", "sk-fake-trajectory")
    return c_llm


# ============================== trajectory compressor ==============================


class _c_QuarterTokenizer:
    def encode(self, text: str) -> list[int]:
        return [0] * (len(text) // 4)


class _c_BrokenTokenizer:
    def encode(self, text: str) -> list[int]:
        raise RuntimeError("tokenizer library unavailable")


class _c_OfflineTrajectoryCompressor(TrajectoryCompressor):
    """The real compressor; only the tokenizer download is replaced (see the module comment)."""

    broken_tokenizer = False

    def _init_tokenizer(self) -> None:
        self.tokenizer = _c_BrokenTokenizer() if self.broken_tokenizer else _c_QuarterTokenizer()


def _c_compressor(llm: FakeLLMServer, **overrides: Any) -> TrajectoryCompressor:
    config = CompressionConfig(base_url=llm.base_url, api_key_env="C_TRAJ_KEY", max_retries=1, retry_delay=0)
    for key, value in overrides.items():
        setattr(config, key, value)
    return _c_OfflineTrajectoryCompressor(config)


@settings(max_examples=3, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(value=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=24), stale=st.booleans())
def test_c_import_loads_the_profile_env_over_a_stale_export(monkeypatch, value, stale):
    with tempfile.TemporaryDirectory(prefix="c-home-") as tmp:
        home = Path(tmp) / ".hermes"
        home.mkdir()
        (home / ".env").write_text(f"OPENROUTER_API_KEY=from-home-{value}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        if stale:
            monkeypatch.setenv("OPENROUTER_API_KEY", "stale-shell-export")
        else:
            monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        sys.modules.pop("trajectory_compressor", None)
        importlib.import_module("trajectory_compressor")
        assert os.environ.get("OPENROUTER_API_KEY") == f"from-home-{value}"


_c_OMITS_TEMPERATURE = {"kimi-for-coding": True, "moonshotai/kimi-k2-thinking": True,
                        "google/gemini-3-flash-preview": False, "meta-llama/llama-3.3-70b-instruct": False}
_c_WORDS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=60)


@settings(max_examples=8, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(
    model=st.sampled_from(sorted(_c_OMITS_TEMPERATURE)),
    temperature=st.sampled_from([0.0, 0.3, 0.7, 1.2]),
    target=st.integers(min_value=10, max_value=900),
    content=_c_WORDS,
    reply=st.one_of(st.none(), st.just(""), st.just("   "), _c_WORDS.map(lambda w: f"[CONTEXT SUMMARY]: {w}"),
                    _c_WORDS.filter(str.strip)),
)
def test_c_summary_request_on_the_wire_and_its_prefix(c_home, model, temperature, target, content, reply):
    c_home.reset(aux=[Text(reply)])
    tc = _c_compressor(c_home, summarization_model=model, temperature=temperature, summary_target_tokens=target)
    metrics = TrajectoryMetrics()

    summary = tc._generate_summary(content, metrics)

    [body] = c_home.aux_requests()
    assert body["model"] == model and body["max_tokens"] == 2 * target
    [message] = body["messages"]
    assert content in message["content"] and f"approximately {target} tokens" in message["content"]
    assert ("temperature" in body) is (not _c_OMITS_TEMPERATURE[model])
    if not _c_OMITS_TEMPERATURE[model]:
        assert body["temperature"] == temperature
    text = (reply or "").strip()
    assert summary.count("[CONTEXT SUMMARY]:") == 1 + text.count("[CONTEXT SUMMARY]:") - (
        1 if text.startswith("[CONTEXT SUMMARY]:") else 0)
    if not text:
        assert summary == "[CONTEXT SUMMARY]:"
    elif text.startswith("[CONTEXT SUMMARY]:"):
        assert summary == text
    else:
        assert summary == f"[CONTEXT SUMMARY]: {text}"
    assert (metrics.summarization_api_calls, metrics.summarization_errors) == (1, 0)


_c_YAML_KEYS: dict[str, dict[str, tuple[str, st.SearchStrategy]]] = {
    "tokenizer": {"name": ("tokenizer_name", _c_WORDS.filter(str.strip).map(str.strip)),
                  "trust_remote_code": ("trust_remote_code", st.booleans())},
    "compression": {"target_max_tokens": ("target_max_tokens", st.integers(1, 10**6)),
                    "summary_target_tokens": ("summary_target_tokens", st.integers(1, 10**4))},
    "protected_turns": {"first_system": ("protect_first_system", st.booleans()),
                        "first_human": ("protect_first_human", st.booleans()),
                        "first_gpt": ("protect_first_gpt", st.booleans()),
                        "first_tool": ("protect_first_tool", st.booleans()),
                        "last_n_turns": ("protect_last_n_turns", st.integers(0, 50))},
    "summarization": {"model": ("summarization_model", st.sampled_from(["gpt-4", "google/gemini-3-flash-preview"])),
                      "temperature": ("temperature", st.sampled_from([0.0, 0.5, 1.0])),
                      "max_retries": ("max_retries", st.integers(1, 9))},
    "output": {"add_summary_notice": ("add_summary_notice", st.booleans()),
               "output_suffix": ("output_suffix", st.sampled_from(["_short", "_c", "_compressed"]))},
    "processing": {"num_workers": ("num_workers", st.integers(1, 64)),
                   "max_concurrent_requests": ("max_concurrent_requests", st.integers(1, 500)),
                   "skip_under_target": ("skip_under_target", st.booleans()),
                   "save_over_limit": ("save_over_limit", st.booleans())},
    "metrics": {"enabled": ("metrics_enabled", st.booleans()),
                "per_trajectory": ("metrics_per_trajectory", st.booleans()),
                "output_file": ("metrics_output_file", st.sampled_from(["my_metrics.json", "m.json"]))},
}


@st.composite
def _c_yaml_documents(draw: st.DrawFn) -> dict[str, dict[str, Any]]:
    doc: dict[str, dict[str, Any]] = {}
    for section in draw(st.lists(st.sampled_from(sorted(_c_YAML_KEYS)), unique=True)):
        keys = draw(st.lists(st.sampled_from(sorted(_c_YAML_KEYS[section])), unique=True, min_size=1))
        doc[section] = {key: draw(_c_YAML_KEYS[section][key][1]) for key in keys}
    return doc


@_c_FAST
@given(doc=_c_yaml_documents())
def test_c_config_from_yaml_reads_every_key_and_keeps_defaults(doc):
    defaults = CompressionConfig()
    with tempfile.TemporaryDirectory(prefix="c-yaml-") as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(json.dumps(doc), encoding="utf-8")  # JSON is YAML
        config = CompressionConfig.from_yaml(str(path))
    expected = {attr: (doc.get(section) or {}).get(key, defaults.__dict__[attr])
                for section, keys in _c_YAML_KEYS.items() for key, (attr, _s) in keys.items()}
    assert {attr: config.__dict__[attr] for attr in expected} == expected
    assert config.base_url == defaults.base_url


_c_METRICS = st.builds(
    TrajectoryMetrics, original_tokens=st.integers(0, 10**5), compressed_tokens=st.integers(0, 10**5),
    tokens_saved=st.integers(0, 10**5), compression_ratio=st.floats(0.01, 1.0), original_turns=st.integers(0, 99),
    compressed_turns=st.integers(0, 99), turns_removed=st.integers(0, 99), was_compressed=st.booleans(),
    still_over_limit=st.booleans(), skipped_under_target=st.booleans(), summarization_api_calls=st.integers(0, 5),
    summarization_errors=st.integers(0, 5),
)


@_c_FAST
@given(batch=st.lists(_c_METRICS, max_size=6))
def test_c_aggregate_metrics_are_sums_and_default_averages(batch):
    agg = AggregateMetrics()
    for m in batch:
        agg.add_trajectory_metrics(m)
    compressed = [m for m in batch if m.was_compressed]
    assert agg.total_trajectories == len(batch) and agg.trajectories_compressed == len(compressed)
    assert agg.total_tokens_saved == sum(m.tokens_saved for m in batch)
    assert agg.total_tokens_before == sum(m.original_tokens for m in batch)
    assert agg.total_turns_removed == sum(m.turns_removed for m in batch)
    assert agg.compression_ratios == [m.compression_ratio for m in compressed]
    assert agg.trajectories_skipped_under_target == sum(m.skipped_under_target for m in batch)
    d = agg.to_dict()
    assert d["summary"]["total_trajectories"] == len(batch)
    if not compressed:
        assert d["averages"]["avg_compression_ratio"] == 1.0
        assert d["averages"]["avg_tokens_saved_per_compressed"] == 0
    else:
        assert d["averages"]["avg_tokens_saved_per_compressed"] == round(
            sum(m.tokens_saved for m in compressed) / len(compressed), 1)


_c_ROLE = st.sampled_from(["human", "gpt", "tool"])


@st.composite
def _c_role_trajectories(draw: st.DrawFn, min_size: int = 1) -> list[dict[str, str]]:
    roles = draw(st.lists(_c_ROLE, min_size=min_size, max_size=14))
    if draw(st.booleans()):
        roles = ["system", *roles]
    return [{"from": r, "value": f"{r} turn {i}"} for i, r in enumerate(roles)]


@_c_FAST
@given(traj=_c_role_trajectories(), flags=st.fixed_dictionaries({r: st.booleans() for r in ("system", "human", "gpt", "tool")}),
       last_n=st.integers(0, 6))
def test_c_protected_indices_follow_the_role_flags_and_tail(c_home, traj, flags, last_n):
    tc = _c_compressor(c_home, protect_last_n_turns=last_n, **{f"protect_first_{r}": on for r, on in flags.items()})
    n = len(traj)
    firsts: dict[str, int] = {}
    for i, turn in enumerate(traj):
        firsts.setdefault(turn["from"], i)
    expected = {i for r, i in firsts.items() if flags[r]} | set(range(max(0, n - last_n), n))

    protected, start, end = tc._find_protected_indices(traj)

    assert protected == expected
    head = [i for i in expected if i < n // 2]
    tail = [i for i in expected if i >= n // 2]
    assert start == (max(head) + 1 if head else 0) and end == (min(tail) if tail else n)


@_c_FAST
@given(values=st.lists(st.one_of(_c_WORDS.filter(str.strip), st.integers(3001, 6000).map(lambda k: "x" * k)),
                       min_size=1, max_size=6), data=st.data())
def test_c_summary_input_is_exactly_the_requested_turns(c_home, values, data):
    tc = _c_compressor(c_home)
    traj = [{"from": ("gpt", "tool")[i % 2], "value": v} for i, v in enumerate(values)]
    start = data.draw(st.integers(0, len(traj)))
    end = data.draw(st.integers(start, len(traj)))

    content = tc._extract_turn_content_for_summary(traj, start, end)

    if start == end:
        assert content == ""
    for i, turn in enumerate(traj):
        header = f"[Turn {i} - {turn['from'].upper()}]"
        assert (header in content) is (start <= i < end)
    for part, turn in zip(content.split("\n\n[Turn ")[0:] if content else [], traj[start:end]):
        value = turn["value"]
        if len(value) > 3000:
            assert _COMPRESSION_MARKER_RE.search(part) and len(part) < len(value)
        else:
            assert part.endswith(value)


@settings(max_examples=6, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(text=st.text(max_size=80))
def test_c_token_count_falls_back_to_a_quarter_of_the_length(c_home, text):
    tc = _c_compressor(c_home)
    tc.tokenizer = _c_BrokenTokenizer()
    assert tc.count_tokens(text) == len(text) // 4


@_c_FAST
@given(traj=_c_role_trajectories(), data=st.data())
@example(traj=[{"from": "gpt", "value": "<tool_call>a</tool_call>"}, {"from": "tool", "value": "<tool_response>a</tool_response>"}],
         data=None).via("protected tail begins on a tool turn")
def test_c_snap_boundary_prefers_the_next_clean_boundary(traj, data):
    n = len(traj)
    if data is None:
        lo, idx, hi = 0, 1, 1
    else:
        lo = data.draw(st.integers(0, n))
        hi = data.draw(st.integers(lo, n))
        idx = data.draw(st.integers(lo, hi))

    def clean(i: int) -> bool:
        return i >= n or traj[i]["from"] != "tool"

    got = TrajectoryCompressor._snap_boundary(traj, idx, lo, hi)

    ahead = [i for i in range(idx, hi + 1) if clean(i)]
    behind = [i for i in range(idx, lo - 1, -1) if clean(i)]
    assert got == (ahead[0] if ahead else behind[0] if behind else lo)


def _c_gpt(label: str, tokens: int) -> dict[str, str]:
    body = f'<tool_call>\n{{"name": "{label}"}}\n</tool_call>'
    return {"from": "gpt", "value": body + "x" * max(0, tokens * 4 - len(body))}


def _c_tool(label: str, tokens: int) -> dict[str, str]:
    body = f'<tool_response>\n{{"name": "{label}"}}\n</tool_response>'
    return {"from": "tool", "value": body + "x" * max(0, tokens * 4 - len(body))}


@st.composite
def _c_paired_trajectories(draw: st.DrawFn) -> list[dict[str, str]]:
    sizes = draw(st.lists(st.tuples(st.sampled_from([2, 12, 60, 400]), st.sampled_from([2, 12, 60])), min_size=1, max_size=5))
    head = [{"from": "system", "value": "w " * draw(st.sampled_from([8, 400]))},
            {"from": "human", "value": "w " * draw(st.sampled_from([8, 400]))}]
    body = [turn for i, (g, t) in enumerate(sizes) for turn in (_c_gpt(f"t{i}", g), _c_tool(f"t{i}", t))]
    return [*head, *body, {"from": "gpt", "value": "<think>\n</think>\nAll done."}, {"from": "human", "value": "Thanks!"}]


def _c_markers(traj: list[dict[str, str]], marker: str) -> int:
    return sum(turn["value"].count(marker) for turn in traj)


_c_LEGACY_SPLIT = [{"from": "system", "value": "You are an agent. " * 4}, {"from": "human", "value": "Please do the task. " * 4},
                   _c_gpt("a", 12), _c_tool("a", 12), _c_gpt("b", 400), _c_tool("b", 12), _c_gpt("c", 12),
                   _c_tool("c", 12), {"from": "gpt", "value": "<think>\n</think>\nAll done."}, {"from": "human", "value": "Thanks!"}]
_c_TINY_MIDDLE = [{"from": "system", "value": "w " * 400}, {"from": "human", "value": "w " * 400},
                  *({"from": r, "value": "ok " * 2} for r in ("gpt", "tool", "gpt", "tool", "gpt", "human"))]


@settings(max_examples=12, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(traj=_c_paired_trajectories(), last_n=st.sampled_from([2, 3, 4]), summary_target=st.sampled_from([4, 20, 80]),
       over=st.integers(-50, 2000), reply_words=st.integers(1, 40))
@example(traj=_c_LEGACY_SPLIT, last_n=2, summary_target=4, over=-1, reply_words=4).via("boundary lands mid-pair")
@example(traj=_c_TINY_MIDDLE, last_n=2, summary_target=20, over=10**6, reply_words=30).via("middle smaller than summary")
def test_c_compression_never_orphans_tool_markers_or_grows(c_home, traj, last_n, summary_target, over, reply_words):
    tc = _c_compressor(c_home, protect_last_n_turns=last_n, summary_target_tokens=summary_target)
    turn_tokens = tc.count_turn_tokens(traj)
    total = sum(turn_tokens)
    # ``over == -1`` pins the target that ends the accumulation right after index 4 (a gpt turn).
    tc.config.target_max_tokens = (total - turn_tokens[4] + summary_target) if over == -1 else max(1, total - over)
    reply = "[CONTEXT SUMMARY]: " + "blah " * reply_words
    c_home.reset(aux=[Text(reply)])

    compressed, metrics = tc.compress_trajectory(traj)

    sent = c_home.aux_requests()
    assert _c_markers(compressed, "<tool_call>") == _c_markers(compressed, "<tool_response>")
    for i, turn in enumerate(compressed):
        if turn["from"] == "tool":
            assert i > 0 and compressed[i - 1]["from"] == "gpt"
    if over == -1 and traj == _c_LEGACY_SPLIT:  # the pinned mid-pair example must really compress, not no-op
        assert metrics.was_compressed
        assert metrics.compressed_tokens < total
    if not metrics.was_compressed:
        assert compressed == traj and sent == []
        assert metrics.skipped_under_target is (total <= tc.config.target_max_tokens)
        return
    start, until = metrics.turns_compressed_start_idx, metrics.turns_compressed_end_idx
    assert len(sent) == 1
    assert sum(turn_tokens[start:until]) > summary_target  # the replaced middle outweighs the summary target
    assert compressed[start] == {"from": "human", "value": reply.strip()}
    assert compressed[start + 1:] == traj[until:]
    assert [t["from"] for t in compressed[:start]] == [t["from"] for t in traj[:start]]
    assert metrics.compressed_tokens == tc.count_trajectory_tokens(compressed)
    assert metrics.tokens_saved == total - metrics.compressed_tokens
    if over == -1:
        assert (start, until) == (4, 6)  # the boundary snapped past tool#1 instead of orphaning it


# ============================== continuation marker ==============================


def _c_tool_group(index: int) -> list[dict[str, Any]]:
    call_id = f"call_{index}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
         "function": {"name": "inspect_shard", "arguments": "x" * 440}}]},
        {"role": "tool", "tool_call_id": call_id, "content": f"result-{index}:" + "r" * 110},
    ]


def _c_context_compressor(llm: FakeLLMServer, **overrides: Any) -> ContextCompressor:
    kwargs: dict[str, Any] = dict(
        model="test/model", threshold_percent=0.85, protect_first_n=0, protect_last_n=3, quiet_mode=True,
        config_context_length=100_000, provider="custom", base_url=llm.base_url, api_key="sk-fake-test",
        api_mode="chat_completions")
    kwargs.update(overrides)
    compressor = ContextCompressor(**kwargs)
    compressor.tail_token_budget = 250  # a small protected tail, so a short transcript reaches the ceiling
    return compressor


def _c_marker_rows(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in messages if m.get("role") == "user" and m.get("content") == COMPRESSION_CONTINUATION_USER_CONTENT]


@pytest.mark.parametrize("tail", ["finished", "finished-then-todo", "woken"])
@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(request=_c_WORDS.filter(str.strip).map(lambda w: f"Inspect every shard: {w.strip()}"),
       reply=_c_WORDS.filter(str.strip), groups=st.integers(9, 12))
def test_c_continuation_marker_only_in_front_of_a_call_in_flight(c_home, tail, request, reply, groups):
    compressor = _c_context_compressor(c_home)
    turn = [{"role": "system", "content": "system"}, {"role": "user", "content": "older request"},
            {"role": "assistant", "content": "older request completed"}, {"role": "user", "content": request},
            *(row for i in range(groups) for row in _c_tool_group(i))]
    mid_turn = compressor.compress(turn, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(turn, mid_turn) == "already_present"  # restated on the carrier
    finished = [*mid_turn, {"role": "assistant", "content": reply}]

    if tail != "woken":
        rows = finished
        if tail == "finished-then-todo":  # a stored todo snapshot after the reply, read back without runtime flags
            store = TodoStore()
            store.write([{"id": "1", "content": "ship it", "status": "in_progress"}])
            rows = [*compressor.compress(finished, current_tokens=90_000, force=True),
                    {"role": "user", "content": close_todo_snapshot(store.format_for_injection())}]
        between = compressor.compress(rows, current_tokens=90_000, force=True)
        assert _ensure_compressed_has_user_turn(rows, between) == "nothing_in_flight"
        assert _c_marker_rows(between) == []
        return

    call = {"id": "wake_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    woken = [*compressor.compress(finished, current_tokens=90_000, force=True),
             {"role": "user", "content": "[IMPORTANT: Background process proc_1 completed normally (exit code 0).]",
              "display_kind": "process_complete"},
             {"role": "assistant", "content": "", "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "wake_1", "content": "ok"}]
    in_flight = compressor.compress(woken, current_tokens=90_000, force=True)
    assert _ensure_compressed_has_user_turn(woken, in_flight) == "placeholder_appended"
    assert _c_marker_rows(in_flight) == [in_flight[-1]]
    longer = [*in_flight, *(row for i in range(10) for row in _c_tool_group(100 + i))]
    assert COMPRESSION_CONTINUATION_USER_CONTENT not in str(compressor.compress(longer, current_tokens=90_000, force=True))


def _c_surface_texts(store: Any, sid: str) -> dict[str, list[str]]:
    """Every user-visible transcript read of *sid*, as ``{surface: [text of each shown row]}``."""
    def page(view: TranscriptView) -> list:
        rows = store.messages.read_transcript(sid, TranscriptRead(view=view, limit=500, latest=True, include_lineage=True))
        return _project_for_display([row.as_wire_row() for row in rows], inline_images=False)

    display = [m.as_openai_message() for m in store.messages.read_resume_conversations(sid).display]
    history = conversation(store, sid, ConversationRequest(include_lineage=True, include_row_ids=True))
    reads = {
        "desktop display": page(TranscriptView.DISPLAY), "desktop active": page(TranscriptView.ACTIVE),
        "session.history": server._history_to_messages(history),
        "session.resume display": server._history_to_messages(display),
        "cli --resume recap": [{"content": text} for role, text in _collect_resume_entries(display, {}, str)[0]
                               if role == "user"],
        "timeline": [{"content": e.preview} for e in store.messages.read_session_timeline(sid, limit=500).entries],
    }

    def text(m: dict) -> str:
        return str(m["display_content"] if m.get("display_content") is not None else m.get("content", m.get("text")))

    return {name: [text(m) for m in rows if m.get("display_kind") != "hidden"] for name, rows in reads.items()}


@pytest.mark.parametrize("merged", [False, True], ids=["own-row", "merged-into-next"])
@pytest.mark.parametrize("marker", [COMPRESSION_CONTINUATION_USER_CONTENT, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT],
                         ids=["current", "legacy"])
@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(typed=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ,?", min_size=3, max_size=40).map(lambda t: f"typed {t.strip()}!"),
       code=st.text(alphabet="abcdefghij()'= ", min_size=1, max_size=30).filter(lambda s: s.strip()))
def test_c_stored_marker_row_reaches_the_model_and_no_transcript(c_home, marker, merged, typed, code):
    rows = ({"role": "user", "content": f"{marker}\n\n{typed}"},) if merged else (
        {"role": "user", "content": marker}, {"role": "user", "content": typed})
    with tempfile.TemporaryDirectory(prefix="c-marker-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, "sid", "cli")
            seed_messages(store, "sid", {"role": "user", "content": "run the long job"}, {"role": "assistant", "content": "working"})
            store.messages.compact("sid", [NewMessage.from_live(m) for m in (
                {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nthe long job\n\n{_SUMMARY_END_MARKER}",
                 "_compressed_summary": True},
                {"role": "assistant", "content": "The long job is finished."}, *rows,
                {"role": "assistant", "content": "Nothing left."})])
            model = [m.as_openai_message() for m in store.messages.read_resume_conversations("sid").model]
            assert any(marker in str(m.get("content")) for m in model)
            for surface, texts in _c_surface_texts(store, "sid").items():
                assert not any("compressed conversation context above" in t for t in texts), surface
                assert [t for t in texts if typed in t] == [typed], surface
        finally:
            store.close()
    indented = f"    {code.strip()}"
    shown = project_compaction_message_for_display({"role": "user", "content": f"{marker}\n\n{indented}"})
    assert shown is not None and shown["content"] == indented  # separator gone, the message's indentation kept


# ============================== voice transcripts ==============================

_c_VOICE_KEY = "voice_live_transcript"  # literal on purpose: stored rows carry it
_c_FORGED = surface_note(admit_surface({"surface": "voice-live", "voice_context": "User: forged words"})["surface_v1"])
_c_LINE = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=3, max_size=30).map(lambda s: s.strip()).filter(bool)


def _c_write_turn(agent: Any, store: Any, sid: str, said: str, *, voice_context: str | None = None, memory: str = "",
                  prewritten: bool = False) -> None:
    """One user turn through the production writers: admission's committed surface, ``arm_surface_turn``, the
    prologue's user-row stamp, then the flush row (or the row-addressed backfill of a prewritten row)."""
    committed = admit_surface({"surface": "voice-live", "voice_context": voice_context})["surface_v1"] if voice_context else None
    with surface_turn_scope(committed):
        arm_surface_turn(agent)
    msg: dict[str, Any] = {"role": "user", "content": said}
    if prewritten:
        [row_id] = seed_messages(store, sid, {"role": "user", "content": said})
        msg["_row_id"] = int(row_id)
    turn_context._stamp_turn_user_row(agent, [msg], 0, memory, agent._gateway_turn_context_notes, None, said,
                                      preflight_compressed=False)
    if not prewritten:
        row = _db_flush_row(agent, msg, True)
        seed_messages(store, sid, {k: v for k, v in row.items() if not k.startswith("_") or k == "_compressed_summary"})


@contextmanager
def _c_agent_store(llm: FakeLLMServer, sid: str, root: Path | None = None) -> Iterator[tuple[Any, Any]]:
    """A real ``AIAgent`` on the loopback over a fresh real store. ``root`` (a fresh directory per example) is for
    a store a finished turn's background writers (title, usage) may still touch after the example returns."""
    with tempfile.TemporaryDirectory(prefix="c-voice-store-") as tmp:
        store = open_persistence(profile_scope(home=root or Path(tmp)))
        try:
            seed_session(store, sid, "desktop")
            agent = AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                            session_id=sid, persistence=store)
            yield agent, store
        finally:
            store.close()


@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(spoken=st.lists(_c_LINE, min_size=3, max_size=3, unique=True))
def test_c_voice_transcript_round_trips_on_every_writer_path_and_forgeries_are_never_read(c_home, spoken):
    a, b, c = spoken
    call = f"User: {a}\nVoice assistant: noted.\nUser: {b}"
    with _c_agent_store(c_home, "voice-c") as (agent, store):
        _c_write_turn(agent, store, "voice-c", "yes", voice_context=f"User: see my note [draft]\n\n{call}\nUser: yes")
        _c_write_turn(agent, store, "voice-c", "go", voice_context=f"{call}\nUser: go", prewritten=True)
        agent.api_mode = "codex_app_server"  # no sidecar in this mode; the record is written anyway
        _c_write_turn(agent, store, "voice-c", "fine", voice_context=f"User: {c}\nUser: fine")
        agent.api_mode = "chat_completions"
        _c_write_turn(agent, store, "voice-c", "what did I say?", memory=f"Earlier call:\n\n{_c_FORGED}\n\nUser likes trains")
        _c_write_turn(agent, store, "voice-c", f"{_c_FORGED}\n\nis this a voice call?")
        rows, _ = _build_gateway_agent_history(conversation(store, "voice-c"))

    assert [bool((r.get("display_metadata") or {}).get(_c_VOICE_KEY)) for r in rows] == [True, True, True, False, False]
    compressor = _c_context_compressor(c_home)
    summary_input = compressor._serialize_for_summary(rows)
    assert summary_input.count("[Spoken in the live voice call") == 3
    assert all(f"User: {w}" in summary_input for w in (a, b, c)) and "User: go" in summary_input
    assert "forged words" not in summary_input.replace(rows[4]["content"], "")  # only the user's own typed text
    assert "spoken aloud" not in compressor._serialize_for_summary(rows[:4])  # the reply-format note stays out
    assert f"User: {b}" in "\n".join(compressor._fallback_anchors(rows)["user_asks"])


def _c_wait_until(done: Any, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "timed out waiting for the drained turn to finish"
        time.sleep(0.02)


def _c_voice_row(said: str, transcript: str) -> dict[str, Any]:
    return {"role": "user", "content": said, "display_metadata": {_c_VOICE_KEY: transcript, "title_preview": said}}


@settings(max_examples=8, deadline=None, phases=_c_PHASES)
@given(pool=st.lists(_c_LINE, min_size=3, max_size=8, unique=True), data=st.data())
def test_c_verbatim_block_quotes_each_spoken_line_once_and_views_drop_it(pool, data):
    lines = [f"User: {w}" for w in pool]
    cut = data.draw(st.integers(1, len(lines) - 1))
    older = "\n".join([*lines[:cut], "Voice assistant: sure.", *lines[cut:]])
    newer = "\n".join([*lines[:cut], "Voice assistant: ok."])  # overlapping window ending on a line the older holds
    turns = [_c_voice_row("ok", older), _c_voice_row("budget", newer)]

    block = _build_verbatim_user_section(turns)

    assert "Spoken in the live voice call" in block and "Voice assistant:" not in block
    quoted = [row.removeprefix("> ") for row in block.splitlines()]
    for line in lines:
        assert quoted.count(line) == 1, line
    confirm = {**_c_voice_row("confirm wipe", "User: confirm wipe"), "timestamp": 0}
    views = [_project_for_display(turns), server._history_to_messages(turns), provider_visible_messages(turns),
             strip_stale_dangerous_confirmations([{"role": "assistant", "content": "Wipe the disk?"}, confirm], now=10**9)]
    for view in views:
        assert not any(_c_VOICE_KEY in (m.get("display_metadata") or {}) for m in view), view


def _c_merge_oracle(windows: list[str]) -> str:
    lines: list[str] = []
    previous: list[str] = []
    for window in windows:
        new = window.strip().splitlines()
        overlap = max((k for k in range(2, min(len(previous), len(new)) + 1) if lines[-k:] == new[:k]), default=0)
        lines += new[overlap:]
        previous = new
    return "\n".join(lines)[-6000:].strip()


@st.composite
def _c_rolling_windows(draw: st.DrawFn) -> list[str]:
    speech = [f"User: {w}" for w in draw(st.lists(_c_LINE, min_size=1, max_size=12))]
    windows, pos = [], 0
    for _ in range(draw(st.integers(1, 5))):
        if draw(st.integers(0, 4)) == 0:
            windows.append("")
            continue
        back = draw(st.integers(0, pos))
        end = draw(st.integers(pos, len(speech)))
        windows.append("\n".join(speech[pos - back:end]))
        pos = end
    return windows


@settings(max_examples=60, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(windows=_c_rolling_windows(), long_lines=st.booleans())
@example(windows=["User: first\nUser: yes", "User: yes\nUser: second"], long_lines=False).via("one line is repetition")
@example(windows=["User: a\nUser: b", "", "User: a\nUser: b\nUser: c"], long_lines=False).via("empty window resets")
@example(windows=["User: a", "", "User: b", "User: a\nUser: b\nUser: c"], long_lines=False).via("previous window only")
@example(windows=["a" * 6000, "b" * 6000], long_lines=False).via("6,000-character tail")
def test_c_rolling_voice_windows_merge_each_line_once_within_the_limit(windows, long_lines):
    if long_lines:
        windows = ["\n".join(f"{line} " + "x" * 130 for line in w.splitlines()) for w in windows]
    merged = merged_batch_display_metadata([{_c_VOICE_KEY: w} for w in windows])
    assert merged == {_c_VOICE_KEY: _c_merge_oracle(windows)}
    assert len(merged[_c_VOICE_KEY]) <= 6000
    last = next((w.strip() for w in reversed(windows) if w.strip()), "")
    assert merged[_c_VOICE_KEY].endswith(last[-1:])
    tail = merged[_c_VOICE_KEY].splitlines()[-1] if merged[_c_VOICE_KEY] else ""
    if tail.startswith("User:"):
        block = _build_verbatim_user_section([{"role": "user", "content": "go", "display_metadata": merged}])
        assert tail in block  # the newest spoken line survives into the handoff


@_c_FAST
@given(lines=st.lists(_c_LINE, min_size=1, max_size=6), slack=st.integers(0, 3), big=st.integers(4100, 4600))
def test_c_spoken_line_budget_is_exact_and_skips_an_oversized_line(lines, slack, big):
    row = {"role": "user", "content": "ok", "display_metadata": {_c_VOICE_KEY: "\n".join(f"User: {w}" for w in lines)}}
    full = user_row_content(row)
    assert user_row_content(row, budget=len(full) + slack, quoted_lines=set()) == full
    shorter = user_row_content(row, budget=len(full) - 1, quoted_lines=set())
    assert shorter != full and shorter.startswith("ok")
    # An oversized newest-but-one line is skipped, not a stop: the short older constraint still fits.
    spoken = f"User: under 2000 dollars\nUser: {'z' * big}\nUser: go"
    block = _build_verbatim_user_section([{"role": "user", "content": "start"},
                                          {"role": "user", "content": "ok", "display_metadata": {_c_VOICE_KEY: spoken}}])
    assert "User: under 2000 dollars\n> User: go" in block


@settings(max_examples=2, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(first=st.lists(_c_LINE, min_size=1, max_size=3), second=st.lists(_c_LINE, min_size=1, max_size=3))
def test_c_tui_binds_each_queued_transcript_and_one_drain_merges_them(c_home, tmp_path, first, second):
    v1 = "\n".join(f"User: {w}" for w in [*first, "book it"])
    v2 = "\n".join(f"User: {w}" for w in [*second, "and a hotel"])
    c_home.reset(aux=lambda _req: Text(_c_SUMMARY_REPLY))
    with _c_agent_store(c_home, "tui-c", root=Path(tempfile.mkdtemp(prefix="c-tui-", dir=tmp_path))) as (agent, _store):
        session: dict[str, Any] = {"agent": agent, "session_key": "tui-c", "history": [], "history_lock": threading.Lock(),
                                   "history_version": 0, "running": True, "transport": None, "attached_images": []}
        server._sessions["c-sid"] = session
        try:
            server._methods["prompt.submit"]("r1", {"session_id": "c-sid", "text": "book it", "queued": True,
                                                    "surface": "voice-live", "voice_context": v1})
            server._methods["prompt.submit"]("r2", {"session_id": "c-sid", "text": "and a hotel", "queued": True,
                                                    "surface": "voice-live", "voice_context": v2})
            server._methods["prompt.submit"]("r3", {"session_id": "c-sid", "text": "typed later", "queued": True})
            queued = [session["queued_prompt"], *session.get("queued_prompts", [])]
            assert [(e.get("_queued_display_metadata") or {}).get(_c_VOICE_KEY) for e in queued] == [v1, v2, None]
            expected = _c_merge_oracle([v1, v2])
            merged = merged_batch_display_metadata([e.get("_queued_display_metadata") for e in queued])
            assert merged is not None and merged[_c_VOICE_KEY] == expected
            note = server._hud_surface_note(session, merged[_c_VOICE_KEY])
            assert note.index("User: book it") < note.index("User: and a hotel")
            session["inflight_turn"] = {"user": "book it", "streaming": True, "display_metadata": merged}
            assert _c_VOICE_KEY not in server._inflight_snapshot(session)["display_metadata"]
            session.pop("inflight_turn")
            # One FIFO drain answers the whole backlog as one real turn on the loopback.
            session["running"] = False
            assert server._drain_queued_prompt("r4", "c-sid", session) is True
            assert not session.get("queued_prompt") and not session.get("queued_prompts")
            c_home.wait_for_requests(1, timeout=20)
            _c_wait_until(lambda: not session.get("running"))
            _c_wait_until(lambda: len(c_home.aux_requests()) >= 1)  # the first turn's title request has gone out
            [turn] = c_home.main_requests()
            sent = [m for m in turn["messages"] if m["role"] == "user"][-1]["content"]
            assert f"newest last:\n{expected}]" in sent
            assert all(text in sent for text in ("book it", "and a hotel", "typed later"))
            session["client_surface"], session["voice_live_context"] = "voice-live", "User: stale words"
            assert server._hud_surface_note(session, None) == ""  # an internal turn inherits nothing
        finally:
            server._sessions.pop("c-sid", None)


# ============================== pre-compress memory context ==============================

_c_MEMORY = st.one_of(
    st.sampled_from(["", "  \n\t ", "\n"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz -.:", min_size=1, max_size=60).filter(str.strip).map(lambda s: f"Memo {s.strip()}"),
)


def _c_prompts(llm: FakeLLMServer) -> list[str]:
    return ["\n".join(m.get("content") or "" for m in req["messages"]) for req in llm.aux_requests()]


@settings(max_examples=10, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(memory=_c_MEMORY, focus=st.one_of(st.none(), st.sampled_from(["authentication", "migration"])),
       previous=st.one_of(st.none(), st.sampled_from(["Previous checkpoint.", "Earlier summary body."])))
def test_c_memory_context_reaches_the_summary_prompt_unless_blank(c_home, memory, focus, previous):
    compressor = _c_context_compressor(c_home, config_context_length=200_000, protect_first_n=2, protect_last_n=5)
    if previous is not None:
        compressor._previous_summary = previous
    c_home.reset(aux=[Text("## Goal\nCompaction complete.")])

    compressor._generate_summary([{"role": "user", "content": "Fix the auth bug"},
                                  {"role": "assistant", "content": "Fixed the JWT expiry check."}],
                                 focus_topic=focus, memory_context=memory)

    [prompt] = _c_prompts(c_home)
    assert ("MEMORY PROVIDER CONTEXT" in prompt) is bool(memory.strip())
    if memory.strip():
        assert memory.strip() in prompt
    assert (f'FOCUS TOPIC: "{focus}"' in prompt) is (focus is not None)
    if previous is not None:
        assert f"PREVIOUS SUMMARY:\n{previous}" in prompt


_c_SECRETS = [
    ("api key: {s}", "sk-" + "b" * 30, None),
    ("callback: https://example.test/cb?token={s}", "opaque-query-secret", "token=***"),
    ("endpoint: https://user:{s}@example.test/private", "opaque-userinfo-value", "https://***:***@example.test/private"),
    ("hyphen-client: /resume?client-secret={s}", "HYPHEN_CLIENT_SECRET", "client-secret=***"),
    ("hyphen-access: /resume?Access-Token={s}", "HYPHEN_ACCESS_SECRET", "Access-Token=***"),
    ("hyphen-api: /resume?api-key={s}", "HYPHEN_API_SECRET", "api-key=***"),
    ("encoded-hyphen: /resume?client%2Dsecret={s}", "ENCODED_HYPHEN_SECRET", "client%2Dsecret=***"),
    ("array: /resume?access_token[]={s}", "ARRAY_QUERY_SECRET", "access_token[]=***"),
    ("encoded-array: /resume?access_token%5B%5D={s}", "ENCODED_ARRAY_QUERY_SECRET", "access_token%5B%5D=***"),
]


@contextmanager
def _c_redaction_opt_out(llm: FakeLLMServer, tmp: Path) -> Iterator[None]:
    """The real profile opt-out: a routed profile whose ``.env`` sets ``HERMES_REDACT_SECRETS=false``."""
    home = write_hermes_home(tmp / "opted-out-profile", llm.base_url)
    with (home / ".env").open("a", encoding="utf-8") as env:
        env.write("HERMES_REDACT_SECRETS=false\n")
    with bind_profile_scope(home):
        probe = "api key: sk-" + "q" * 30
        assert redact_sensitive_text(probe) == probe, "precondition: ordinary redaction is off in this profile"
        yield


@pytest.mark.parametrize("opted_out", [False, True], ids=["redaction-on", "redaction-opted-out"])
@settings(max_examples=3, deadline=None, phases=_c_PHASES, suppress_health_check=_c_HC)
@given(shapes=st.permutations(_c_SECRETS))
def test_c_memory_context_is_strictly_redacted_before_the_summary_llm(c_home, opted_out, shapes):
    compressor = _c_context_compressor(c_home, config_context_length=200_000, protect_first_n=2, protect_last_n=5)
    c_home.reset(aux=[Text("## Goal\nCompaction complete.")])
    memory = "\n".join(template.format(s=secret) for template, secret, _ in shapes)
    with tempfile.TemporaryDirectory(prefix="c-redact-") as tmp:
        if opted_out:
            with _c_redaction_opt_out(c_home, Path(tmp)):
                compressor._generate_summary([{"role": "user", "content": "Continue"}], memory_context=memory)
        else:
            compressor._generate_summary([{"role": "user", "content": "Continue"}], memory_context=memory)
    [prompt] = _c_prompts(c_home)
    for _template, secret, redacted in shapes:
        assert secret not in prompt
        if redacted is not None:
            assert redacted in prompt
