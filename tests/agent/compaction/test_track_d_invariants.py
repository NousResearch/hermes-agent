"""Track D invariants: compaction must neither fail a turn nor repeat what it restates (zero mocks).

Every case drives the shipped code: a real ``ContextCompressor`` (the summary model is the only stand-in,
answered through the ``_call_summary_llm`` seam the pipeline properties use), real subagent brief and
output-contract builders, real skill invocation turns built from a skill on disk, and a real plugin host
subprocess for the hosted context engine. The invariants:

D1. A delegated child's task brief, task pin and output-schema correction each appear once in the compacted
    transcript, however many passes run: the restated in-flight request is not also quoted by the summary.
D2. A ``/skill`` turn restated after one compaction is still a skill turn on the next: its body is never
    quoted as the user's words, its skill keeps exactly one prune marker, and a skill that failed to load
    gets none.
D3. A plugin engine whose own trigger sits above its window and refuses the capped trigger (a hosted proxy
    reports that as a ``RuntimeError``) never fails the turn that resolves the route plan.
D4. A protected head that alone exceeds the context window cannot block every later turn: ``compress()``
    brings the transcript inside the window and archives the shortened head row byte-exact.
"""

from __future__ import annotations

import functools
import json
import sys
import tempfile
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import hermes_scope
import hermes_yaml as yaml
import pytest
from hypothesis import HealthCheck, example, given, settings, strategies as st

from agent.compaction.route_plan import adopt_plan_trigger, engine_policy, route_plan_for_agent
from agent.compaction.context_compressor import ContextCompressor
from agent.context_engine import ContextEngine
from agent.model_metadata import estimate_messages_tokens_rough
from agent.subagents.output_schema import append_output_contract, build_retry_message, validate_output
from agent.subagents.progress import child_task_message
from hermes_cli.plugin_host_wire import PluginHostError

Row = dict[str, Any]
SLOW = settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _isolated_home(test: Callable[..., None]) -> Callable[..., None]:
    """Each generated example compacts in its own Hermes home (archives under ``<home>/cache/pruned``)."""

    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        with tempfile.TemporaryDirectory(prefix="track-d-") as home, hermes_scope.push_state(home=home):
            test(*args, **kwargs)

    return run


class _Summariser(ContextCompressor):
    """The shipped compressor; its summary-model call answers with text that quotes no sentinel."""

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        return ("## Goal\nFinish the delegated task.\n## Progress\nRan several commands; outputs were long.\n"
                "## Next Steps\nAnswer in the required format.")


def _compressor(*, window: int = 16_384, first: int = 3, last: int = 6, pin: bool = False) -> _Summariser:
    c = _Summariser(model="fake-model", quiet_mode=True, protect_first_n=first, protect_last_n=last,
                    config_context_length=window, provider="custom", base_url="http://127.0.0.1:9/v1")
    c.pin_task_turn = pin
    return c


def _text(row: Row) -> str:
    content = row.get("content")
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def _count(rows: list[Row], needle: str) -> int:
    return sum(_text(r).count(needle) for r in rows)


class _Calls:
    """Tool-call rows with ids unique within one transcript."""

    def __init__(self) -> None:
        self.n = 0

    def call(self, name: str, args: dict[str, Any], result: str) -> list[Row]:
        self.n += 1
        cid = f"call_{self.n}"
        return [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": cid, "content": result}]

    def rounds(self, n: int, size: int = 900) -> list[Row]:
        out: list[Row] = []
        for _ in range(n):
            out += self.call("terminal", {"command": f"ls src/part{self.n}"}, f"src/part{self.n}/file.py\n" + "x" * size)
        return out


# -- D1: brief, task pin and schema correction appear once per compacted transcript ----------------------


USER_INPUT = "EXACT-USER-INPUT-7f3a: count the .py files under src/ and report them as JSON"
PIN = "TASK-PIN-SENTINEL-91c2 only count files tracked by git"
SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
CORRECTION_KEY = "rejected by the output contract validator"


def _correction() -> str:
    ok, errors = validate_output('{"count": "three"}', SCHEMA)
    assert not ok
    return append_output_contract(build_retry_message(errors), SCHEMA)


@SLOW
@given(pin=st.booleans(), before=st.integers(6, 10), after=st.integers(4, 8), extra=st.integers(8, 12))
@example(pin=True, before=8, after=6, extra=10)
@_isolated_home
def test_brief_pin_and_schema_correction_appear_once_across_compactions(pin, before, after, extra):
    calls = _Calls()
    brief = child_task_message(USER_INPUT, append_output_contract(PIN + "\n" + "background detail " * 120, SCHEMA))
    rows: list[Row] = [{"role": "system", "content": "You are a delegated subagent."},
                       {"role": "user", "content": brief, "message_uid": "brief-1"}]
    rows += calls.rounds(before)
    rows += [{"role": "assistant", "content": "There are three files."},
             {"role": "user", "content": _correction(), "message_uid": "corr-1"}]
    rows += calls.rounds(after)
    c = _compressor(pin=pin)
    first = c.compress(rows, current_tokens=15_000, force=True)
    second = c.compress(first + calls.rounds(extra), current_tokens=15_000, force=True)
    assert c.compression_count == 2
    for out in (first, second):
        assert (_count(out, USER_INPUT), _count(out, PIN), _count(out, CORRECTION_KEY)) == (1, 1, 1)


# -- D2: a restated /skill turn stays a skill turn --------------------------------------------------------


ALPHA, MISSING = "track-d-skill-alpha", "track-d-skill-missing-zz9"
ALPHA_BODY = "ALPHA-BODY-SENTINEL-55e1: always run the linter before committing."


def _marker(name: str) -> str:
    return f"skill_view(name='{name}')]"


@pytest.fixture
def skill_turns() -> tuple[str, str]:
    """A real ``/skill`` invocation turn for a skill on disk, and a real failed ``skill_view`` payload."""
    from agent.skill_commands import build_skill_invocation_message, resolve_skill_command_key
    from hermes_constants import get_hermes_home
    from tools.skills_tool import skill_view

    skill_dir = get_hermes_home() / "skills" / "probe" / ALPHA
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {ALPHA}\ndescription: Use when probing compaction. Probe skill.\n---\n\n# Probe Alpha\n\n"
        f"{ALPHA_BODY}\n\n" + "Step detail line for the probe skill.\n" * 60, encoding="utf-8")
    key = resolve_skill_command_key(ALPHA, interactive=True)
    assert key is not None
    turn = build_skill_invocation_message(key, "please lint and commit the change")
    assert turn and ALPHA_BODY in turn
    missing = skill_view(MISSING)
    assert json.loads(missing).get("success") is False
    return turn, missing


@settings(SLOW, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(filler=st.integers(9, 13), extra=st.integers(6, 10), with_missing=st.booleans())
@example(filler=10, extra=8, with_missing=False)
def test_restated_skill_turn_keeps_one_body_and_one_marker(skill_turns, filler, extra, with_missing):
    turn, missing_payload = skill_turns
    with tempfile.TemporaryDirectory(prefix="track-d-") as home, hermes_scope.push_state(home=home):
        calls = _Calls()
        rows: list[Row] = [{"role": "system", "content": "sys"},
                           {"role": "user", "content": turn, "message_uid": "u-slash-1"}]
        if with_missing:
            rows += calls.call("skill_view", {"name": MISSING}, missing_payload)
        rows += calls.rounds(filler, size=1500)
        c = _compressor()
        first = c.compress(rows, current_tokens=15_000, force=True)
        second = c.compress(first + calls.rounds(extra, size=1500), current_tokens=15_000, force=True)
        assert c.compression_count == 2
        for out in (first, second):
            assert _count(out, ALPHA_BODY) <= 1
            assert _count(out, _marker(ALPHA)) <= 1
            assert _count(out, _marker(MISSING)) == 0  # a skill that never loaded is never marked as pruned
        # The second pass compacted the restated turn: its skill keeps one marker and its body one copy.
        assert _count(second, _marker(ALPHA)) == 1


# -- D3: a refused trigger write never fails the turn ----------------------------------------------------


WINDOW, OWN_TRIGGER = 100_000, 200_000


class _RefusingTrigger(ContextEngine):
    """A plugin engine whose trigger is above its window and whose setter refuses any change with *error*."""

    def __init__(self, error: BaseException, window: int = WINDOW, trigger: int = OWN_TRIGGER) -> None:
        self.context_length = window
        self._trigger, self._error = trigger, error

    @property
    def name(self) -> str:
        return "refusing-trigger"

    @property
    def threshold_tokens(self) -> int:  # type: ignore[override]
        return self._trigger

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        raise self._error

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages


_REFUSALS = st.sampled_from([
    PluginHostError("AttributeError", "read-only trigger"), RuntimeError("host restarting"),
    AttributeError("read-only"), TypeError("not settable"), ValueError("rejected"), OSError("pipe closed"),
])


@given(error=_REFUSALS, window=st.integers(1_000, 400_000), over=st.integers(1, 400_000))
@example(error=PluginHostError("AttributeError", "read-only trigger"), window=WINDOW, over=WINDOW)
def test_refused_trigger_write_never_fails_plan_resolution(error, window, over):
    engine = _RefusingTrigger(error, window=window, trigger=window + over)
    plan = route_plan_for_agent(SimpleNamespace(context_compressor=engine, compression_enabled=True, api_mode=""))
    assert 0 < plan.threshold_tokens <= window
    assert engine.threshold_tokens == window + over  # the engine keeps deciding by its own value
    adopt_plan_trigger(engine, plan)  # the per-gate re-adoption is just as safe
    assert engine_policy(engine).context_length == window


READ_ONLY_TRIGGER_PLUGIN = f'''
from agent.context_engine import ContextEngine

class ReadOnlyTrigger(ContextEngine):
    context_length = {WINDOW}

    @property
    def name(self):
        return "rotrig"

    @property
    def threshold_tokens(self):
        return {OWN_TRIGGER}

    @threshold_tokens.setter
    def threshold_tokens(self, value):
        raise AttributeError("read-only trigger")

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(self, messages, current_tokens=None, **kw):
        return messages

def register(ctx):
    ctx.register_context_engine(ReadOnlyTrigger())
'''


@pytest.mark.platforms("any")  # the host is a child process: its env/home resolution is per-OS
def test_hosted_read_only_trigger_resolves_a_plan(tmp_path, monkeypatch):
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import PluginManager

    home = tmp_path / ".hermes"
    plugin_dir = home / "plugins" / "rotrig"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "rotrig", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(READ_ONLY_TRIGGER_PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["rotrig"], "isolation": "host"}}), encoding="utf-8")
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    manager = PluginManager()
    manager.discover_and_load()
    try:
        assert manager._plugins["rotrig"].error is None
        assert not any("rotrig" in module for module in sys.modules)  # the engine runs only in the host
        engine = manager._context_engine
        # The hosted proxy reports the refused write as the host's own error, not AttributeError.
        with pytest.raises(PluginHostError):
            engine.threshold_tokens = WINDOW
        agent = SimpleNamespace(context_compressor=engine, compression_enabled=True, api_mode="")
        for _turn in range(2):  # every turn resolves the plan again
            plan = route_plan_for_agent(agent)
            assert 0 < plan.threshold_tokens <= WINDOW
        assert engine.threshold_tokens == OWN_TRIGGER
    finally:
        manager.unload()
        manager._plugin_host().shutdown()


# -- D4: an oversized protected head cannot block every later turn ---------------------------------------


@st.composite
def _oversized_heads(draw: st.DrawFn) -> tuple[int, int, int, int]:
    window = draw(st.sampled_from((16_384, 32_768, 50_000)))
    first = draw(st.sampled_from((3, 4)))
    factor = draw(st.integers(5, 8))  # ~4 chars a token: the head result alone is 1.25-2x the window
    return window, first, window * factor, draw(st.integers(5, 9))


@SLOW
@given(case=_oversized_heads())
@example(case=(50_000, 3, 325_000, 7))
@_isolated_home
def test_oversized_protected_head_compacts_inside_the_window(case):
    from hermes_constants import get_hermes_home

    window, first, head_chars, later = case
    calls = _Calls()
    head_body = "line of data\n" * (head_chars // 13)
    rows: list[Row] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "start the job"}]
    if first == 4:
        rows.append({"role": "assistant", "content": "Reading the dump first."})
    rows += calls.call("read_file", {"path": "/data/dump.txt"}, head_body)
    for i in range(later):
        rows += [{"role": "user", "content": f"q{i} " + "w " * 200}]
        rows += calls.call("read_file", {"path": f"/f{i}"}, "r " * 2000)
        rows += [{"role": "assistant", "content": f"a{i}"}]
    rows.append({"role": "user", "content": "now finish"})
    c = _compressor(window=window, first=first, last=2)
    head = c._protect_head_size(rows)
    assert rows[head - 1]["content"] == head_body  # the oversized result sits inside protect_first_n
    assert estimate_messages_tokens_rough(rows[:head]) > window
    out = c.compress(rows, force=True)
    assert estimate_messages_tokens_rough(out) <= window
    assert _count(out, head_body) == 0
    archived = [p.read_text(encoding="utf-8") for p in (get_hermes_home() / "cache" / "pruned").glob("*")]
    assert head_body in archived  # the shortened head row is recoverable byte-exact
