"""Unit and ratchet tests for HX019–HX024 (decision-owner and explicit-time rules)."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from scripts.code_health.config import RULES_BY_ID, rule_applies
from scripts.code_health.py_ast import Ctx
from scripts.code_health.py_rules import CHECKERS
from scripts.code_health.py_rules_decision_owners import load_vocabulary
from tests.scripts.test_code_health import _commit, _repo, _verdict

REPO = Path(__file__).resolve().parents[2]


def _hits(rule_id: str, source: str, *, path: str = "agent/consumer.py", armed: set[str] | None = None) -> list[int]:
    tree = ast.parse(textwrap.dedent(source))
    vocab = load_vocabulary(REPO, None)
    armed_set = armed or set()
    ctx = Ctx(
        path=path,
        raw_tree=tree,
        decision_vocab=vocab,
        is_armed_field=lambda field: field in armed_set,
    )
    return sorted(set(CHECKERS[rule_id](tree, ctx)))


class TestHX019WallDuration:
    def test_catches_direct_and_aliased_wall_duration(self):
        src = """
        import time as t
        def wait(delay):
            end = t.time() + max(0.0, delay)
            while t.time() < end:
                pass
        """
        assert _hits("HX019", src) == [5]

    def test_leaves_monotonic_and_stored_stamps_alone(self):
        src = """
        import time
        def ok(saved_stamp):
            start = time.monotonic()
            if time.monotonic() - start > 5.0:
                return True
            return time.time() > saved_stamp
        """
        assert _hits("HX019", src) == []


class TestHX020BypassedClock:
    def test_catches_function_and_class_clock_bypass(self):
        src = """
        import time
        def check(now=None):
            current = time.monotonic() if now is None else now
            extra = time.monotonic()
            return current + extra

        class Guard:
            def __init__(self, clock=time.monotonic):
                self._clock = clock
            def allow(self):
                return time.monotonic() > 0
        """
        assert _hits("HX020", src) == [5, 12]

    def test_allows_fallback_for_none_param(self):
        src = """
        import time
        def check(now=None):
            current = now if now is not None else time.monotonic()
            return current > 0
        """
        assert _hits("HX020", src) == []


class TestHX021ForeignDeadline:
    def test_catches_foreign_deadline_outside_owner(self):
        src = """
        import hermes_time
        def check(agent):
            return getattr(agent, "_rate_limited_until", 0) > hermes_time.deadline_clock()
        """
        assert _hits("HX021", src, armed={"_rate_limited_until"}) == [4]

    def test_allows_owner_that_arms_field_and_unarmed_fields(self):
        owner_src = """
        import hermes_time
        def arm(agent, delay):
            agent._rate_limited_until = hermes_time.deadline_clock() + delay
        def check(agent):
            return agent._rate_limited_until > hermes_time.deadline_clock()
        """
        assert _hits("HX021", owner_src, armed={"_rate_limited_until"}) == []

        unarmed_src = """
        import hermes_time
        def check(agent):
            return agent._other_ts > hermes_time.deadline_clock()
        """
        assert _hits("HX021", unarmed_src, armed={"_rate_limited_until"}) == []


class TestHX022FactConstruction:
    def test_catches_consumer_and_allows_declared_owner(self):
        src = """
        from agent.compaction.facts import ContextSnapshot as CS
        def fake():
            return CS()
        """
        assert _hits("HX022", src, path="gateway/consumer.py") == [4]
        assert _hits("HX022", src, path="agent/compaction/facts.py") == []
        assert _hits("HX022", src, path="agent/compaction/ui/display.py") == []

    def test_allows_isinstance_check(self):
        src = """
        from agent.compaction.facts import ContextSnapshot
        def check(x):
            return isinstance(x, ContextSnapshot)
        """
        assert _hits("HX022", src, path="gateway/consumer.py") == []


class TestHX023ProjectionShape:
    def test_catches_rebuilt_usage_shape_outside_owner(self):
        src = """
        def build():
            return {
                "context_used": 100,
                "context_percent": 1,
                "context_max": 10000,
            }
        """
        assert _hits("HX023", src, path="gateway/consumer.py") == [3]
        assert _hits("HX023", src, path="agent/compaction/facts.py") == []


class TestHX024IdentityGrammar:
    def test_catches_prefix_outside_owner_and_skips_logs_and_docstrings(self):
        src = '''
        """Mentions admission-worker: in docstring."""
        import logging
        logger = logging.getLogger(__name__)
        def bad(aid):
            logger.info("admission-worker:%s", aid)
            return f"admission-worker:{aid}"
        '''
        assert _hits("HX024", src, path="gateway/consumer.py") == [7]
        assert _hits("HX024", src, path="persistence/workers/vocabulary.py") == []


@pytest.mark.parametrize("rule_id", ["HX019", "HX020", "HX021", "HX022", "HX023", "HX024"])
def test_scope_excludes_tests(rule_id: str):
    rule = RULES_BY_ID[rule_id]
    assert rule_applies(rule, "agent/foo.py")
    assert not rule_applies(rule, "tests/agent/test_foo.py")


def test_vocabulary_loads_non_empty_from_repo():
    facts, shapes = load_vocabulary(REPO, None)
    assert any(mod == "agent.compaction.facts" for mod, _ in facts)
    assert any(mod == "agent.compaction.decision" for mod, _ in facts)
    assert len(shapes) >= 1


def test_ratchet_blocks_new_occurrence_and_grandfathers_existing(tmp_path, capsys):
    repo, _ = _repo(tmp_path)
    base_src = 'def f(x):\n    return "admission-worker:" + x\n'
    same_src = 'X = 1\n' + base_src
    added_src = base_src + 'def g(y):\n    return "admission-worker:" + y\n'
    base = _commit(repo, {"gateway/sample_ratchet.py": base_src})

    code_same, out_same = _verdict(repo, base, {"gateway/sample_ratchet.py": same_src}, capsys)
    assert code_same == 0 and "HX024" not in out_same, out_same

    code_add, out_add = _verdict(repo, base, {"gateway/sample_ratchet.py": added_src}, capsys)
    assert code_add == 1 and "HX024" in out_add, out_add


def test_ratchet_foreign_deadline_discovers_owner_in_repo(tmp_path, capsys):
    repo, _ = _repo(tmp_path)
    owner = (
        "import hermes_time\n"
        "def arm(agent, delay):\n"
        "    agent._rate_limited_until = hermes_time.deadline_clock() + delay\n"
    )
    clean_consumer = "def ok():\n    return False\n"
    bad_consumer = (
        "import hermes_time\n"
        "def bad(agent):\n"
        "    return getattr(agent, '_rate_limited_until', 0) > hermes_time.deadline_clock()\n"
    )
    base = _commit(repo, {"agent/owner.py": owner, "gateway/consumer.py": clean_consumer})

    code, out = _verdict(repo, base, {"gateway/consumer.py": bad_consumer}, capsys)
    assert code == 1 and "HX021" in out, out
