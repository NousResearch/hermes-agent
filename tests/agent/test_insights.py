"""Tests for agent/insights.py — InsightsEngine analytics and reporting."""

import json
import time
import pytest

from agent.insights import (
    InsightsEngine,
    _estimate_cost,
    _bar_chart,
)
from persistence.sqlite.conversation.usage_analytics import _InsightQueries
from agent.usage_pricing import (
    format_duration_compact as _format_duration,
    has_known_pricing as _has_known_pricing,
)
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope, store_location
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session, seed_usage

@pytest.fixture()
def db(tmp_path):
    """A store handle on a temp profile home."""
    store = open_persistence(profile_scope(home=tmp_path))
    yield store
    store.close()


def _sql(store, sql, params=()):
    """One raw statement in a write transaction, for the timestamps and schema damage no verb writes."""
    raw_holder(store)._execute_write(lambda conn: conn.execute(sql, params))

@pytest.fixture()
def populated_db(db):
    """Create a DB with realistic session data for insights testing."""
    now = time.time()
    day = 86400

    # Session 1: CLI, claude-sonnet, ended, 2 days ago
    seed_session(
        db, session_id="s1", source="cli",
        model="anthropic/claude-sonnet-4-20250514", user_id="user1",
    )
    # Backdate the started_at
    _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 's1'", (now - 2 * day,))
    db.sessions.end("s1", "user_exit")
    _sql(db, "UPDATE sessions SET ended_at = ? WHERE id = 's1'", (now - 2 * day + 3600,))
    seed_usage(db, "s1", input_tokens=50000, output_tokens=15000)
    seed_messages(db, "s1", dict(role="user", content="Hello, help me fix a bug"))
    seed_messages(db, "s1", dict(role="assistant", content="Sure, let me look into that."))
    seed_messages(db, "s1", dict(role="assistant", content="Let me search the files.",
                                 tool_calls=[{"function": {"name": "search_files"}}]))
    seed_messages(db, "s1", dict(role="tool", content="Found 3 matches", tool_name="search_files"))
    seed_messages(db, "s1", dict(role="assistant", content="Let me read the file.",
                                 tool_calls=[{"function": {"name": "read_file"}}]))
    seed_messages(db, "s1", dict(role="tool", content="file contents...", tool_name="read_file"))
    seed_messages(db, "s1", dict(role="assistant", content="I found the bug. Let me fix it.",
                                 tool_calls=[{"function": {"name": "patch"}}]))
    seed_messages(db, "s1", dict(role="tool", content="patched successfully", tool_name="patch"))
    seed_messages(db, "s1", dict(
        role="assistant",
        content="Let me load the PR workflow skill.",
        tool_calls=[{"function": {"name": "skill_view", "arguments": '{"name":"github-pr-workflow"}'}}],
        timestamp=now - 2 * day + 1800,
    ))
    seed_messages(db, "s1", dict(role="user", content="Thanks!"))
    seed_messages(db, "s1", dict(role="assistant", content="You're welcome!"))

    # Session 2: Telegram, gpt-4o, ended, 5 days ago
    seed_session(
        db, session_id="s2", source="telegram",
        model="gpt-4o", user_id="user1",
    )
    _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 's2'", (now - 5 * day,))
    db.sessions.end("s2", "timeout")
    _sql(db, "UPDATE sessions SET ended_at = ? WHERE id = 's2'", (now - 5 * day + 1800,))
    seed_usage(db, "s2", input_tokens=20000, output_tokens=8000)
    seed_messages(db, "s2", dict(role="user", content="Search the web for something"))
    seed_messages(db, "s2", dict(role="assistant", content="Searching...",
                                 tool_calls=[{"function": {"name": "web_search"}}]))
    seed_messages(db, "s2", dict(role="tool", content="results...", tool_name="web_search"))
    seed_messages(db, "s2", dict(role="assistant", content="Here's what I found"))

    # Session 3: CLI, deepseek-chat, ended, 10 days ago
    seed_session(
        db, session_id="s3", source="cli",
        model="deepseek-chat", user_id="user1",
    )
    _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 's3'", (now - 10 * day,))
    db.sessions.end("s3", "user_exit")
    _sql(db, "UPDATE sessions SET ended_at = ? WHERE id = 's3'", (now - 10 * day + 7200,))
    seed_usage(db, "s3", input_tokens=100000, output_tokens=40000)
    seed_messages(db, "s3", dict(role="user", content="Run this terminal command"))
    seed_messages(db, "s3", dict(role="assistant", content="Running...",
                                 tool_calls=[{"function": {"name": "terminal"}}]))
    seed_messages(db, "s3", dict(role="tool", content="output...", tool_name="terminal"))
    seed_messages(db, "s3", dict(role="assistant", content="Let me run another",
                                 tool_calls=[{"function": {"name": "terminal"}}]))
    seed_messages(db, "s3", dict(role="tool", content="more output...", tool_name="terminal"))
    seed_messages(db, "s3", dict(role="assistant", content="And search files",
                                 tool_calls=[{"function": {"name": "search_files"}}]))
    seed_messages(db, "s3", dict(role="tool", content="found stuff", tool_name="search_files"))
    seed_messages(db, "s3", dict(
        role="assistant",
        content="Load the debugging skill.",
        tool_calls=[{"function": {"name": "skill_view", "arguments": '{"name":"systematic-debugging"}'}}],
        timestamp=now - 10 * day + 1800,
    ))

    # Session 4: Discord, same model as s1, ended, 1 day ago
    seed_session(
        db, session_id="s4", source="discord",
        model="anthropic/claude-sonnet-4-20250514", user_id="user2",
    )
    _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 's4'", (now - 1 * day,))
    db.sessions.end("s4", "user_exit")
    _sql(db, "UPDATE sessions SET ended_at = ? WHERE id = 's4'", (now - 1 * day + 900,))
    seed_usage(db, "s4", input_tokens=10000, output_tokens=5000)
    seed_messages(db, "s4", dict(role="user", content="Quick question"))
    seed_messages(db, "s4", dict(role="assistant", content="Sure, go ahead"))
    seed_messages(db, "s4", dict(
        role="assistant",
        content="Load and update GitHub skills.",
        tool_calls=[
            {"function": {"name": "skill_view", "arguments": '{"name":"github-pr-workflow"}'}},
            {"function": {"name": "skill_manage", "arguments": '{"name":"github-code-review"}'}},
        ],
        timestamp=now - 1 * day + 300,
    ))

    # Session 5: Old session, 45 days ago (should be excluded from 30-day window)
    seed_session(
        db, session_id="s_old", source="cli",
        model="gpt-4o-mini", user_id="user1",
    )
    _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 's_old'", (now - 45 * day,))
    db.sessions.end("s_old", "user_exit")
    _sql(db, "UPDATE sessions SET ended_at = ? WHERE id = 's_old'", (now - 45 * day + 600,))
    seed_usage(db, "s_old", input_tokens=5000, output_tokens=2000)
    seed_messages(db, "s_old", dict(role="user", content="old message"))
    seed_messages(db, "s_old", dict(role="assistant", content="old reply"))
    # s_old started outside every window these tests read, but a resumed turn loaded a skill an hour ago: skill
    # actions are windowed by their own row time, not by the session's start.
    seed_messages(db, "s_old", dict(
        role="assistant",
        content="Load a skill in this old session.",
        tool_calls=[{"function": {"name": "skill_view", "arguments": '{"name":"ancient-session-skill"}'}}],
        timestamp=now - 3600,
    ))

    return db

class TestHasKnownPricing:

    def test_unknown_custom_model(self):
        assert _has_known_pricing("FP16_Hermes_4.5") is False
        assert _has_known_pricing("my-custom-model") is False
        assert _has_known_pricing("glm-5") is False
        assert _has_known_pricing("") is False
        assert _has_known_pricing(None) is False

    def test_heuristic_matched_models_are_not_considered_known(self):
        assert _has_known_pricing("some-opus-model") is False
        assert _has_known_pricing("future-sonnet-v2") is False

class TestEstimateCost:

    def test_cache_aware_usage(self):
        cost, status = _estimate_cost(
            "anthropic/claude-sonnet-4-20250514",
            1000,
            500,
            cache_read_tokens=2000,
            cache_write_tokens=400,
            provider="anthropic",
        )
        assert status == "estimated"
        expected = (1000 * 3.0 + 500 * 15.0 + 2000 * 0.30 + 400 * 3.75) / 1_000_000
        assert cost == pytest.approx(expected, abs=0.0001)

# =========================================================================
# Format helpers
# =========================================================================

class TestFormatDuration:
    def test_seconds(self):
        assert _format_duration(45) == "45s"

    def test_hours_with_minutes(self):
        result = _format_duration(5400)  # 1.5 hours
        assert result == "1h 30m"

class TestBarChart:
    def test_basic_bars(self):
        bars = _bar_chart([10, 5, 0, 20], max_width=10)
        assert len(bars) == 4
        assert len(bars[3]) == 10  # max value gets full width
        assert len(bars[0]) == 5   # half of max
        assert bars[2] == ""       # zero gets empty

    def test_all_zeros(self):
        bars = _bar_chart([0, 0, 0], max_width=10)
        assert all(b == "" for b in bars)

# =========================================================================
# InsightsEngine — empty DB
# =========================================================================

class TestInsightsEmpty:
    def test_empty_db_returns_empty_report(self, db):
        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        assert report["empty"] is True
        assert report["overview"] == {}
        # Both renderers must handle the empty report without crashing.
        assert engine.format_terminal(report)
        assert engine.format_gateway(report)

# =========================================================================
# InsightsEngine — populated DB
# =========================================================================

class TestInsightsPopulated:

    def test_overview_token_totals(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        report = engine.generate(days=30)
        overview = report["overview"]

        expected_input = 50000 + 20000 + 100000 + 10000
        expected_output = 15000 + 8000 + 40000 + 5000
        assert overview["total_input_tokens"] == expected_input
        assert overview["total_output_tokens"] == expected_output
        assert overview["total_tokens"] == expected_input + expected_output

    def test_model_breakdown_splits_mid_session_switch(self, db):
        """A session that switches models mid-flight is split across both
        models in the breakdown, not dumped on the initial model (#51607).
        """
        seed_session(db, session_id="sw", source="cli",
                         model="deepseek/deepseek-v4-pro")
        # 40k tokens on deepseek, then switch and 50k on opus.
        seed_usage(db, "sw", input_tokens=40000, output_tokens=8000,
                       model="deepseek/deepseek-v4-pro",
                       billing_provider="deepseek", api_call_count=2)
        db.sessions.update_model("sw", "anthropic/claude-opus-4.8")
        seed_usage(db, "sw", input_tokens=50000, output_tokens=4000,
                       model="anthropic/claude-opus-4.8",
                       billing_provider="openrouter", api_call_count=3)

        report = InsightsEngine(db, persistence=db).generate(days=30)
        models = {m["model"]: m for m in report["models"]}
        assert "deepseek-v4-pro" in models
        assert "claude-opus-4.8" in models
        # Tokens attributed to the model that actually incurred them.
        assert models["deepseek-v4-pro"]["input_tokens"] == 40000
        assert models["claude-opus-4.8"]["input_tokens"] == 50000
        assert models["claude-opus-4.8"]["api_calls"] == 3
        # The summary row's single model would have hidden one of these.
        assert models["deepseek-v4-pro"]["total_tokens"] == 48000
        assert models["claude-opus-4.8"]["total_tokens"] == 54000

    def test_overview_cost_matches_per_model_stored_cost(self, db):
        seed_session(db, session_id="cost", source="cli", model="model-a")
        seed_usage(db,
            "cost", input_tokens=10, model="model-a", billing_provider="custom",
            estimated_cost_usd=1.25, actual_cost_usd=1.0,
            cost_status="estimated", cost_source="provider", api_call_count=1,
        )
        db.sessions.update_model("cost", "model-b")
        db.usage.set_billing_route("cost", provider="custom-b", base_url="")
        seed_usage(db,
            "cost", input_tokens=20, model="model-b", billing_provider="custom-b",
            estimated_cost_usd=2.5, actual_cost_usd=2.0,
            cost_status="estimated", cost_source="provider", api_call_count=1,
        )

        report = InsightsEngine(db, persistence=db).generate(days=30)
        assert sum(m["cost"] for m in report["models"]) == pytest.approx(3.75)
        assert report["overview"]["estimated_cost"] == pytest.approx(3.75)
        assert report["overview"]["actual_cost"] == pytest.approx(3.0)

    def test_tool_usage_sums_disjoint_sessions_without_double_counting_pairs(self, db):
        """One session records a call as tool_name only, another as tool_calls only: both count.
        A session carrying BOTH representations of the same call still counts it once (#9814)."""
        seed_session(db, session_id="gw", source="gateway", model="m")
        seed_messages(db, "gw", dict(role="tool", content="r", tool_name="search_files"))
        seed_session(db, session_id="cli", source="cli", model="m")
        seed_messages(db, "cli", dict(role="assistant", content="x",
                                      tool_calls=[{"function": {"name": "search_files", "arguments": "{}"}}]))
        seed_session(db, session_id="both", source="cli", model="m")
        seed_messages(db, "both", dict(role="assistant", content="x",
                                       tool_calls=[{"function": {"name": "search_files", "arguments": "{}"}}]))
        seed_messages(db, "both", dict(role="tool", content="r", tool_name="search_files"))

        tools = InsightsEngine(db, persistence=db).generate(days=30)["tools"]
        assert next(t["count"] for t in tools if t["tool"] == "search_files") == 3

    def test_tool_breakdown(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        report = engine.generate(days=30)
        tools = report["tools"]

        tool_names = [t["tool"] for t in tools]
        assert "terminal" in tool_names
        assert "search_files" in tool_names
        assert "read_file" in tool_names
        assert "patch" in tool_names
        assert "web_search" in tool_names

        # terminal was used 2x in s3
        terminal = next(t for t in tools if t["tool"] == "terminal")
        assert terminal["count"] == 2

        # Percentages should sum to ~100%
        total_pct = sum(t["percentage"] for t in tools)
        assert total_pct == pytest.approx(100.0, abs=0.1)

    def test_skill_breakdown(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        report = engine.generate(days=30)
        skills = report["skills"]

        # ancient-session-skill counts: s_old started 45 days ago, but its skill_view is an hour old.
        assert skills["summary"]["distinct_skills_used"] == 4
        assert skills["summary"]["total_skill_loads"] == 4
        assert skills["summary"]["total_skill_edits"] == 1
        assert skills["summary"]["total_skill_actions"] == 5

        top_skill = skills["top_skills"][0]
        assert top_skill["skill"] == "github-pr-workflow"
        assert top_skill["view_count"] == 2
        assert top_skill["manage_count"] == 0
        assert top_skill["total_count"] == 2
        assert top_skill["last_used_at"] is not None

    def test_skill_breakdown_respects_days_filter(self, populated_db):
        skills = InsightsEngine(populated_db, persistence=populated_db).generate(days=3)["skills"]
        # github-pr-workflow (s1 + s4), github-code-review (s4) and ancient-session-skill (s_old, an hour ago) are in the
        # window; systematic-debugging was loaded 10 days ago.
        assert skills["summary"]["distinct_skills_used"] == 3
        assert skills["summary"]["total_skill_loads"] == 3
        assert skills["summary"]["total_skill_edits"] == 1
        names = [s["skill"] for s in skills["top_skills"]]
        assert "systematic-debugging" not in names
        assert "ancient-session-skill" in names

    def test_skill_action_windowed_by_its_row_time_not_session_start(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        cutoff = time.time() - 3 * 86400
        assert not any(s["id"] == "s_old" for s in engine._get_sessions(cutoff))
        assert "ancient-session-skill" in [s["skill"] for s in engine._get_skill_usage(cutoff)]

    def test_skill_breakdown_source_filter(self, populated_db):
        skills = InsightsEngine(populated_db, persistence=populated_db).generate(days=30, source="cli")["skills"]
        names = [s["skill"] for s in skills["top_skills"]]
        # github-code-review only occurs in s4 (discord).
        assert "github-code-review" not in names
        assert {"github-pr-workflow", "systematic-debugging", "ancient-session-skill"} <= set(names)
        assert next(s for s in skills["top_skills"] if s["skill"] == "github-pr-workflow")["view_count"] == 1

    # The Insights assistant tool-call queries (the store's usage analytics reads) pin
    # idx_messages_assistant_calls_by_session via INDEXED BY.  The test
    # proves the planner uses that index for BOTH the unfiltered and source-filtered
    # branches on a fresh DB *without* ANALYZE.
    _INDEX = "idx_messages_assistant_calls_by_session"
    _PINNED_QUERIES = (
        ("_GET_TOOL_CALLS_ALL", (0.0,)),
        ("_GET_TOOL_CALLS_WITH_SOURCE", (0.0, "cli", "cli")),  # label, then created_source of a local row
    )

    def test_assistant_call_queries_use_partial_index_without_analyze(
        self, populated_db
    ):
        """Every fixed-predicate branch selects the partial index on a fresh DB.

        No ANALYZE is run, so this covers the default-statistics case a freshly
        initialized state.db is actually in. Both the unfiltered and the
        source-filtered (``s.source = ?``) branches are checked.
        """
        # Guard against the fresh-DB planner regression the reviewers found:
        # without INDEXED BY the source-filtered branch fell back to
        # idx_messages_session_active.
        with raw_holder(populated_db)._read_ctx() as conn:
            assert "ANALYZE" not in "".join(
                r["sql"] or ""
                for r in conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'index'"
                )
            )
            for attr, params in self._PINNED_QUERIES:
                sql = getattr(_InsightQueries, attr)
                plan = "\n".join(
                    row["detail"]
                    for row in conn.execute(
                        "EXPLAIN QUERY PLAN " + sql, params
                    ).fetchall()
                )
                assert self._INDEX in plan, f"{attr} did not use the index:\n{plan}"


    @pytest.mark.parametrize("attr, params", [
        ("_GET_SKILL_CALLS_ALL", (0.0,)),
        ("_GET_SKILL_CALLS_WITH_SOURCE", (0.0, "cli", "cli")),
        ("_GET_SKILL_RESULTS_ALL", (0.0, 0.0)),
        ("_GET_SKILL_RESULTS_WITH_SOURCE", (0.0, "cli", "cli", 0.0)),
    ])
    def test_skill_reads_range_each_session_by_row_time(self, populated_db, attr, params):
        """The skill reads bound rows by their own time, so no session filter narrows them: each session's window must
        be a range on idx_messages_session, never a scan of the whole transcript table, on a fresh DB without ANALYZE."""
        with raw_holder(populated_db)._read_ctx() as conn:
            plan = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + getattr(_InsightQueries, attr), params)]
        outer = "t" if "RESULTS" in attr else "m"
        assert any(f"SEARCH {outer} USING INDEX idx_messages_session (session_id=? AND timestamp>?)" in d for d in plan), plan
        assert not any(d.startswith(f"SCAN {outer}") for d in plan), plan

    def test_missing_index_falls_back_to_unpinned_queries(self, populated_db):
        """INDEXED BY would be a hard error if the index is missing — which
        happens on read-only opens of a state.db written by an older version
        (web dashboard analytics). The engine must probe and fall back to the
        unpinned variants instead of crashing, returning identical rows."""
        engine_pinned = InsightsEngine(populated_db, persistence=populated_db)
        tools_before = engine_pinned._get_tool_usage(0.0)

        _sql(populated_db, f"DROP INDEX IF EXISTS {self._INDEX}")

        with open_persistence_reader(store_location(populated_db.scope)) as reader:
            engine = InsightsEngine(None, persistence=reader)
            with raw_holder(populated_db)._read_ctx() as conn:
                queries = _InsightQueries(conn)
            assert queries._has_assistant_calls_index is False
            assert "INDEXED BY" not in queries._GET_TOOL_CALLS_ALL
            tools_after = engine._get_tool_usage(0.0)
        assert sorted(t["tool_name"] for t in tools_after) == sorted(
            t["tool_name"] for t in tools_before
        )
        # And with the index present, the pin stays.
        assert "INDEXED BY" in _InsightQueries._GET_TOOL_CALLS_ALL

    def test_get_usage_breakdown_matches_full_generate(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        full = engine.generate(days=30)
        focused = engine.get_usage_breakdown(days=30)
        assert focused["skills"] == full["skills"]
        assert focused["tools"] == full["tools"]

    def test_get_skill_breakdown_respects_source_filter(self, populated_db):
        engine = InsightsEngine(populated_db, persistence=populated_db)
        # Only s1 (cli) has skill_view "github-pr-workflow"
        focused = engine.get_usage_breakdown(days=30, source="cli")["skills"]
        skill_names = [s["skill"] for s in focused["top_skills"]]
        assert "github-pr-workflow" in skill_names
        # github-code-review was in discord (s4), not cli
        assert "github-code-review" not in skill_names


# =========================================================================
# Skill usage accuracy: identity from the correlated result, failures, reads
# =========================================================================

def _skill_call(call_id, tool, **args):
    return {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}


def _skill_turn(db, session_id, call, result, **result_fields):
    """One assistant row carrying ``call`` and, unless ``result`` is None, its tool row (``result`` dumped when not text)."""
    seed_messages(db, session_id, dict(role="assistant", content="", tool_calls=[call]))
    if result is not None:
        content = result if isinstance(result, str) else json.dumps(result)
        seed_messages(db, session_id, dict(role="tool", content=content, tool_call_id=call["id"], **result_fields))


def _view_result(path, name="axolotl", **extra):
    return {"success": True, "name": name, "content": "# body", "path": path, **extra}


def _skills(db, **kwargs):
    return InsightsEngine(db, persistence=db).generate(days=30, **kwargs)["skills"]


def _by_skill(skills):
    return {s["skill"]: (s["view_count"], s["manage_count"]) for s in skills["top_skills"]}


class TestSkillUsageAccuracy:

    def test_every_spelling_of_one_skill_meets_at_its_resolved_path(self, db):
        seed_session(db, session_id="alias", source="cli", model="m")
        for call_id, spelling in (("c1", "axolotl"), ("c2", "mlops/axolotl"), ("c3", "mlops:axolotl")):
            _skill_turn(db, "alias", _skill_call(call_id, "skill_view", name=spelling), _view_result("mlops/axolotl/SKILL.md"))
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (3, 0)}

    def test_same_bare_name_in_two_categories_stays_apart(self, db):
        seed_session(db, session_id="collide", source="cli", model="m")
        _skill_turn(db, "collide", _skill_call("c1", "skill_view", name="mlops/axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        _skill_turn(db, "collide", _skill_call("c2", "skill_view", name="research/axolotl"), _view_result("research/axolotl/SKILL.md"))
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 0), "research/axolotl": (1, 0)}

    def test_windows_separators_meet_the_posix_spelling(self, db):
        """skill_view writes the host's native separators (``str(relative_to(...))``)."""
        seed_session(db, session_id="win", source="cli", model="m")
        _skill_turn(db, "win", _skill_call("c1", "skill_view", name="axolotl"), _view_result("mlops\\axolotl\\SKILL.md"))
        _skill_turn(db, "win", _skill_call("c2", "skill_view", name="mlops/axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        _skill_turn(db, "win", _skill_call("c3", "skill_view", name="axolotl", file_path="references\\api.md"),
                    {"success": True, "name": "axolotl", "file": "references\\api.md", "content": "..."})
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (2, 0)}

    def test_plugin_skill_without_a_path_counts_under_its_qualified_name(self, db):
        seed_session(db, session_id="plugin", source="cli", model="m")
        _skill_turn(db, "plugin", _skill_call("c1", "skill_view", name="my-plugin:axolotl"),
                    {"success": True, "name": "my-plugin:axolotl", "content": "# body"})
        assert _by_skill(_skills(db)) == {"my-plugin:axolotl": (1, 0)}

    def test_supporting_file_read_is_not_a_load(self, db):
        seed_session(db, session_id="refs", source="cli", model="m")
        _skill_turn(db, "refs", _skill_call("c1", "skill_view", name="axolotl"), _view_result("axolotl/SKILL.md"))
        _skill_turn(db, "refs", _skill_call("c2", "skill_view", name="axolotl", file_path="references/api.md"),
                    {"success": True, "name": "axolotl", "file": "references/api.md", "content": "...", "file_type": ".md"})
        skills = _skills(db)
        assert _by_skill(skills) == {"axolotl": (1, 0)}
        assert skills["summary"]["total_skill_loads"] == 1

    def test_unchanged_repeat_view_stub_is_not_another_load(self, db):
        """A repeat view of an unchanged skill returns the pathless dedup stub (tools/skills_tool_dedup.py)."""
        seed_session(db, session_id="dedup", source="cli", model="m")
        _skill_turn(db, "dedup", _skill_call("c1", "skill_view", name="mlops/axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        _skill_turn(db, "dedup", _skill_call("c2", "skill_view", name="axolotl"),
                    {"success": True, "status": "unchanged", "name": "axolotl", "file": "SKILL.md", "dedup": True,
                     "content_returned": False, "message": "Skill content unchanged since it was loaded earlier"})
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 0)}

    def test_categorized_create_and_its_later_view_are_one_skill(self, db):
        seed_session(db, session_id="create", source="cli", model="m")
        _skill_turn(db, "create", _skill_call("c1", "skill_manage", action="create", name="axolotl", category="mlops", content="---"),
                    {"success": True, "message": "Skill 'axolotl' created.", "path": "mlops\\axolotl", "category": "mlops",
                     "skill_md": "C:\\h\\skills\\mlops\\axolotl\\SKILL.md"})
        _skill_turn(db, "create", _skill_call("c2", "skill_view", name="axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        # A patch reporting the folder it acted on meets the categorized entry, whatever name it was called with.
        _skill_turn(db, "create", _skill_call("c3", "skill_manage", action="patch", name="axolotl", old_string="a", new_string="b"),
                    {"success": True, "message": "Patched SKILL.md in skill 'axolotl' (1 replacement).",
                     "relative_skill_dir": "mlops/axolotl"})
        # An older edit result reports only an absolute directory: never guessed from, it keeps its argument.
        _skill_turn(db, "create", _skill_call("c4", "skill_manage", action="edit", name="axolotl", content="---"),
                    {"success": True, "message": "Skill 'axolotl' updated (full rewrite).", "path": "/h/skills/mlops/axolotl"})
        # An older pathless patch keeps its argument too.
        _skill_turn(db, "create", _skill_call("c5", "skill_manage", action="patch", name="axolotl", old_string="b", new_string="c"),
                    {"success": True, "message": "Patched SKILL.md in skill 'axolotl' (1 replacement)."})
        # A create under an absolute create_dir is reported absolute too, and an absolute field is never trusted.
        _skill_turn(db, "create", _skill_call("c6", "skill_manage", action="create", name="fleet", content="---"),
                    {"success": True, "message": "Skill 'fleet' created.", "path": "/srv/fleet-skills/fleet",
                     "relative_skill_dir": "/srv/fleet-skills/fleet"})
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 2), "axolotl": (0, 2), "fleet": (0, 1)}

    def test_real_categorized_patch_and_bare_view_are_one_skill(self, db, tmp_path, monkeypatch):
        """The tools' own results, stored as a turn stores them: a categorized create, then a patch and a view by
        the bare name, count as one skill."""
        from tools import skills_tool
        from tools.skill_manager_tool import skill_manage

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
        monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path / "hermes" / "skills")
        body = "---\nname: axolotl\ndescription: Use when training. Train.\n---\n\n# Axolotl\n\nUse tray 2.\n"
        runs = (
            ("c1", "skill_manage", dict(action="create", name="axolotl", category="mlops", content=body)),
            ("c2", "skill_manage", dict(action="patch", name="axolotl", old_string="tray 2", new_string="tray 3")),
            ("c3", "skill_view", dict(name="axolotl")),
        )
        seed_session(db, session_id="real", source="cli", model="m")
        for call_id, tool, args in runs:
            result = skill_manage(**args) if tool == "skill_manage" else skills_tool.skill_view(**args)
            assert json.loads(result)["success"] is True, result
            _skill_turn(db, "real", _skill_call(call_id, tool, **args), result)
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 2)}

    def test_real_operations_batches_count_each_applied_op(self, db, tmp_path, monkeypatch):
        """The advertised ``operations`` shape, run through the real tools: each applied op counts under the folder
        its batch row reports, a rolled-back batch counts nothing and a sole delete answers in the flat shape."""
        from tools import skills_tool
        from tools.skill_manager_tool import skill_manage

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
        monkeypatch.setattr(skills_tool, "SKILLS_DIR", tmp_path / "hermes" / "skills")
        body = "---\nname: {n}\ndescription: Use when training. Train.\n---\n\n# {n}\n\nUse tray 2.\n"
        runs = (
            ("c1", "skill_manage", [  # categorized create + edit, and a second skill, in one call
                {"action": "create", "name": "axolotl", "category": "mlops", "content": body.format(n="axolotl")},
                {"action": "patch", "name": "axolotl", "old_string": "tray 2", "new_string": "tray 3"},
                {"action": "create", "name": "lora", "category": "research", "content": body.format(n="lora")}], True),
            ("c2", "skill_manage", [{"action": "patch", "name": "axolotl", "content": body.format(n="axolotl")}], True),
            ("c3", "skill_view", None, True),
            ("c4", "skill_manage", [  # rolled back: the patch matches nothing
                {"action": "create", "name": "ghost", "content": body.format(n="ghost")},
                {"action": "patch", "name": "ghost", "old_string": "absent text", "new_string": "x"}], False),
            ("c5", "skill_manage", [{"action": "delete", "name": "lora"}], True),
        )
        seed_session(db, session_id="ops", source="cli", model="m")
        for call_id, tool, ops, succeeds in runs:
            args = {"name": "axolotl"} if tool == "skill_view" else {"operations": ops}
            result = skills_tool.skill_view(**args) if tool == "skill_view" else skill_manage(action="", name="", operations=ops)
            assert json.loads(result)["success"] is succeeds, result
            _skill_turn(db, "ops", _skill_call(call_id, tool, **args), result)
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 3), "research/lora": (0, 2)}

    def test_unverifiable_or_staged_operations_batches(self, db):
        """A batch with no result row keeps each op's own name (a missing op name takes the call's); a batch staged
        for approval applied nothing yet; a success without a row for the op is not counted."""
        seed_session(db, session_id="batch", source="cli", model="m")
        _skill_turn(db, "batch", _skill_call("c1", "skill_manage", name="axolotl", operations=[
            {"action": "patch", "old_string": "a", "new_string": "b"}, {"action": "patch", "name": "lora", "content": "---"}]), None)
        _skill_turn(db, "batch", _skill_call("c2", "skill_manage", operations=[{"action": "patch", "name": "staged", "content": "---"}]),
                    {"success": True, "staged": True, "pending_id": "p1", "gist": "batch(1 ops: patch) on staged"})
        _skill_turn(db, "batch", _skill_call("c3", "skill_manage", operations=[
            {"action": "patch", "name": "kept", "content": "---"}, {"action": "patch", "name": "rowless", "content": "---"}]),
                    {"success": True, "operations_applied": 1, "results": [{"name": "kept", "action": "patch", "success": True}]})
        assert _by_skill(_skills(db)) == {"axolotl": (0, 1), "lora": (0, 1), "kept": (0, 1)}

    @pytest.mark.parametrize("call_id", ["call_貓", 'call_"q"', "call_back\\slash"])
    def test_ids_the_stored_json_escapes_still_pair_with_their_results(self, db, call_id):
        seed_session(db, session_id="esc", source="cli", model="m")
        _skill_turn(db, "esc", _skill_call(call_id, "skill_view", name="axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        _skill_turn(db, "esc", _skill_call(call_id, "skill_manage", action="patch", name="ghost"), {"success": False, "error": "nope"})
        _skill_turn(db, "esc", _skill_call(call_id, "skill_view", name="axolotl", file_path="references/a.md"),
                    {"success": True, "name": "axolotl", "file": "references/a.md", "content": "..."})
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 0)}

    def test_failed_actions_do_not_count_and_successes_do(self, db):
        seed_session(db, session_id="failed", source="cli", model="m")
        _skill_turn(db, "failed", _skill_call("c1", "skill_manage", action="patch", name="ghost", old_string="x", new_string="y"),
                    {"success": False, "error": "Skill 'ghost' not found."})
        _skill_turn(db, "failed", _skill_call("c2", "skill_view", name="ghost"), {"error": "boom"})
        _skill_turn(db, "failed", _skill_call("c3", "skill_manage", action="patch", name="axolotl", old_string="x", new_string="y"),
                    {"success": True, "message": "Patched SKILL.md in skill 'axolotl' (1 replacement)."})
        skills = _skills(db)
        assert _by_skill(skills) == {"axolotl": (0, 1)}
        assert skills["summary"]["total_skill_actions"] == 1

    def test_unverifiable_calls_keep_their_argument(self, db):
        """No result row (interrupted turn), no call id (older rows) or a result that is not JSON: count, don't guess."""
        seed_session(db, session_id="legacy", source="cli", model="m")
        _skill_turn(db, "legacy", _skill_call("c1", "skill_view", name="interrupted"), None)
        seed_messages(db, "legacy", dict(role="assistant", content="", tool_calls=[
            {"function": {"name": "skill_view", "arguments": '{"name":"no-id"}'}}]))
        _skill_turn(db, "legacy", _skill_call("c2", "skill_view", name="timed-out"), "Error executing tool 'skill_view': timed out")
        assert _by_skill(_skills(db)) == {"interrupted": (1, 0), "no-id": (1, 0), "timed-out": (1, 0)}

    def test_a_notice_after_the_result_still_verifies_it(self, db):
        seed_session(db, session_id="notice", source="cli", model="m")
        content = json.dumps(_view_result("mlops/axolotl/SKILL.md")) + "\n\n[Subdirectory context: AGENTS.md]\n..."
        _skill_turn(db, "notice", _skill_call("c1", "skill_view", name="axolotl"), content)
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 0)}

    def test_reused_call_ids_pair_each_call_with_its_own_result(self, db):
        """Providers that number calls per turn reuse ``call_0`` within one session: each call takes the first result
        after it, and a call whose result never landed does not borrow the next call's."""
        seed_session(db, session_id="reuse", source="cli", model="m")
        _skill_turn(db, "reuse", _skill_call("call_0", "skill_view", name="axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        _skill_turn(db, "reuse", _skill_call("call_0", "skill_view", name="lost"), None)
        _skill_turn(db, "reuse", _skill_call("call_0", "skill_manage", action="patch", name="ghost"), {"success": False, "error": "nope"})
        # Another session's result with the same id is not this session's.
        seed_session(db, session_id="other", source="cli", model="m")
        seed_messages(db, "other", dict(role="tool", content=json.dumps({"success": False}), tool_call_id="call_0"))
        assert _by_skill(_skills(db)) == {"mlops/axolotl": (1, 0), "lost": (1, 0)}

    def test_report_of_sessions_all_started_before_the_window_keeps_their_skills(self, db):
        """Every session started before the cutoff, so the session report is empty, yet a skill was loaded in the window."""
        seed_session(db, session_id="resumed", source="cli", model="m")
        _sql(db, "UPDATE sessions SET started_at = ? WHERE id = 'resumed'", (time.time() - 60 * 86400,))
        _skill_turn(db, "resumed", _skill_call("c1", "skill_view", name="axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        assert report["empty"] is True
        assert _by_skill(report["skills"]) == {"mlops/axolotl": (1, 0)}
        assert "mlops/axolotl" in engine.format_terminal(report)
        assert "mlops/axolotl" in engine.format_gateway(report)
        assert engine.get_usage_breakdown(days=30)["skills"] == report["skills"]

    def test_source_filter_applies_to_the_correlated_reads(self, db):
        seed_session(db, session_id="cli-s", source="cli", model="m")
        _skill_turn(db, "cli-s", _skill_call("c1", "skill_view", name="axolotl"), _view_result("mlops/axolotl/SKILL.md"))
        seed_session(db, session_id="tg-s", source="telegram", model="m")
        _skill_turn(db, "tg-s", _skill_call("c1", "skill_view", name="axolotl"), _view_result("research/axolotl/SKILL.md"))
        assert _by_skill(_skills(db, source="cli")) == {"mlops/axolotl": (1, 0)}
        assert _by_skill(_skills(db, source="telegram")) == {"research/axolotl": (1, 0)}

    def test_reads_bind_a_fixed_number_of_variables_whatever_the_session_count(self, db, monkeypatch):
        """A per-session ``IN (...)`` list would exceed SQLite's bound-variable limit on a large report; force a tiny
        limit on the insights read connection so the regression shows on any SQLite build."""
        import contextlib
        import sqlite3

        for i in range(10):
            seed_session(db, session_id=f"many-{i}", source="cli", model="m")
            _skill_turn(db, f"many-{i}", _skill_call("call_1", "skill_view", name="axolotl"), _view_result("axolotl/SKILL.md"))
        holder = raw_holder(db)
        original = holder._read_ctx_with_timeout

        @contextlib.contextmanager
        def limited(busy_timeout_s):
            with original(busy_timeout_s) as conn:
                previous = conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 4)
                try:
                    yield conn
                finally:
                    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, previous)

        monkeypatch.setattr(holder, "_read_ctx_with_timeout", limited)
        assert _by_skill(_skills(db, source="cli")) == {"axolotl": (10, 0)}
        assert _by_skill(_skills(db)) == {"axolotl": (10, 0)}


# =========================================================================
# Formatting
# =========================================================================

class TestTerminalFormatting:

    def test_reports_show_tokens_and_no_dollar_total(self, db):
        """Neither text report prints a cost, whatever mix of priced, subscription and unpriced usage it covers."""
        for sid, model, provider, cost, status in (("est", "model-a", "custom", 1.5, "estimated"),
                                                   ("inc", "gpt-5.4-mini", "openai-codex", 0.0, "included"),
                                                   ("unk", "my-custom-model", "custom", None, "unknown")):
            seed_session(db, session_id=sid, source="cli", model=model)
            seed_usage(db, sid, input_tokens=1000, output_tokens=500, model=model, billing_provider=provider,
                       estimated_cost_usd=cost, cost_status=status, cost_source="provider", api_call_count=1)
        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        for text in (engine.format_terminal(report), engine.format_gateway(report)):
            assert "4,500" in text
            assert "$" not in text and "cost" not in text.lower()


# =========================================================================
# Edge cases
# =========================================================================

class TestEdgeCases:

    def test_session_with_no_model(self, db):
        """Sessions with NULL model should not crash."""
        seed_session(db, session_id="s1", source="cli")
        seed_usage(db, "s1", input_tokens=1000, output_tokens=500)

        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        assert report["empty"] is False

        models = report["models"]
        assert len(models) == 1
        assert models[0]["model"] == "unknown"
        assert models[0]["has_pricing"] is False

    def test_mixed_commercial_and_custom_models(self, db):
        """Mix of commercial and custom models: only commercial ones get costs."""
        seed_session(db, session_id="s1", source="cli", model="anthropic/claude-sonnet-4-20250514")
        seed_usage(db,
            "s1",
            input_tokens=10000,
            output_tokens=5000,
            billing_provider="anthropic",
        )
        seed_session(db, session_id="s2", source="cli", model="my-local-llama")
        seed_usage(db, "s2", input_tokens=10000, output_tokens=5000)

        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)

        # Cost should only come from gpt-4o, not from the custom model
        overview = report["overview"]
        assert overview["estimated_cost"] > 0
        assert "claude-sonnet-4-20250514" in overview["models_with_pricing"]  # list now, not set
        assert "my-local-llama" in overview["models_without_pricing"]

        # Verify individual model entries
        claude = next(m for m in report["models"] if m["model"] == "claude-sonnet-4-20250514")
        assert claude["has_pricing"] is True
        assert claude["cost"] > 0

        llama = next(m for m in report["models"] if m["model"] == "my-local-llama")
        assert llama["has_pricing"] is False
        assert llama["cost"] == 0.0

    def test_only_one_platform(self, db):
        """Single-platform usage should still work."""
        seed_session(db, session_id="s1", source="cli", model="test")

        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        assert len(report["platforms"]) == 1
        assert report["platforms"][0]["platform"] == "cli"


def _label(db, session_id, source, created_source):
    seed_session(db, session_id=session_id, source=source, model="model-a")
    seed_messages(db, session_id, dict(role="user", content="hi"))
    _sql(db, "UPDATE sessions SET created_source = ? WHERE id = ?", (created_source, session_id))


def test_source_filter_includes_gateway_local_rows_that_surface_created(db):
    """The gateway stores interactive CLI/TUI rows as ``local`` (``created_source`` keeps the
    surface), so ``/insights --source cli`` reads both labels (tracker #134889 CLI-23)."""
    _label(db, "legacy-cli", "cli", "cli")
    _label(db, "local-cli", "local", "cli")
    _label(db, "local-tui", "local", "tui")
    _label(db, "tg", "telegram", "telegram")
    engine = InsightsEngine(db, persistence=db)
    assert engine.generate(days=30, source="cli")["overview"]["total_sessions"] == 2
    assert engine.generate(days=30, source="tui")["overview"]["total_sessions"] == 1
    assert engine.generate(days=30, source="telegram")["overview"]["total_sessions"] == 1


def test_source_filter_on_a_db_without_created_source(db):
    """A DB an older writer left behind (read-only opens skip migrations) still filters by label."""
    _label(db, "legacy-cli", "cli", "cli")
    # SQLite refuses DROP COLUMN while an index references the column.
    _sql(db, "DROP INDEX IF EXISTS idx_sessions_local_created_started")
    _sql(db, "ALTER TABLE sessions DROP COLUMN created_source")
    with open_persistence_reader(store_location(db.scope)) as reader:
        assert InsightsEngine(None, persistence=reader).generate(days=30, source="cli")["overview"]["total_sessions"] == 1


@pytest.mark.parametrize("read_only", [False, True], ids=["writer_handle", "reader_handle"])
def test_generate_drains_the_writers_queue_when_it_holds_one(db, monkeypatch, read_only):
    """A writer's handle beside the store drains its accounting queue; beside a reader the store drains its own."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    store_flush = MagicMock()
    store = SimpleNamespace(flush_token_counts=store_flush)

    db.ready()
    with open_persistence_reader(store_location(db.scope)) as reader:
        persistence = SimpleNamespace(read_only=read_only, usage=MagicMock(), usage_analytics=reader.usage_analytics)
        InsightsEngine(store, persistence=persistence).generate(days=30)

    assert persistence.usage.flush_usage.call_count == (0 if read_only else 1)
    assert store_flush.call_count == (1 if read_only else 0)


def test_reads_go_through_the_handle_usage_analytics(populated_db):
    """With a handle the engine reads its usage analytics, the same report a reader beside the store gives."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    with open_persistence_reader(store_location(populated_db.scope)) as reader:
        expected = InsightsEngine(None, persistence=reader).generate(days=30)
        analytics = MagicMock(wraps=reader.usage_analytics)
        handle = SimpleNamespace(read_only=True, usage_analytics=analytics)
        report = InsightsEngine(populated_db, persistence=handle).generate(days=30)
    assert analytics.insight_sessions.call_count == 1 and analytics.insight_model_usage.call_count == 1
    expected.pop("generated_at")
    report.pop("generated_at")
    assert report == expected
