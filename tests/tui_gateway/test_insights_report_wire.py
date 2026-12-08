"""`insights.get` on the wire: the ``agent/insights.py`` report the verb ships must satisfy the
contract for EVERY branch of the handler, not just a happy path. A rejected result is silent on the
wire — the client keeps its previous answer and the TUI's `/insights` looks unchanged — so this is
the test that proves the panel has data to render.

Branches covered: populated store (every section main's `/insights` prints reaches the wire),
source filter, empty store (the engine ships `overview: {}` / `activity: {}`, which the handler
normalises to `empty: true` so the client renders one "no sessions" line instead of seven empty
sections), engine failure (degrades to the empty shape, never a 5017), and the params gate
(`source` accepted, an unknown key refused).
"""

import sqlite3
import time

import pytest
from pydantic import ValidationError

from agent.insights import InsightsEngine
from hermes_state import SessionDB
from tui_gateway.contracts.tools_commands import InsightsGetParams, InsightsGetResult, InsightsReport
from tui_gateway.methods_tools import _insights_report


@pytest.fixture()
def db(tmp_path):
    db_path = tmp_path / "state.db"
    session_db = SessionDB(db_path=db_path)
    session_db.db_path = db_path  # the engine's reader-beside-db fallback reads .db_path
    yield session_db
    session_db.close()


@pytest.fixture()
def populated_db(db):
    """Two sessions with tools, a skill load and an edit, and tokens: every panel section has a row."""
    now, day = time.time(), 86400

    def backdate(session_id, column, value):
        conn = sqlite3.connect(str(db.db_path))
        conn.execute(f"UPDATE sessions SET {column} = ? WHERE id = ?", (value, session_id))
        conn.commit()
        conn.close()

    def tokens(session_id, input_tokens, output_tokens):
        conn = sqlite3.connect(str(db.db_path))
        conn.execute("UPDATE sessions SET input_tokens = ?, output_tokens = ? WHERE id = ?",
                     (input_tokens, output_tokens, session_id))
        conn.commit()
        conn.close()

    db.create_session(session_id="s1", source="cli", model="anthropic/claude-sonnet-4-20250514", user_id="u")
    backdate("s1", "started_at", now - 2 * day)
    db.end_session("s1", end_reason="user_exit")
    backdate("s1", "ended_at", now - 2 * day + 3600)
    tokens("s1", 50000, 15000)
    db.append_message("s1", role="user", content="Fix the bug")
    db.append_message("s1", role="assistant", content="Looking.",
                      tool_calls=[{"function": {"name": "read_file"}}])
    db.append_message("s1", role="tool", content="...", tool_name="read_file")
    db.append_message("s1", role="assistant", content="Loading the workflow.",
                      tool_calls=[{"function": {"name": "skill_view", "arguments": '{"name":"github"}'}}])
    db.append_message("s1", role="assistant", content="Patched.",
                      tool_calls=[{"function": {"name": "skill_manage", "arguments": '{"name":"github"}'}}])

    db.create_session(session_id="s2", source="telegram", model="deepseek-chat", user_id="u")
    backdate("s2", "started_at", now - 5 * day)
    db.end_session("s2", end_reason="timeout")
    backdate("s2", "ended_at", now - 5 * day + 1800)
    tokens("s2", 20000, 8000)
    db.append_message("s2", role="user", content="Search this")
    db.append_message("s2", role="assistant", content="Searching.",
                      tool_calls=[{"function": {"name": "web_search"}}])
    db.append_message("s2", role="tool", content="results", tool_name="web_search")
    return db


def _verb_result(report: dict, sessions: int, messages: int) -> InsightsGetResult:
    """The handler's dict through the wire gate (``_ok(rid, {...})``, then registry validation)."""
    return InsightsGetResult.model_validate({"days": 30, "sessions": sessions, "messages": messages, "report": report})


# ── populated store: every section main's /insights prints is on the wire ──────

def test_full_report_validates_and_carries_every_panel_section(populated_db):
    wire = _insights_report(populated_db, 30, None)
    report = InsightsReport.model_validate(wire)
    result = _verb_result(wire, sessions=2, messages=9)

    assert report.empty is False
    assert result.report is not None and result.report.days == 30

    o = report.overview
    assert o is not None
    assert o.total_sessions == 2 and o.total_tool_calls > 0
    assert o.total_input_tokens == 70000 and o.total_output_tokens == 23000
    assert o.user_messages == 2 and o.total_messages > 0
    assert o.date_range_start and o.date_range_end
    assert isinstance(o.estimated_cost, float) and isinstance(o.avg_messages_per_session, float)

    # Models / platforms / tools / skills / activity / notable sessions.
    assert {m.model for m in report.models} == {"claude-sonnet-4-20250514", "deepseek-chat"}
    assert all(m.total_tokens > 0 and m.sessions > 0 for m in report.models)
    assert {p.platform for p in report.platforms} == {"cli", "telegram"}
    assert {t.tool for t in report.tools} <= {"read_file", "web_search", "skill_view", "skill_manage"}
    skills = report.skills
    assert skills is not None and skills.summary.distinct_skills_used == 1
    assert skills.top_skills[0].skill == "github"
    assert skills.top_skills[0].view_count == 1 and skills.top_skills[0].manage_count == 1
    activity = report.activity
    assert activity is not None
    assert [d.day for d in activity.by_day] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert len(activity.by_hour) == 24
    assert activity.busiest_day is not None and activity.active_days > 0
    assert {ts.label for ts in report.top_sessions} >= {"Longest session", "Most messages", "Most tokens"}

    # The counts the verb carried before this patch stay on the wire (existing consumers).
    assert (result.sessions, result.messages) == (2, 9)


def test_source_filter_reaches_the_engine_and_survives_the_gate(populated_db):
    wire = _insights_report(populated_db, 30, "telegram")
    report = InsightsReport.model_validate(wire)

    assert report.source_filter == "telegram"
    assert {p.platform for p in report.platforms} == {"telegram"}


# ── empty store: the engine's empty branch is normalised, not shipped raw ──────

def test_empty_store_ships_scalars_only(db):
    raw = InsightsEngine(db).generate(days=30)

    # The engine ships empty dicts for the sections; they validate as all-default models, and the
    # client would render a "0 sessions" panel with every section header and no row.
    assert raw["empty"] is True and raw["overview"] == {} and raw["activity"] == {}

    wire = _insights_report(db, 30, None)
    report = InsightsReport.model_validate(wire)

    assert report.empty is True and report.days == 30
    assert report.overview is None and report.activity is None and report.skills is None
    assert report.models == [] and report.tools == [] and report.top_sessions == []
    result = _verb_result(wire, sessions=0, messages=0)
    assert result.report is not None and result.report.empty is True


# ── engine failure: degrade to the empty shape, never a 5017 ──────────────────

def test_engine_failure_degrades_to_empty(populated_db, monkeypatch):
    def boom(self, days=30, source=None):
        raise RuntimeError("db unreadable")

    monkeypatch.setattr(InsightsEngine, "generate", boom)
    wire = _insights_report(populated_db, 45, "cli")
    result = _verb_result(wire, sessions=0, messages=0)

    assert wire == {"days": 45, "source_filter": "cli", "empty": True}
    assert result.report is not None and result.report.empty is True


# ── params gate ───────────────────────────────────────────────────────────────

def test_params_accept_days_source_profile_and_refuse_unknown_keys():
    assert InsightsGetParams.model_validate({"days": 7, "source": "cli", "profile": "work"}).source == "cli"
    assert InsightsGetParams.model_validate({}).days is None

    with pytest.raises(ValidationError):
        InsightsGetParams.model_validate({"section": "tools"})
