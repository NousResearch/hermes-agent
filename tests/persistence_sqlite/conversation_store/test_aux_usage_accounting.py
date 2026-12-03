"""Tests for auxiliary usage accounting (issue #23270).

Auxiliary LLM calls (vision, compression, title_generation, ...) record
their token usage into session_model_usage with a ``task`` dimension via
the ambient accounting context (agent/aux_accounting.py), making aux model
spend visible in analytics.
"""
from functools import partial
from types import SimpleNamespace

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import usage as usage_store
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence.sqlite.conversation._store.usage import record_auxiliary_usage, update_token_counts


@pytest.fixture
def db(tmp_path):
    return StoreHolder(tmp_path / "state.db")


def _mk_response(model="aux-model", prompt=100, completion=20):
    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )


def _holder_store(db):
    """A session store whose usage write is the backend's ``record_auxiliary_usage`` on *db*: the store the
    accounting context writes through when no writer handle stands beside it."""
    return SimpleNamespace(record_auxiliary_usage=partial(record_auxiliary_usage, db))


def _usage_rows(db, session_id):
    with db._lock:
        rows = db._conn.execute(
            "SELECT * FROM session_model_usage WHERE session_id = ? ORDER BY task",
            (session_id,),
        ).fetchall()
    return [dict(r) for r in rows]


class TestRecordAuxiliaryUsage:
    def test_records_task_row(self, db):
        create_session(db, "s1", source="cli")
        record_auxiliary_usage(
            db,
            "s1", "vision", model="gemini-3-flash",
            billing_provider="gemini", input_tokens=500, output_tokens=50,
        )
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        r = rows[0]
        assert r["task"] == "vision"
        assert r["model"] == "gemini-3-flash"
        assert r["billing_provider"] == "gemini"
        assert r["input_tokens"] == 500
        assert r["output_tokens"] == 50
        assert r["api_call_count"] == 1

    def test_accumulates_same_task_and_model(self, db):
        create_session(db, "s1", source="cli")
        for _ in range(3):
            record_auxiliary_usage(
                db,
                "s1", "compression", model="glm-5", input_tokens=1000, output_tokens=100,
            )
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        assert rows[0]["input_tokens"] == 3000
        assert rows[0]["api_call_count"] == 3

    def test_explicit_none_api_call_count_uses_default_one(self, db):
        """Explicit None must match the documented default of 1, not become 0."""
        create_session(db, "s1", source="cli")
        record_auxiliary_usage(
            db,
            "s1",
            "vision",
            model="gemini-3-flash",
            input_tokens=10,
            output_tokens=1,
            api_call_count=None,
        )
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        assert rows[0]["api_call_count"] == 1

    def test_main_loop_and_aux_rows_coexist(self, db):
        create_session(db, "s1", source="cli")
        update_token_counts(
            db,
            "s1", input_tokens=100, output_tokens=10,
            model="main-model", billing_provider="nous", api_call_count=1,
        )
        record_auxiliary_usage(
            db,
            "s1", "title_generation", model="main-model",
            billing_provider="nous", input_tokens=40, output_tokens=8,
        )
        rows = _usage_rows(db, "s1")
        tasks = sorted(r["task"] for r in rows)
        assert tasks == ["", "title_generation"]

    def test_existing_row_keeps_null_created_source_and_backfills_profile(self, db, monkeypatch):
        """Skipping the unknown upsert must not skip the NULL profile_name backfill.

        source and created_source stay as they are. A NULL profile_name is filled
        with this store's profile, the same value the upsert would have written.
        """
        create_session(db, "s1", source="local")
        monkeypatch.setattr(usage_store, "_own_profile_name", lambda holder: "default")
        with db._lock:
            db._conn.execute(
                "UPDATE sessions SET created_source=NULL, profile_name=NULL WHERE id=?",
                ("s1",))
            db._conn.commit()
        record_auxiliary_usage(db, "s1", "compression", model="m", input_tokens=1)
        row = get_session(db, "s1")
        assert row["source"] == "local"
        assert row["created_source"] is None
        assert row["profile_name"] == "default"


class TestSchemaMigrationV22:
    def test_v21_db_migrates_with_existing_rows(self, tmp_path):
        """A legacy DB with pre-task rows migrates: rows preserved, task=''."""
        import sqlite3 as _sq
        db = StoreHolder(tmp_path / "state.db")
        create_session(db, "legacy", source="cli")
        update_token_counts(
            db,
            "legacy", input_tokens=42, model="old-model",
            billing_provider="openrouter", api_call_count=1,
        )
        db.close()

        # Rebuild the legacy (v21) table shape: task column absent.
        conn = _sq.connect(tmp_path / "state.db")
        conn.executescript("""
            CREATE TABLE smu_old AS SELECT session_id, model, billing_provider,
                billing_base_url, billing_mode, api_call_count, input_tokens,
                output_tokens, cache_read_tokens, cache_write_tokens,
                reasoning_tokens, estimated_cost_usd, actual_cost_usd,
                cost_status, cost_source, first_seen, last_seen
                FROM session_model_usage;
            DROP TABLE session_model_usage;
            CREATE TABLE session_model_usage (
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                model TEXT NOT NULL,
                billing_provider TEXT NOT NULL DEFAULT '',
                billing_base_url TEXT NOT NULL DEFAULT '',
                billing_mode TEXT NOT NULL DEFAULT '',
                api_call_count INTEGER NOT NULL DEFAULT 0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0,
                actual_cost_usd REAL NOT NULL DEFAULT 0,
                cost_status TEXT,
                cost_source TEXT,
                first_seen REAL,
                last_seen REAL,
                PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode)
            );
            INSERT INTO session_model_usage SELECT * FROM smu_old;
            DROP TABLE smu_old;
            UPDATE schema_version SET version = 21;
        """)
        conn.commit()
        conn.close()

        # Reopen: v22 migration rebuilds the table with task in the PK.
        db2 = StoreHolder(tmp_path / "state.db")
        with db2._lock:
            pk_cols = [
                r[1] for r in db2._conn.execute(
                    "SELECT * FROM pragma_table_info('session_model_usage') WHERE pk > 0"
                ).fetchall()
            ]
            row = db2._conn.execute(
                "SELECT task, input_tokens FROM session_model_usage WHERE session_id = 'legacy'"
            ).fetchone()
        assert "task" in pk_cols
        assert row is not None
        assert row[0] == ""  # legacy rows are main-loop accounting
        assert row[1] == 42
        # And the new dimension works post-migration.
        record_auxiliary_usage(db2, "legacy", "vision", model="v", input_tokens=1)
        db2.close()


class TestAmbientAccountingContext:
    def test_record_aux_usage_writes_through_context(self, db):
        from agent.aux_accounting import (
            record_aux_usage,
            reset_accounting_context,
            set_accounting_context,
        )

        create_session(db, "s1", source="cli")
        token = set_accounting_context(_holder_store(db), "s1")
        try:
            record_aux_usage(_mk_response(model="aux-m"), "vision", provider="gemini")
        finally:
            reset_accounting_context(token)
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        assert rows[0]["task"] == "vision"
        assert rows[0]["model"] == "aux-m"
        assert rows[0]["input_tokens"] == 100
        assert rows[0]["output_tokens"] == 20


    def test_native_anthropic_aux_response_is_recorded(self, db):
        """A native Anthropic aux call must reach session_model_usage: the adapter's usage
        object is read with the Anthropic usage shape (input/output/cache read/cache write)."""
        from unittest.mock import MagicMock, patch

        from agent.aux_accounting import (
            record_aux_usage,
            reset_accounting_context,
            set_accounting_context,
        )
        from agent.auxiliary_client import _AnthropicCompletionsAdapter

        create_session(db, "s1", source="cli")
        sdk_response = SimpleNamespace(usage=SimpleNamespace(
            input_tokens=1000, output_tokens=200,
            cache_read_input_tokens=300, cache_creation_input_tokens=100,
        ))
        adapter = _AnthropicCompletionsAdapter(MagicMock(), "claude-haiku-5-5", is_oauth=False)
        with patch("agent.anthropic_adapter.build_anthropic_kwargs",
                   return_value={"model": "claude-haiku-5-5", "messages": [], "max_tokens": 64}), \
             patch("agent.anthropic_adapter.create_anthropic_message", return_value=sdk_response), \
             patch("agent.transports.get_transport") as mock_gt:
            mock_gt.return_value.normalize_response.return_value = MagicMock(
                content="ok", tool_calls=None, reasoning=None, finish_reason="stop",
            )
            response = adapter.create(
                model="claude-haiku-5-5", messages=[{"role": "user", "content": "hi"}], max_tokens=64,
            )

        token = set_accounting_context(_holder_store(db), "s1")
        try:
            record_aux_usage(response, "title_generation", provider="anthropic")
        finally:
            reset_accounting_context(token)
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        assert rows[0]["task"] == "title_generation"
        assert rows[0]["input_tokens"] == 1000
        assert rows[0]["output_tokens"] == 200
        assert rows[0]["cache_read_tokens"] == 300
        assert rows[0]["cache_write_tokens"] == 100

    def test_writer_handle_records_the_row_the_store_records(self, db, tmp_path, monkeypatch):
        """A writer handle beside the store carries the write and the store is never called; the row
        matches the one the store itself records for the same response."""
        from unittest.mock import MagicMock

        import persistence_assembly
        from agent import usage_pricing
        from agent.aux_accounting import (
            record_aux_usage,
            reset_accounting_context,
            set_accounting_context,
        )

        monkeypatch.setattr(usage_pricing, "estimate_usage_cost",
                            lambda *a, **k: SimpleNamespace(amount_usd=0.0125))
        response = _mk_response(model="aux-m")
        response.usage.prompt_tokens_details = SimpleNamespace(cached_tokens=30)
        response.usage.completion_tokens_details = SimpleNamespace(reasoning_tokens=7)
        create_session(db, "via-store", source="cli")
        create_session(db, "via-handle", source="cli")

        token = set_accounting_context(_holder_store(db), "via-store")
        try:
            record_aux_usage(response, "vision", provider="gemini", base_url="https://g.invalid/v1")
        finally:
            reset_accounting_context(token)
        store = MagicMock()
        with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=tmp_path)) as handle:
            token = set_accounting_context(store, "via-handle", persistence=handle)
            try:
                record_aux_usage(response, "vision", provider="gemini", base_url="https://g.invalid/v1")
            finally:
                reset_accounting_context(token)

        assert store.method_calls == []
        volatile = {"session_id", "first_seen", "last_seen"}
        (by_store,), (by_handle,) = _usage_rows(db, "via-store"), _usage_rows(db, "via-handle")
        assert {k: v for k, v in by_handle.items() if k not in volatile} == {
            k: v for k, v in by_store.items() if k not in volatile}
        assert (by_handle["task"], by_handle["billing_base_url"], by_handle["api_call_count"]) == (
            "vision", "https://g.invalid/v1", 1)
        assert (by_handle["cache_read_tokens"], by_handle["reasoning_tokens"]) == (30, 7)
        assert by_handle["estimated_cost_usd"] == pytest.approx(0.0125)

    def test_reader_handle_leaves_the_write_on_the_store(self, db):
        """A read-only handle is no writer: the store beside it records the usage."""
        from agent.aux_accounting import (
            record_aux_usage,
            reset_accounting_context,
            set_accounting_context,
        )
        from persistence_assembly import open_persistence_reader

        create_session(db, "s1", source="cli")
        with open_persistence_reader(db.db_path) as reader:
            token = set_accounting_context(_holder_store(db), "s1", persistence=reader)
            try:
                record_aux_usage(_mk_response(model="aux-m"), "vision", provider="gemini")
            finally:
                reset_accounting_context(token)
        rows = _usage_rows(db, "s1")
        assert [(r["task"], r["model"], r["input_tokens"]) for r in rows] == [("vision", "aux-m", 100)]


    def test_moa_tasks_excluded(self, db):
        """MoA advisor usage is already folded into the main-loop delta by
        conversation_loop: recording it here would double-count."""
        from agent.aux_accounting import (
            record_aux_usage,
            reset_accounting_context,
            set_accounting_context,
        )

        create_session(db, "s1", source="cli")
        token = set_accounting_context(_holder_store(db), "s1")
        try:
            record_aux_usage(_mk_response(), "moa_reference")
            record_aux_usage(_mk_response(), "moa_aggregator")
        finally:
            reset_accounting_context(token)
        assert _usage_rows(db, "s1") == []



    def test_validate_llm_response_records(self, db):
        """The aux client's validation chokepoint feeds the recorder."""
        from agent.aux_accounting import (
            reset_accounting_context,
            set_accounting_context,
        )
        from agent.auxiliary_client import _validate_llm_response

        create_session(db, "s1", source="cli")
        token = set_accounting_context(_holder_store(db), "s1")
        try:
            out = _validate_llm_response(_mk_response(), "web_extract", provider="openrouter")
        finally:
            reset_accounting_context(token)
        assert out is not None
        rows = _usage_rows(db, "s1")
        assert len(rows) == 1
        assert rows[0]["task"] == "web_extract"
        assert rows[0]["billing_provider"] == "openrouter"



class TestAnalyticsAuxRows:
    def test_aux_usage_rows_and_merge(self, db):
        from hermes_cli.web_server_profiles import _aux_task_summary, _aux_usage_rows, _merge_aux_into_by_model

        create_session(db, "s1", source="cli")
        update_token_counts(
            db,
            "s1", input_tokens=1000, output_tokens=100,
            model="main-model", billing_provider="nous", api_call_count=1,
        )
        record_auxiliary_usage(
            db,
            "s1", "vision", model="vision-model",
            billing_provider="gemini", input_tokens=300, output_tokens=30,
        )
        record_auxiliary_usage(
            db,
            "s1", "compression", model="main-model",
            billing_provider="nous", input_tokens=200, output_tokens=20,
        )

        from persistence_assembly import open_persistence_reader

        with open_persistence_reader(db.db_path) as store:
            aux = _aux_usage_rows(store, cutoff=0)
        assert {r["task"] for r in aux} == {"vision", "compression"}

        by_model = [{
            "model": "main-model", "input_tokens": 1000, "output_tokens": 100,
            "estimated_cost": 0, "sessions": 1, "api_calls": 1,
        }]
        merged = _merge_aux_into_by_model(by_model, aux)
        by_name = {r["model"]: r for r in merged}
        # vision-only model surfaces as its own entry
        assert "vision-model" in by_name
        assert by_name["vision-model"]["input_tokens"] == 300
        # compression folded into the main model's totals
        assert by_name["main-model"]["input_tokens"] == 1200
        assert by_name["main-model"]["api_calls"] == 2

        tasks = _aux_task_summary(aux)
        assert {t["task"] for t in tasks} == {"vision", "compression"}


class TestInsightsAuxTotals:
    def test_overview_totals_include_aux_usage(self, db):
        """`hermes insights` overview must count aux tokens, not just the
        sessions counters (issues #58592, #9979)."""
        from agent.insights import InsightsEngine

        create_session(db, "s1", source="cli")
        update_token_counts(
            db,
            "s1", input_tokens=1000, output_tokens=100,
            model="main-model", billing_provider="nous", api_call_count=1,
        )
        record_auxiliary_usage(
            db,
            "s1", "compression", model="glm-5",
            billing_provider="openrouter", input_tokens=5000, output_tokens=500,
        )
        report = InsightsEngine(db).generate(days=30)
        ov = report["overview"]
        assert ov["total_input_tokens"] == 6000
        assert ov["total_output_tokens"] == 600
        models = {m["model"] for m in report["models"]}
        assert {"main-model", "glm-5"} <= models
