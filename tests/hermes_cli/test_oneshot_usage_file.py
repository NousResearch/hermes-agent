"""Tests for hermes -z --usage-file (per-run JSON usage report)."""

import json

import pytest

from hermes_cli.oneshot import _write_usage_file


def _result(**overrides):
    base = {
        "estimated_cost_usd": 0.1234,
        "cost_status": "estimated",
        "cost_source": "pricing-table",
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_read_tokens": 800,
        "cache_write_tokens": 0,
        "reasoning_tokens": 50,
        "total_tokens": 1250,
        "api_calls": 3,
        "model": "openai/gpt-5.5",
        "provider": "openrouter",
        "session_id": "abc123",
        "completed": True,
        "failed": False,
    }
    base.update(overrides)
    return base


class TestWriteUsageFile:
    def test_writes_report_with_cost_and_tokens(self, tmp_path):
        path = tmp_path / "usage.json"
        _write_usage_file(str(path), _result())
        report = json.loads(path.read_text())
        assert report["estimated_cost_usd"] == 0.1234
        assert report["input_tokens"] == 1000
        assert report["output_tokens"] == 200
        assert report["model"] == "openai/gpt-5.5"
        assert report["api_calls"] == 3
        assert report["failed"] is False
        assert "failure" not in report


    def test_failure_marks_failed_and_records_message(self, tmp_path):
        path = tmp_path / "usage.json"
        _write_usage_file(str(path), {}, failure="boom")
        report = json.loads(path.read_text())
        assert report["failed"] is True
        assert report["failure"] == "boom"
        # Missing result fields serialize as null, not KeyError.
        assert report["estimated_cost_usd"] is None


class TestAuxiliaryLedger:
    """#112848: auxiliary LLM spend (title generation, vision, ...) recorded in session_model_usage
    belongs in the pipeline ledger, additively — the main-loop keys stay main-loop-only."""

    def test_aux_usage_is_a_separate_breakdown_and_main_keys_unchanged(self, tmp_path):
        from hermes_cli.oneshot import _auxiliary_usage, _attach_auxiliary_usage
        from persistence.conversation.usage import TokenCounts
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        handle = open_persistence(profile_scope(home=tmp_path))
        try:
            seed_session(handle, "root", "cli", model="main")
            # Rows from an earlier run of a resumed session must not count toward this run.
            handle.usage.record_auxiliary_usage("root", "vision", model="v",
                                                tokens=TokenCounts(input_tokens=500, output_tokens=5),
                                                estimated_cost_usd=0.5)
            before = _auxiliary_usage(handle, "root", persistence=handle)
            # This run: aux billed to the id the turn started with; compression mints a child id.
            handle.usage.record_auxiliary_usage("root", "title_generation", model="t",
                                                tokens=TokenCounts(input_tokens=40, output_tokens=8),
                                                estimated_cost_usd=0.001)
            seed_session(handle, "child", "cli", model="main", parent_session_id="root")
            result = _result(session_id="child")
            _attach_auxiliary_usage(result, handle, before, persistence=handle)
        finally:
            handle.close()

        path = tmp_path / "usage.json"
        _write_usage_file(str(path), result)
        report = json.loads(path.read_text())
        assert report["api_calls"] == 3 and report["total_tokens"] == 1250  # main loop untouched
        assert report["auxiliary"]["by_task"] == {
            "title_generation": {"api_calls": 1, "input_tokens": 40, "output_tokens": 8, "cache_read_tokens": 0,
                                 "cache_write_tokens": 0, "reasoning_tokens": 0, "estimated_cost_usd": 0.001,
                                 "actual_cost_usd": None, "cost_status": None},
        }
        assert report["auxiliary"]["total_tokens"] == 48
        assert report["total_including_auxiliary"] == {
            "api_calls": 4, "total_tokens": 1298, "estimated_cost_usd": pytest.approx(0.1244),
        }

    def test_resumed_run_reports_only_its_own_reported_part_and_provable_status(self, tmp_path):
        """After a resume the lineage aggregate holds earlier runs' calls too: this run's reported charge is
        the aggregate's growth (a reported $0 stays an explicit 0.0, a mix keeps its reported part without
        counting it twice), and a status is reported only when the aggregates prove it for this run."""
        from hermes_cli.oneshot import _auxiliary_usage, _attach_auxiliary_usage
        from persistence.conversation.usage import TokenCounts
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        def aux(task, model, *, estimate=None, actual=None, status=None):
            handle.usage.record_auxiliary_usage("root", task, model=model, tokens=TokenCounts(input_tokens=10),
                                                estimated_cost_usd=estimate, actual_cost_usd=actual,
                                                cost_status=status)

        handle = open_persistence(profile_scope(home=tmp_path))
        try:
            seed_session(handle, "root", "cli", model="main")
            # Earlier run of the resumed session.
            aux("compression", "c", actual=0.25)                     # every call reported so far
            aux("vision", "v", estimate=0.04, status="estimated")    # catalog estimate only
            aux("session_search", "s", status="unknown")              # unpriced
            aux("skills_hub", "k", actual=0.0)                        # a reported $0
            aux("image_gen", "i", actual=0.12)
            before = _auxiliary_usage(handle, "root", persistence=handle)
            # This run.
            aux("image_gen", "i", estimate=0.01)  # same row, no provider charge this time
            aux("compression", "c", actual=0.10)                     # still all reported
            aux("vision", "v2", actual=0.30)                         # reported beside the earlier estimate
            aux("session_search", "s", estimate=0.02, status="estimated")  # was unknown before: unknowable now
            aux("skills_hub", "k", actual=0.0)                        # another reported $0
            aux("title_generation", "t", actual=0.0)                  # first call: explicit zero
            aux("web_extract", "w", status="unknown")                 # first call: unpriced
            result = _result(session_id="root")
            _attach_auxiliary_usage(result, handle, before, persistence=handle)
        finally:
            handle.close()

        path = tmp_path / "usage.json"
        _write_usage_file(str(path), result)
        report = json.loads(path.read_text())
        cost = {task: (row["estimated_cost_usd"], row["actual_cost_usd"], row["cost_status"])
                for task, row in report["auxiliary"]["by_task"].items()}
        assert cost == {
            "compression": (pytest.approx(0.10), pytest.approx(0.10), "actual"),
            "vision": (pytest.approx(0.30), pytest.approx(0.30), None),   # mixed lineage: part kept, status not guessed
            "session_search": (pytest.approx(0.02), None, None),
            "skills_hub": (0.0, 0.0, "actual"),
            "title_generation": (0.0, 0.0, "actual"),
            "web_extract": (0.0, None, "unknown"),
            "image_gen": (pytest.approx(0.01), None, None),
        }
        assert report["auxiliary"]["estimated_cost_usd"] == pytest.approx(0.43)
        assert report["auxiliary"]["actual_cost_usd"] == pytest.approx(0.40)  # never 0.65: earlier runs excluded
        assert report["auxiliary"]["cost_status"] == "unknown"
        assert report["total_including_auxiliary"]["estimated_cost_usd"] == pytest.approx(0.1234 + 0.43)

    def test_waits_for_in_flight_title_thread(self, tmp_path):
        import threading
        import time

        from agent import title_generator
        from hermes_cli.oneshot import _attach_auxiliary_usage
        from persistence.conversation.usage import TokenCounts
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_seed import seed_session

        handle = open_persistence(profile_scope(home=tmp_path))
        try:
            seed_session(handle, "s", "cli", model="main")

            def late_row():
                time.sleep(0.2)
                handle.usage.record_auxiliary_usage("s", "title_generation", model="t",
                                                    tokens=TokenCounts(input_tokens=7, output_tokens=1))

            thread = threading.Thread(target=late_row, name="auto-title")
            title_generator._UPGRADE_THREADS.add(thread)
            thread.start()
            result = _result(session_id="s")
            _attach_auxiliary_usage(result, handle, {}, persistence=handle)
        finally:
            handle.close()
        assert result["auxiliary_usage"]["title_generation"]["api_calls"] == 1
