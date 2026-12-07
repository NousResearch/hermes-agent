"""Usage-audit telemetry must never change model-response semantics."""

from contextlib import nullcontext
import importlib
import json
import multiprocessing
import stat
from types import SimpleNamespace

import pytest


def _agent():
    compressor = SimpleNamespace(
        awaiting_real_usage_after_compression=False,
        _verify_compaction_cleared_threshold=False,
        threshold_tokens=100,
        _context_probed=False,
    )
    compressor.update_from_response = lambda _usage: None
    return SimpleNamespace(
        context_compressor=compressor,
        provider="nous",
        api_mode="chat_completions",
        model="anthropic/claude-fable-5.1",
        base_url="https://inference-api.nousresearch.com/v1",
        platform="cli",
        session_id="audit-resilience",
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_total_tokens=0,
        session_input_tokens=0,
        session_output_tokens=0,
        session_cache_read_tokens=0,
        session_cache_write_tokens=0,
        session_reasoning_tokens=0,
        session_api_calls=0,
        session_estimated_cost_usd=0.0,
        session_cost_status="unknown",
        session_cost_source="none",
        _session_db=None,
        verbose_logging=False,
        quiet_mode=True,
        log_prefix="",
    )


def _canonical_usage():
    return SimpleNamespace(
        prompt_tokens=10,
        output_tokens=2,
        total_tokens=12,
        input_tokens=10,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        cache_write_by_ttl=(),
    )


def _response():
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=2,
        total_tokens=12,
        prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
        completion_tokens_details=None,
    )
    return SimpleNamespace(usage=usage, id="response-id", model="anthropic/claude-fable-5.1")


def _isolate_response_accounting(monkeypatch, canonical):
    """Keep this regression focused on the audit boundary, not persistence/pricing internals."""
    from agent import turn_usage
    import agent.prompt_cache_lifecycle as cache_lifecycle
    import agent.prompt_cache_lifecycle.warmer as warmer
    import agent.prompt_cache_clock as cache_clock

    monkeypatch.setattr(turn_usage, "normalize_usage", lambda *_args, **_kwargs: canonical)
    monkeypatch.setattr(turn_usage, "with_served_service_tier", lambda usage, _response: usage)
    monkeypatch.setattr(turn_usage, "calibrate_from_usage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(turn_usage, "capture_usage_anchor", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(turn_usage, "_loop_mod", lambda: SimpleNamespace(_should_rearm_compression_budget=lambda *_args, **_kwargs: False))
    monkeypatch.setattr(turn_usage, "estimate_usage_cost", lambda *_args, **_kwargs: SimpleNamespace(amount_usd=None, status="unknown", source="none"))
    monkeypatch.setattr(cache_lifecycle, "session_totals_lock", lambda _agent: nullcontext())
    monkeypatch.setattr(cache_clock, "record_cache_response", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(warmer, "fold_reply", lambda _agent, callback: callback())


def _record(agent, response):
    from agent.turn_usage import record_response_usage

    return record_response_usage(
        agent,
        response,
        messages=[{"role": "user", "content": "hi"}],
        api_call_count=1,
        api_duration=0.1,
        compression_attempts=0,
        max_compression_attempts=3,
    )


def test_audit_writer_failure_does_not_break_a_successful_response(monkeypatch):
    """Audit is observational: a failed append cannot lose an already-received response."""
    from agent import usage_audit

    agent = _agent()
    _isolate_response_accounting(monkeypatch, _canonical_usage())
    monkeypatch.setattr(
        usage_audit,
        "write_invocation_audit",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("audit disk unavailable")),
    )

    result = _record(agent, _response())

    assert result.compression_attempts == 0
    assert agent.session_api_calls == 1
    assert agent.session_total_tokens == 12


def test_successful_response_without_usage_records_unavailable_audit_without_tokens(monkeypatch):
    """A successful provider reply without usage remains visible without inventing token counts."""
    from agent import usage_audit

    agent = _agent()
    captured = {}
    monkeypatch.setattr(
        usage_audit,
        "write_invocation_audit",
        lambda _agent, **kwargs: captured.update(kwargs),
    )

    result = _record(agent, SimpleNamespace())

    assert result.compression_attempts == 0
    assert captured == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    assert agent.session_api_calls == 1
    assert agent.session_prompt_tokens == 0
    assert agent.session_completion_tokens == 0
    assert agent.session_total_tokens == 0


def test_windows_msvcrt_lock_is_used_when_fcntl_is_unavailable(tmp_path, monkeypatch):
    """Windows uses its byte-range lock rather than writing when ``fcntl`` is absent."""
    from agent import usage_audit

    calls = []

    class FakeMsvcrt:
        LK_LOCK = 1
        LK_UNLCK = 2

        @staticmethod
        def locking(fd, mode, length):
            calls.append((fd, mode, length))

    path = tmp_path / "usage_audit.jsonl"
    monkeypatch.setattr(usage_audit, "fcntl", None)
    monkeypatch.setattr(usage_audit, "msvcrt", FakeMsvcrt)

    usage_audit.append_usage_audit(path, {"entry_type": "test"})

    assert json.loads(path.read_text(encoding="utf-8")) == {"entry_type": "test"}
    assert [mode for _fd, mode, _length in calls] == [FakeMsvcrt.LK_LOCK, FakeMsvcrt.LK_UNLCK]


def test_no_lock_backend_never_creates_or_writes_the_audit_file(tmp_path, monkeypatch):
    """Missing locking support fails closed for telemetry rather than doing an unsafe append."""
    from agent import usage_audit

    path = tmp_path / "usage_audit.jsonl"
    monkeypatch.setattr(usage_audit, "fcntl", None)
    monkeypatch.setattr(usage_audit, "msvcrt", None)

    usage_audit.append_usage_audit(path, {"entry_type": "unsafe-if-written"})

    assert not path.exists()


def test_lock_error_never_creates_or_writes_the_audit_file(tmp_path, monkeypatch):
    """A failed lock acquisition has the same fail-closed telemetry boundary."""
    from agent import usage_audit

    class FailingFcntl:
        LOCK_EX = 1
        LOCK_UN = 2

        @staticmethod
        def flock(_fd, _mode):
            raise OSError("lock unavailable")

    path = tmp_path / "usage_audit.jsonl"
    monkeypatch.setattr(usage_audit, "fcntl", FailingFcntl)
    monkeypatch.setattr(usage_audit, "msvcrt", None)

    usage_audit.append_usage_audit(path, {"entry_type": "unsafe-if-written"})

    assert not path.exists()


def test_missing_lock_backend_does_not_break_a_successful_response(tmp_path, monkeypatch):
    """The actual fail-closed audit path remains non-fatal after a provider response."""
    from agent import usage_audit

    agent = _agent()
    _isolate_response_accounting(monkeypatch, _canonical_usage())
    audit_path = tmp_path / "usage_audit.jsonl"
    monkeypatch.setattr(usage_audit, "fcntl", None)
    monkeypatch.setattr(usage_audit, "msvcrt", None)
    monkeypatch.setattr(usage_audit, "_usage_audit_path", lambda: audit_path)

    result = _record(agent, _response())

    assert result.compression_attempts == 0
    assert agent.session_api_calls == 1
    assert agent.session_total_tokens == 12
    assert not audit_path.exists()


def test_provider_accounting_failure_still_propagates(monkeypatch):
    """The fail-open boundary covers telemetry only, never provider/accounting failures."""
    from agent import turn_usage

    agent = _agent()
    _isolate_response_accounting(monkeypatch, _canonical_usage())
    monkeypatch.setattr(
        turn_usage,
        "normalize_usage",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("provider usage malformed")),
    )

    with pytest.raises(RuntimeError, match="provider usage malformed"):
        _record(agent, _response())


def _assert_importable_process_target(target) -> None:
    """Ensure a spawn child can resolve its target by module and qualified name."""
    resolved = importlib.import_module(target.__module__)
    for part in target.__qualname__.split("."):
        assert part != "<locals>", "process targets must not be local functions"
        resolved = getattr(resolved, part)
    assert resolved is target


def _write_all_audit_entry_types(path: str, count: int) -> None:
    """Child target: invoke each production writer against one shared audit file."""
    from agent import usage_audit
    from cron import scheduler

    audit_path = __import__("pathlib").Path(path)
    usage_audit._usage_audit_path = lambda: audit_path
    scheduler._usage_audit_path = lambda: audit_path
    scheduler._ensure_cron_dir = lambda directory: directory.mkdir(parents=True, exist_ok=True)
    agent = SimpleNamespace(
        _usage_audit_job_id="job-1",
        _usage_audit_fire_id="fire-1",
        _credential_pool=None,
        _credential_pool_entry_id=None,
        provider="openai",
        model="gpt-test",
        auth_mode="api_key",
        _fallback_activated=False,
        _primary_runtime={},
    )
    job = {"id": "job-1", "name": "Private name", "prompt": "TOP SECRET prompt", "deliver": None}
    fire = scheduler._FireAudit(job, "job-1", "gpt-test", agent)
    for index in range(count):
        usage_audit.write_invocation_audit(
            agent, prompt_tokens=index, completion_tokens=1, total_tokens=index + 1,
        )
        fire.write({"prompt_tokens": index, "completion_tokens": 1, "total_tokens": index + 1}, None)
        scheduler._write_usage_suppression(job, "job-1", "preflight_gate")


def test_audit_writers_share_an_interprocess_lock_and_keep_sensitive_job_data_out(tmp_path):
    """Parallel invocation/fire/suppression writers leave whole JSON lines, 0600 and no free text."""
    audit_path = tmp_path / "cron" / "usage_audit.jsonl"
    _assert_importable_process_target(_write_all_audit_entry_types)
    context = multiprocessing.get_context("spawn")
    writers = [context.Process(target=_write_all_audit_entry_types, args=(str(audit_path), 15)) for _ in range(3)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=20)
        assert writer.exitcode == 0

    text = audit_path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 3 * 15 * 3
    assert {row["entry_type"] for row in rows} == {"invocation", "fire_summary", "suppression"}
    assert "Private name" not in text
    assert "TOP SECRET prompt" not in text
    assert stat.S_IMODE(audit_path.stat().st_mode) == 0o600


def test_moa_aggregate_is_marked_non_attributable_instead_of_using_the_virtual_route(monkeypatch):
    """A MoA total includes advisor usage, so it cannot be assigned to the aggregator route."""
    from agent import turn_usage, usage_audit

    agent = _agent()
    _isolate_response_accounting(monkeypatch, _canonical_usage())
    captured = {}
    monkeypatch.setattr(
        turn_usage,
        "_fold_moa_usage",
        lambda _agent, usage: (object(), usage, None, True),
    )
    monkeypatch.setattr(
        usage_audit,
        "write_invocation_audit",
        lambda *_args, **kwargs: captured.update(kwargs),
    )

    _record(agent, _response())

    assert captured["non_attributable_moa_aggregate"] is True
