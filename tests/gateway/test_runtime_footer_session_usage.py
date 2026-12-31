"""Integration tests for the opt-in ``session_tokens`` runtime-footer field: the scoped
persisted read (compression lineage included) and the resolved-config gate."""

from __future__ import annotations

import asyncio

import pytest

from gateway.config import Platform
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.session import SessionSource
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session, seed_usage


class _FooterRunner(GatewayTurnPersistenceMixin):
    def __init__(self, store):
        self._store = store
        self.persistence_reads = 0

    @property
    def persistence(self):
        self.persistence_reads += 1
        return self._store


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id="42", chat_type="dm", user_id="u")


def _configure(monkeypatch, config):
    import gateway.run as gateway_run

    monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda *a, **k: config)
    monkeypatch.setattr(gateway_run, "_platform_config_key",
                        lambda platform: getattr(platform, "value", str(platform)))
    monkeypatch.setattr(gateway_run, "_terminal_scope_cwd", lambda default="": "/tmp/wd")


def test_footer_session_tokens_reads_scoped_store_and_sums_compression_lineage(tmp_path, monkeypatch):
    config = {"display": {"runtime_footer": {"enabled": True, "fields": ["model", "session_tokens"]}}}
    _configure(monkeypatch, config)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "root", "telegram")
        seed_usage(store, "root", input_tokens=200, output_tokens=50, cache_read_tokens=100,
                   api_call_count=2, model="m")
        store.sessions.end("root", "compression")
        seed_session(store, "stale", "telegram", parent_session_id="root")
        seed_usage(store, "stale", input_tokens=9_999, api_call_count=9, model="m")
        seed_session(store, "child", "telegram", parent_session_id="root")
        seed_usage(store, "child", input_tokens=300, output_tokens=70, cache_read_tokens=20,
                   cache_write_tokens=10, api_call_count=1, model="m")
        runner = _FooterRunner(store)
        result = {"model": "openai/m", "last_prompt_tokens": 100, "context_length": 1000}

        footer, reply = asyncio.run(
            runner._hmwa_footered_reply(result, _source(), "child", "answer", 1.0, False))

        assert runner.persistence_reads == 1
        assert footer == "m · 📊 3 req · In: 630 (cache: 130) · Out: 120 · Total: 750"
        assert "answer\n\n" + footer == str(reply)


def test_footer_session_tokens_skips_a_branch_origin_conversation(tmp_path, monkeypatch):
    config = {"display": {"runtime_footer": {"enabled": True, "fields": ["session_tokens"]}}}
    _configure(monkeypatch, config)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "origin", "telegram")
        seed_usage(store, "origin", input_tokens=9_000, output_tokens=900, api_call_count=9, model="m")
        seed_session(store, "branch", "telegram", parent_session_id="origin",
                     model_config={"_branched_from": "origin"})
        seed_usage(store, "branch", input_tokens=200, output_tokens=50, api_call_count=2, model="m")
        store.sessions.end("branch", "compression")
        seed_session(store, "tip", "telegram", parent_session_id="branch",
                     model_config={"_branched_from": "origin"})
        seed_usage(store, "tip", input_tokens=300, output_tokens=70, api_call_count=1, model="m")
        runner = _FooterRunner(store)
        result = {"model": "m", "last_prompt_tokens": 10, "context_length": 1000}

        footer, _reply = asyncio.run(
            runner._hmwa_footered_reply(result, _source(), "tip", "answer", 1.0, False))

        # Only the branch's own lineage (branch + tip): 500 in, 120 out, 3 calls.
        assert footer == "📊 3 req · In: 500 · Out: 120 · Total: 620"


@pytest.mark.parametrize("config", [
    {"display": {"runtime_footer": {"enabled": False, "fields": ["model", "session_tokens"]}}},
    {"display": {"runtime_footer": {"enabled": True, "fields": ["model", "context_pct"]}}},
    {},
], ids=["disabled", "field-not-selected", "unset"])
def test_no_session_usage_lookup_unless_configured(tmp_path, monkeypatch, config):
    _configure(monkeypatch, config)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "s", "telegram")
        runner = _FooterRunner(store)

        async def _boom(_session_id):
            raise AssertionError("session usage must not be read when the field is not selected")

        monkeypatch.setattr(runner, "_hmwa_session_usage", _boom)
        result = {"model": "m", "last_prompt_tokens": 100, "context_length": 1000}

        footer, _reply = asyncio.run(
            runner._hmwa_footered_reply(result, _source(), "s", "answer", 1.0, False))

        assert runner.persistence_reads == 0
        if config.get("display", {}).get("runtime_footer", {}).get("enabled"):
            assert footer == "m · 10%"
        else:
            assert footer == ""


def test_footer_session_tokens_available_without_persisted_row_renders_nothing(tmp_path, monkeypatch):
    config = {"display": {"runtime_footer": {"enabled": True, "fields": ["model", "session_tokens"]}}}
    _configure(monkeypatch, config)
    with open_persistence(profile_scope(home=tmp_path)) as store:
        runner = _FooterRunner(store)
        result = {"model": "m", "last_prompt_tokens": 10, "context_length": 1000}

        footer, _reply = asyncio.run(
            runner._hmwa_footered_reply(result, _source(), "missing", "answer", 1.0, False))

        assert footer == "m"
