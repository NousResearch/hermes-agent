"""The session row reports the latest accounted main route."""

from typing import TypedDict

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session, get_session
from persistence.sqlite.conversation._store.usage import auxiliary_usage_by_task, update_token_counts


class _RouteFields(TypedDict):
    model: str
    billing_provider: str
    billing_base_url: str
    billing_mode: str


@pytest.mark.parametrize("absolute", [False, True], ids=["delta", "absolute"])
def test_latest_accounted_route_replaces_previous_route(tmp_path, absolute):
    first: _RouteFields = {
        "model": "primary", "billing_provider": "openrouter",
        "billing_base_url": "https://openrouter.ai/api/v1", "billing_mode": "official_models_api",
    }
    latest: _RouteFields = {
        "model": "fallback", "billing_provider": "openai-codex",
        "billing_base_url": "https://chatgpt.com/backend-api/codex", "billing_mode": "subscription_included",
    }
    with StoreHolder(tmp_path / "state.db") as db:
        create_session(db, "s", source="cli", model=first["model"])
        update_token_counts(db, "s", input_tokens=10, api_call_count=1, **first)
        update_token_counts(db, "s", input_tokens=12, api_call_count=2, absolute=absolute, **latest)
        row = get_session(db, "s")
        assert row is not None
        assert {key: row[key] for key in latest} == latest

        # Missing route fields, empty accounting and per-turn routes can't replace it.
        update_token_counts(db, "s", input_tokens=3, api_call_count=1)
        update_token_counts(db, "s", **first)
        update_token_counts(db, "s", input_tokens=4, api_call_count=1, task="voice_chat", **first)
        row = get_session(db, "s")
        assert row is not None
        assert {key: row[key] for key in latest} == latest
        assert auxiliary_usage_by_task(db, "s")["voice_chat"]["input_tokens"] == 4
