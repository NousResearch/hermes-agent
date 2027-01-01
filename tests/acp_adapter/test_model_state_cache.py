"""Process-local model_state cache: build once per worker, invalidate on config/credential edits."""
import pytest

from acp.schema import SessionModelState
from acp_adapter import gateway_session_meta as meta


@pytest.fixture(autouse=True)
def _clear_cache():
    meta._MODEL_STATE_CACHE.clear()
    yield
    meta._MODEL_STATE_CACHE.clear()


_UNSET = object()


def _state(tag):
    return SessionModelState.model_construct(available_models=[], current_model_id=tag)


def _patch_build(monkeypatch, result=_UNSET, error=None, calls=None):
    def build(model, provider, base_url):
        if calls is not None:
            calls.append((model, provider, base_url))
        if error is not None:
            raise error
        return _state(model) if result is _UNSET else result
    monkeypatch.setattr("acp_adapter.model_catalog.build_model_state", build)


def _patch_stamp(monkeypatch, value):
    holder = {"stamp": value}
    monkeypatch.setattr(meta, "_model_state_stamp", lambda: holder["stamp"])
    return holder


def test_second_call_reuses_the_cached_catalog(monkeypatch):
    calls = []
    _patch_build(monkeypatch, calls=calls)
    _patch_stamp(monkeypatch, ("s1",))
    info = {"model": "m", "provider": "custom"}
    first = meta.model_state(info)
    second = meta.model_state(info)
    assert len(calls) == 1
    assert first.current_model_id == second.current_model_id == "m"


def test_stamp_change_invalidates_the_cache(monkeypatch):
    calls = []
    _patch_build(monkeypatch, calls=calls)
    holder = _patch_stamp(monkeypatch, ("s1",))
    info = {"model": "m", "provider": "custom"}
    meta.model_state(info)
    holder["stamp"] = ("s2",)  # a credential/config edit lands
    meta.model_state(info)
    assert len(calls) == 2


def test_none_result_falls_back_and_is_not_cached(monkeypatch):
    calls = []
    _patch_build(monkeypatch, result=None, calls=calls)
    fallbacks = []
    monkeypatch.setattr("acp_adapter.model_catalog.fallback_model_state",
                        lambda m, p: fallbacks.append((m, p)) or _state("fallback"))
    _patch_stamp(monkeypatch, ("s1",))
    info = {"model": "m", "provider": "custom"}
    meta.model_state(info)
    meta.model_state(info)
    assert len(calls) == 2
    assert len(fallbacks) == 2


def test_build_error_falls_back_and_is_not_cached(monkeypatch):
    calls = []
    _patch_build(monkeypatch, error=RuntimeError("boom"), calls=calls)
    monkeypatch.setattr("acp_adapter.model_catalog.fallback_model_state", lambda m, p: _state("fallback"))
    _patch_stamp(monkeypatch, ("s1",))
    info = {"model": "m", "provider": "custom"}
    assert meta.model_state(info).current_model_id == "fallback"
    meta.model_state(info)
    assert len(calls) == 2


def test_cached_entry_is_returned_as_a_deep_copy(monkeypatch):
    _patch_build(monkeypatch)
    _patch_stamp(monkeypatch, ("s1",))
    info = {"model": "m", "provider": "custom"}
    first = meta.model_state(info)
    second = meta.model_state(info)
    assert first is not second
    first.current_model_id = "mutated-by-consumer"
    third = meta.model_state(info)
    assert third.current_model_id == "m"


def test_distinct_model_provider_keys_build_separately(monkeypatch):
    calls = []
    _patch_build(monkeypatch, calls=calls)
    _patch_stamp(monkeypatch, ("s1",))
    meta.model_state({"model": "m1", "provider": "custom"})
    meta.model_state({"model": "m2", "provider": "custom"})
    assert len(calls) == 2
