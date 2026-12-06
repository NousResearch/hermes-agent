"""Every registered local engine's models appear in the Local picker row, validate, and report vision."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent.local_engine import EngineAvailability, EngineEndpoint
from hermes_cli.inventory import (
    _local_runtime_row, inject_local_runtime_row, load_picker_context,
)
from hermes_cli.local_runtime.capabilities import managed_model_supports_vision
from hermes_cli.local_runtime.engine import LlamaCppEngine
from hermes_cli.models_validate import _Request, _validate_managed_local
from tests._fixtures.local_engine import FakeEngine


def _stage(hermes_home, *names):
    models = hermes_home / "models"
    models.mkdir(exist_ok=True)
    for name in names:
        (models / f"{name}.gguf").write_bytes(b"GGUF" + b"\x00" * 64)


@pytest.fixture
def strata(register_local_engine):
    return register_local_engine(FakeEngine("strata"))


def _req(model):
    return _Request(requested=model, lookup=model, provider="llamacpp", normalized="llamacpp",
                    api_key=None, base_url=None, api_mode=None, headers=None)


def test_row_exists_with_only_an_engine_model(hermes_home, strata):
    row = _local_runtime_row(load_picker_context())
    assert row["slug"] == "llamacpp" and row["name"] == "Local"
    assert row["models"] == ["strata:q"] and row["total_models"] == 1
    assert row["model_engines"] == {"strata:q": {"engine": "strata", "engine_label": "Strata"}}


def test_staged_and_engine_models_share_the_row(hermes_home, strata):
    _stage(hermes_home, "a")
    row = _local_runtime_row(load_picker_context())
    assert row["models"] == ["a", "strata:q"]
    assert list(row["model_engines"]) == ["strata:q"]


def test_no_models_anywhere_no_row(hermes_home, register_local_engine):
    assert _local_runtime_row(load_picker_context()) is None


def test_row_is_current_for_the_engines_running_endpoint(hermes_home, strata, monkeypatch):
    monkeypatch.setattr(strata, "current_endpoint", lambda: EngineEndpoint("http://127.0.0.1:9/", "k"))
    ctx = load_picker_context().with_overrides(
        current_provider="custom", current_model="strata:q", current_base_url="http://127.0.0.1:9")
    assert _local_runtime_row(ctx)["is_current"] is True
    other = ctx.with_overrides(current_base_url="http://127.0.0.1:10")
    assert _local_runtime_row(other)["is_current"] is False


def test_engine_custom_row_is_dropped_but_foreign_endpoint_kept(hermes_home, strata, monkeypatch):
    monkeypatch.setattr(strata, "current_endpoint", lambda: EngineEndpoint("http://127.0.0.1:9", "k"))
    ctx = load_picker_context().with_overrides(
        current_provider="custom", current_model="strata:q", current_base_url="http://127.0.0.1:9")
    ours = {"slug": "custom", "api_url": "http://127.0.0.1:9/", "models": ["strata:q"]}
    elsewhere = {"slug": "custom", "api_url": "http://10.0.0.5:9", "models": ["strata:q"]}
    wider = {"slug": "custom", "api_url": "http://127.0.0.1:9", "models": ["strata:q", "zzz"]}
    rows, local = inject_local_runtime_row([ours, elsewhere, wider], ctx)
    assert local is not None
    assert [r for r in rows if r["slug"] == "custom"] == [elsewhere, wider]


def test_custom_row_with_unqualified_ids_is_matched_through_the_engine(hermes_home, strata, monkeypatch):
    monkeypatch.setattr(strata, "current_endpoint", lambda: EngineEndpoint("http://127.0.0.1:9", "k"))
    ctx = load_picker_context().with_overrides(
        current_provider="custom", current_model="strata:q", current_base_url="http://127.0.0.1:9")
    probed = {"slug": "custom", "api_url": "http://127.0.0.1:9", "models": ["q"]}
    wider = {"slug": "custom", "api_url": "http://127.0.0.1:9", "models": ["q", "other"]}
    rows, _ = inject_local_runtime_row([probed], ctx)
    assert [r for r in rows if r["slug"] == "custom"] == []
    rows, _ = inject_local_runtime_row([wider], ctx)
    assert [r for r in rows if r["slug"] == "custom"] == [wider]


def test_picker_paint_does_not_poll_the_builtin_engine(hermes_home, strata, monkeypatch):
    llama_reads = []
    monkeypatch.setattr(LlamaCppEngine, "list_models", lambda self: llama_reads.append(1) or [])
    monkeypatch.setattr(LlamaCppEngine, "is_available", lambda self: True)
    _stage(hermes_home, "a")
    assert _local_runtime_row(load_picker_context())["models"] == ["a", "strata:q"]
    assert llama_reads == []


def test_unavailable_engine_models_are_absent(hermes_home, strata, register_local_engine):
    class Down(FakeEngine):
        def availability(self):
            return EngineAvailability(installed=False)

    register_local_engine(Down("down"))
    row = _local_runtime_row(load_picker_context())
    assert row["models"] == ["strata:q"] and list(row["model_engines"]) == ["strata:q"]


def test_validating_a_qualified_id_reads_only_its_own_engine(hermes_home, strata, register_local_engine, monkeypatch):
    other = register_local_engine(FakeEngine("other"))
    other_reads = []
    monkeypatch.setattr(other, "list_models", lambda: other_reads.append(1) or [])
    assert _validate_managed_local(_req("strata:q"))["accepted"] is True
    assert other_reads == []


def test_engine_raising_from_list_models_keeps_the_other_engines(hermes_home, strata, register_local_engine):
    class Broken(FakeEngine):
        def list_models(self):
            raise RuntimeError("boom")

    register_local_engine(Broken("broken"))
    _stage(hermes_home, "a")
    assert _local_runtime_row(load_picker_context())["models"] == ["a", "strata:q"]


def test_engine_raising_from_current_endpoint_does_not_break_the_row(hermes_home, strata, register_local_engine,
                                                                     monkeypatch):
    broken = register_local_engine(FakeEngine("broken"))

    def boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(broken, "current_endpoint", boom)
    monkeypatch.setattr(strata, "current_endpoint", lambda: EngineEndpoint("http://127.0.0.1:9", "k"))
    ctx = load_picker_context().with_overrides(
        current_provider="custom", current_model="strata:q", current_base_url="http://127.0.0.1:9")
    row = _local_runtime_row(ctx)
    assert row["is_current"] is True and "strata:q" in row["models"]
    assert inject_local_runtime_row([], ctx)[1] is not None


def test_engine_raising_from_capabilities_reads_as_unknown(hermes_home, strata, monkeypatch):
    def boom(model_id):
        raise RuntimeError("boom")

    monkeypatch.setattr(strata, "capabilities", boom)
    assert managed_model_supports_vision("strata:q") is None


def test_excluded_llamacpp_hides_the_row(hermes_home, strata):
    ctx = replace(load_picker_context(), excluded_providers=["llamacpp"])
    rows, local = inject_local_runtime_row([], ctx)
    assert local is None and rows == []


def test_validate_accepts_known_engine_model_only(hermes_home, strata):
    assert _validate_managed_local(_req("strata:q"))["accepted"] is True
    assert _validate_managed_local(_req("strata:nope")) is None


def test_validate_engine_ids_are_case_exact(hermes_home, strata):
    assert _validate_managed_local(_req("strata:Q")) is None


def test_validate_staged_stays_case_insensitive(hermes_home, strata):
    _stage(hermes_home, "Qwen3-4B")
    assert _validate_managed_local(_req("qwen3-4b"))["accepted"] is True


def test_vision_follows_the_engines_capabilities(hermes_home, strata, monkeypatch):
    assert managed_model_supports_vision("strata:q") is None  # {} says nothing: unknown, not "no"
    monkeypatch.setattr(strata, "capabilities", lambda model_id: {"vision": model_id == "q"})
    assert managed_model_supports_vision("strata:q") is True
    monkeypatch.setattr(strata, "capabilities", lambda model_id: {"vision": False})
    assert managed_model_supports_vision("strata:q") is False
    monkeypatch.setattr(strata, "capabilities", lambda model_id: {"tools": True})
    assert managed_model_supports_vision("strata:q") is None


@pytest.mark.parametrize("provider", ["custom", "llamacpp"])
def test_image_routing_asks_the_engine_on_the_real_chat_route(hermes_home, strata, monkeypatch, provider):
    """An engine session's runtime is provider ``custom`` at the engine's own URL (not the managed
    llama.cpp endpoint): the engine is still the authority on whether its model sees images."""
    from agent.image_routing import _lookup_supports_vision, decide_image_input_mode

    cfg = {"model": {"provider": "llamacpp", "default": "strata:q", "base_url": "http://127.0.0.1:9"}}
    monkeypatch.setattr(strata, "capabilities", lambda model_id: {"vision": True})
    assert _lookup_supports_vision(provider, "strata:q", cfg) is True
    assert decide_image_input_mode(provider, "strata:q", cfg, requested_provider="llamacpp") == "native"
    monkeypatch.setattr(strata, "capabilities", lambda model_id: {"vision": False})
    assert decide_image_input_mode(provider, "strata:q", cfg, requested_provider="llamacpp") == "text"
