"""``tool_cache_markers`` opt-in: a LiteLLM-named route whose backend accepts part-level
markers on role:tool gets them back; without the declaration the #89886 guard is unchanged."""

import copy
from types import SimpleNamespace

import pytest

from agent.prompt_caching import (
    apply_anthropic_cache_control,
    envelope_tool_part_cache_markers_supported,
)

_URL = "http://localhost:4000"
_MODEL = "vertex_ai/claude-test"
_LITELLM_IDS = ["litellm", "custom:litellm", "custom:my-litellm"]


def _entry(*, capabilities=None, models=None, base_url=_URL, name="litellm"):
    entry = {"name": name, "provider_key": name, "base_url": base_url}
    if capabilities is not None:
        entry["capabilities"] = capabilities
    if models is not None:
        entry["models"] = models
    return entry


def _history():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read two files"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "first output"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_2", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": "second output"},
    ]


def _marked_roles(messages):
    return [
        (index, message["role"]) for index, message in enumerate(messages)
        if "cache_control" in message or (
            isinstance(message.get("content"), list)
            and any(isinstance(part, dict) and "cache_control" in part for part in message["content"])
        )
    ]


def _supported(provider, entries, *, model=_MODEL, base_url=_URL):
    return envelope_tool_part_cache_markers_supported(
        provider, base_url, model=model, custom_providers=entries)


class TestDefaultUnchanged:
    @pytest.mark.parametrize("provider", _LITELLM_IDS)
    def test_litellm_route_without_declaration_stays_unsupported(self, provider):
        assert not _supported(provider, [])
        assert not _supported(provider, [_entry(models={_MODEL: {"prompt_caching": True}})])

    def test_litellm_host_without_declaration_stays_unsupported(self):
        url = "https://litellm.internal.example/v1"
        assert not _supported("custom", [_entry(base_url=url)], base_url=url)

    def test_other_routes_never_consult_the_declaration(self, monkeypatch):
        def unexpected_lookup(**_kwargs):
            pytest.fail("non-LiteLLM route performed the tool_cache_markers lookup")

        monkeypatch.setattr("hermes_cli.config.get_custom_provider_model_capability", unexpected_lookup)
        # An explicit false does not reach routes the guard never covered.
        entries = [_entry(capabilities={"tool_cache_markers": False})]
        assert _supported("custom", entries)
        assert _supported("openrouter", entries, base_url="https://openrouter.ai/api/v1")

    def test_unreadable_config_is_no_opt_in(self, monkeypatch):
        def broken(*_args, **_kwargs):
            raise RuntimeError("config unreadable")

        monkeypatch.setattr("hermes_cli.config.load_config_readonly", broken)
        assert not envelope_tool_part_cache_markers_supported("litellm", _URL, model=_MODEL)

    def test_positional_call_shape_is_kept(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.config.get_compatible_custom_providers", lambda _config=None: [])
        assert not envelope_tool_part_cache_markers_supported("litellm", _URL)
        assert envelope_tool_part_cache_markers_supported("openrouter", "https://openrouter.ai/api/v1")


class TestOptIn:
    @pytest.mark.parametrize("provider", _LITELLM_IDS)
    def test_provider_level_capability_opts_every_model_in(self, provider):
        entries = [_entry(capabilities={"tool_cache_markers": True})]
        assert _supported(provider, entries)
        assert _supported(provider, entries, model="any-other-model")

    def test_litellm_host_route_opts_in_by_url(self):
        url = "https://litellm.internal.example/v1"
        entries = [_entry(capabilities={"tool_cache_markers": True}, base_url=url + "/", name="gw")]
        assert _supported("custom", entries, base_url=url)

    def test_per_model_key_opts_one_model_in(self):
        entries = [_entry(models={_MODEL: {"tool_cache_markers": True}, "other": {}})]
        assert _supported("litellm", entries)
        assert not _supported("litellm", entries, model="other")

    def test_per_model_false_wins_over_provider_level_true(self):
        entries = [_entry(capabilities={"tool_cache_markers": True},
                          models={_MODEL: {"tool_cache_markers": False}})]
        assert not _supported("litellm", entries)
        assert _supported("litellm", entries, model="other")

    def test_flagged_entries_sharing_the_url_must_agree(self):
        opted_in = _entry(capabilities={"tool_cache_markers": True})
        assert _supported("litellm", [opted_in, _entry(name="silent")])
        assert not _supported(
            "litellm", [opted_in, _entry(capabilities={"tool_cache_markers": False}, name="veto")])

    def test_declaration_on_another_url_does_not_apply(self):
        entries = [_entry(capabilities={"tool_cache_markers": True}, base_url="http://other:4000")]
        assert not _supported("litellm", entries)

    def test_non_boolean_values_are_ignored(self):
        entries = [_entry(capabilities={"tool_cache_markers": "true"},
                          models={_MODEL: {"tool_cache_markers": "yes"}})]
        assert not _supported("litellm", entries)

    def test_config_is_read_when_no_entries_are_passed(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
        monkeypatch.setattr(
            "hermes_cli.config.get_compatible_custom_providers",
            lambda _config=None: [_entry(capabilities={"tool_cache_markers": True})])
        assert envelope_tool_part_cache_markers_supported("litellm", _URL, model=_MODEL)


class TestMarkerPlacement:
    def test_opt_in_marks_the_last_tool_result(self):
        entries = [_entry(capabilities={"tool_cache_markers": True})]
        decorated = apply_anthropic_cache_control(
            copy.deepcopy(_history()), cache_ttl="1h", native_anthropic=False,
            tool_part_markers=_supported("custom:litellm", entries))
        last = decorated[-1]
        assert last["role"] == "tool"
        assert last["content"] == [
            {"type": "text", "text": "second output", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
        assert "cache_control" not in last  # part-level only: the envelope layout never marks the message

    def test_default_keeps_tool_results_plain(self):
        history = _history()
        decorated = apply_anthropic_cache_control(
            copy.deepcopy(history), native_anthropic=False,
            tool_part_markers=_supported("custom:litellm", []))
        assert [m for m in decorated if m["role"] == "tool"] == [m for m in history if m["role"] == "tool"]
        assert _marked_roles(decorated) == [(0, "system"), (1, "user")]


class TestCallSites:
    """The decoration sites pass the live model and provider entries to the predicate."""

    def _agent(self, entries):
        return SimpleNamespace(
            _cached_system_prompt="sys", _cached_system_prompt_static=None, ephemeral_system_prompt=None,
            _use_prompt_caching=True, _use_native_cache_layout=False, _cache_ttl="5m",
            provider="litellm", base_url=_URL, model=_MODEL, tools=[], client=None,
            _custom_providers=entries, _direct_native_anthropic_tool_cache_capability=lambda: False,
        )

    def test_main_loop_redecoration_honours_the_opt_in(self):
        from agent.conversation_loop import _redecorate_prompt_cache_for_provider

        opted_in, _, _ = _redecorate_prompt_cache_for_provider(
            self._agent([_entry(models={_MODEL: {"tool_cache_markers": True}})]), _history())
        assert _marked_roles(opted_in)[-1] == (5, "tool")

        default, _, _ = _redecorate_prompt_cache_for_provider(self._agent([]), _history())
        assert all(role != "tool" for _, role in _marked_roles(default))

    def test_destination_planner_honours_the_opt_in(self, monkeypatch):
        from agent.agent_runtime_helpers import plan_cache_sections_for_destination

        destination = dict(provider="custom:litellm", base_url=_URL, api_mode="chat_completions",
                           model=_MODEL, cache_disabled=False, cache_ttl="5m")
        entries: list = []
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
        monkeypatch.setattr("hermes_cli.config.get_compatible_custom_providers", lambda _config=None: entries)

        default, _ = plan_cache_sections_for_destination(_history(), [], **destination)
        assert _marked_roles(default), "LiteLLM Claude route must stay cache-eligible"
        assert all(role != "tool" for _, role in _marked_roles(default))

        entries.append(_entry(models={_MODEL: {"tool_cache_markers": True}}))
        opted_in, _ = plan_cache_sections_for_destination(_history(), [], **destination)
        assert _marked_roles(opted_in)[-1] == (5, "tool")

    def test_moa_decoration_honours_the_opt_in(self, monkeypatch):
        from agent.moa_loop import _maybe_apply_moa_cache_control

        runtime = {"provider": "litellm", "base_url": _URL, "api_mode": "chat_completions",
                   "model": _MODEL, "_cache_disabled": False}
        entries: list = []
        monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
        monkeypatch.setattr("hermes_cli.config.get_compatible_custom_providers", lambda _config=None: entries)

        default = _maybe_apply_moa_cache_control(_history(), runtime)
        assert _marked_roles(default)
        assert all(role != "tool" for _, role in _marked_roles(default))

        entries.append(_entry(models={_MODEL: {"tool_cache_markers": True}}))
        assert _marked_roles(_maybe_apply_moa_cache_control(_history(), runtime))[-1] == (5, "tool")
