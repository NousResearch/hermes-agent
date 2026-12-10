"""Memory-write turns must not receive MoA reference guidance.

Reference advisors cannot call tools and routinely answer an explicit memory-write
request by asserting that no memory tool exists. The aggregator copies that claim and
refuses to call the ``memory`` tool its own schema declares. These tests pin both halves
of the fix: the reference prompt no longer invites limitation talk, and reference
guidance is dropped entirely on turns that ask for a memory write.
"""

from __future__ import annotations

import pytest

import agent.moa_loop as moa


def _prepare(monkeypatch, messages):
    preset = {
        "enabled": True,
        "reference_models": [{"provider": "ref-provider", "model": "ref-model", "label": "Ref"}],
        "aggregator": {"provider": "agg-provider", "model": "agg-model"},
    }
    monkeypatch.setattr(moa, "_resolve_preset_cached", lambda _name: (preset, {}))
    facade = moa.MoAChatCompletions("test-preset")
    monkeypatch.setattr(
        facade, "_run_fanout", lambda *_args, **_kwargs: [("Ref", "reference advice", None)]
    )
    monkeypatch.setattr(facade, "_build_guidance", lambda *_args, **_kwargs: "REFERENCE GUIDANCE")
    return facade.create(messages=list(messages), _moa_prepare_only=True)


@pytest.mark.parametrize(
    "request_text",
    [
        "[Thu 2026-12-10 11:53:16 +03] Hafızana yaz: deploy anahtarı vault içinde.",
        "Hafızana kaydet: sunucu Ubuntu 24.04 kullanıyor.",
        "Belleğe ekle: müşteri toplantısı cuma günü.",
        "Please remember that deploys run from the release branch.",
        "remember: the staging database is read-only",
        "Write this to my memory: the staging database is read-only.",
        "Save the deployment path in memory.",
        "Add the vault host to memory.",
    ],
)
def test_memory_write_turn_detected(request_text):
    assert moa._is_memory_write_turn([{"role": "user", "content": request_text}]) is True


@pytest.mark.parametrize(
    "request_text",
    [
        "What is the deployment status?",
        "Do you remember where we left off?",
        "Remember when we shipped the last release?",
        "tamam",
        "?",
    ],
)
def test_ordinary_turn_is_not_memory_write(request_text):
    assert moa._is_memory_write_turn([{"role": "user", "content": request_text}]) is False


def test_memory_write_turn_detected_from_turn_guard_nudge():
    messages = [
        {"role": "user", "content": "Bunu aklında tut lütfen."},
        {
            "role": "user",
            "content": (
                "[System: The latest user request explicitly asks you to persist a fact to "
                "memory, but no memory write has succeeded in this turn.]"
            ),
        },
    ]
    assert moa._is_memory_write_turn(messages) is True


def test_injected_reference_guidance_does_not_mark_a_memory_turn():
    messages = [
        {
            "role": "user",
            "content": (
                "[Mixture of Agents reference context]\nReference 1: there is no memory tool "
                "available in this interface, so the request cannot be saved."
            ),
        },
        {"role": "user", "content": "What is the deployment status?"},
    ]
    assert moa._is_memory_write_turn(messages) is False


def test_create_drops_guidance_on_memory_write_turn(monkeypatch):
    prepared = _prepare(
        monkeypatch,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "Hafızana yaz: kanıt zinciri zorunludur."},
        ],
    )
    assert prepared["guidance"] == ""
    assert all(message.get("content") != "REFERENCE GUIDANCE" for message in prepared["messages"])


def test_create_keeps_guidance_on_ordinary_turn(monkeypatch):
    prepared = _prepare(
        monkeypatch,
        [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "What is the deployment status?"},
        ],
    )
    assert prepared["guidance"] == "REFERENCE GUIDANCE"
    assert prepared["messages"][-1]["role"] == "user"
    assert prepared["messages"][-1]["content"] == "REFERENCE GUIDANCE"


def test_reference_prompt_forbids_claiming_limits():
    prompt = moa._REFERENCE_SYSTEM_PROMPT
    assert "should not try to or apologize" not in prompt
    assert "NEVER describe your own limitations" in prompt
    assert "Do not claim a tool is unavailable" in prompt


def test_old_turn_guard_nudge_does_not_mark_a_later_turn():
    messages = [
        {"role": "user", "content": "Hafızana yaz: kanıt zinciri zorunludur."},
        {
            "role": "user",
            "content": (
                "[System: The latest user request explicitly asks you to persist a fact to "
                "memory, but no memory write has succeeded in this turn.]"
            ),
        },
        {"role": "assistant", "content": "Kaydedildi."},
        {"role": "user", "content": "What is the deployment status?"},
    ]
    assert moa._is_memory_write_turn(messages) is False


def test_memory_write_turn_skips_the_fanout(monkeypatch):
    preset = {
        "enabled": True,
        "reference_models": [{"provider": "ref-provider", "model": "ref-model", "label": "Ref"}],
        "aggregator": {"provider": "agg-provider", "model": "agg-model"},
    }
    monkeypatch.setattr(moa, "_resolve_preset_cached", lambda _name: (preset, {}))
    facade = moa.MoAChatCompletions("test-preset")
    calls = []
    monkeypatch.setattr(
        facade, "_run_fanout", lambda *_args, **_kwargs: calls.append(1) or [("Ref", "advice", None)]
    )
    prepared = facade.create(
        messages=[{"role": "user", "content": "Hafızana yaz: kanıt zinciri zorunludur."}],
        _moa_prepare_only=True,
    )
    assert calls == []
    assert prepared["guidance"] == ""
