"""Parity tests: pin the exact current transport behavior per provider.

These tests document the flag-based contract between run_agent.py and
ChatCompletionsTransport.build_kwargs(). When the next PR wires profiles
to replace flags, every assertion here must still pass — any failure is
a behavioral regression.
"""

import pytest
from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile


@pytest.fixture
def transport():
    return ChatCompletionsTransport()


def _simple_messages():
    return [{"role": "user", "content": "hello"}]


def _max_tokens_fn(n):
    return {"max_completion_tokens": n}


class TestNvidiaParity:
    """NVIDIA NIM: default max_tokens=16384."""


    def test_user_max_tokens_overrides(self, transport):
        from providers import get_provider_profile

        profile = get_provider_profile("nvidia")
        kw = transport.build_kwargs(
            model="nvidia/llama-3.1-nemotron-70b-instruct",
            messages=_simple_messages(),
            tools=None,
            max_tokens=4096,
            max_tokens_param_fn=_max_tokens_fn,
            provider_profile=profile,
        )
        assert kw["max_completion_tokens"] == 4096  # user overrides default

    @pytest.mark.parametrize(
        ("model", "effort", "expected"),
        [
            (
                "z-ai/glm5.1",
                "ultra",
                {
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "clear_thinking": False,
                        "reasoning_effort": "high",
                    },
                },
            ),
            (
                "deepseek-ai/deepseek-v4",
                "xhigh",
                {
                    "chat_template_kwargs": {
                        "thinking": True,
                        "reasoning_effort": "high",
                    },
                },
            ),
            (
                "moonshotai/kimi-k2.5",
                "medium",
                {
                    "chat_template_kwargs": {
                        "thinking": True,
                        "reasoning_effort": "medium",
                    },
                },
            ),
            (
                "qwen/qwen3.5-397b-a17b",
                "minimal",
                {
                    "chat_template_kwargs": {
                        "thinking": True,
                        "reasoning_effort": "low",
                    },
                },
            ),
            (
                "nvidia/nemotron-3-ultra-550b-a55b",
                "high",
                {
                    "chat_template_kwargs": {"enable_thinking": True},
                },
            ),
            (
                "nvidia/nemotron-3-ultra-550b-a55b",
                "medium",
                {
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "medium_effort": True,
                    },
                },
            ),
            (
                "nvidia/nemotron-3-ultra-550b-a55b",
                "low",
                {
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "medium_effort": True,
                    },
                },
            ),
        ],
    )
    def test_reasoning_uses_family_specific_nim_envelope(
        self, transport, model, effort, expected
    ):
        kw = transport.build_kwargs(
            model=model,
            messages=_simple_messages(),
            tools=None,
            provider_profile=get_provider_profile("nvidia"),
            reasoning_config={"enabled": True, "effort": effort},
        )

        assert kw["extra_body"] == expected
        assert "reasoning_effort" not in kw

    def test_nemotron_3_ultra_reasoning_disabled_uses_family_specific_toggle(
        self, transport
    ):
        kw = transport.build_kwargs(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            messages=_simple_messages(),
            tools=None,
            provider_profile=get_provider_profile("nvidia"),
            reasoning_config={"enabled": False, "effort": "none"},
        )

        assert kw["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        assert "reasoning_budget" not in kw["extra_body"]

    def test_nemotron_3_ultra_does_not_enable_reasoning_without_policy(
        self, transport
    ):
        kw = transport.build_kwargs(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            messages=_simple_messages(),
            tools=None,
            provider_profile=get_provider_profile("nvidia"),
            reasoning_config=None,
        )

        assert "extra_body" not in kw

    def test_nim_chat_template_overrides_merge_without_erasing_profile_fields(
        self, transport
    ):
        kw = transport.build_kwargs(
            model="deepseek-ai/deepseek-v4",
            messages=_simple_messages(),
            tools=None,
            provider_profile=get_provider_profile("nvidia"),
            reasoning_config={"enabled": True, "effort": "high"},
            request_overrides={
                "extra_body": {
                    "chat_template_kwargs": {
                        "custom_flag": "keep",
                        "reasoning_effort": "low",
                    }
                }
            },
        )

        assert kw["extra_body"]["chat_template_kwargs"] == {
            "thinking": True,
            "reasoning_effort": "low",
            "custom_flag": "keep",
        }


class TestKimiParity:
    """Kimi: OMIT temperature, max_tokens=32000, thinking + reasoning_effort."""



    def test_thinking_enabled(self, transport):
        # xor contract (fix ce4e74b3): an explicit recognized effort sends
        # reasoning_effort ONLY — never paired with extra_body.thinking.
        kw = transport.build_kwargs(
            model="kimi-k2",
            messages=_simple_messages(),
            tools=None,
            provider_profile=get_provider_profile("kimi-coding"),
            reasoning_config={"enabled": True, "effort": "high"},
        )
        assert kw.get("reasoning_effort") == "high"
        assert "thinking" not in kw.get("extra_body", {})
        assert "reasoning_effort" not in kw.get("extra_body", {})
