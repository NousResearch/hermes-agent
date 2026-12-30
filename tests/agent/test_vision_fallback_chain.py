"""Tests for vision auto-routing consulting auxiliary.vision.fallback_chain and main fallback_providers."""

from unittest.mock import MagicMock, patch

import agent.auxiliary_client as aux


def test_vision_auto_route_consults_task_fallback_chain_when_main_is_text_only():
    fake_vision_client = MagicMock(name="vision_client")
    with (
        patch.object(aux, "_vision_main_provider_client", return_value=(None, None)),
        patch.object(
            aux,
            "_get_auxiliary_task_config",
            return_value={
                "fallback_chain": [
                    {"provider": "custom:text-only", "model": "text-model"},
                    {"provider": "custom:vision-node", "model": "vl-model"},
                ]
            },
        ),
        patch.object(
            aux,
            "_main_model_supports_vision",
            side_effect=lambda provider, model: model == "vl-model",
        ),
        patch.object(aux, "_is_provider_unhealthy", return_value=False),
        patch.object(aux, "_context_too_small", return_value=None),
        patch.object(
            aux,
            "_resolve_fallback_entry",
            return_value=(fake_vision_client, "vl-model"),
        ) as mock_resolve,
    ):
        provider, client, model = aux._vision_auto_route(
            {"provider": "custom:main", "model": "glm-text"},
            resolved_model=None,
            resolved_api_mode=None,
            async_mode=False,
        )

    assert provider == "custom:vision-node"
    assert client is fake_vision_client
    assert model == "vl-model"
    mock_resolve.assert_called_once_with(
        {"provider": "custom:vision-node", "model": "vl-model"},
        is_vision=True,
    )


def test_vision_auto_route_falls_through_to_main_fallback_chain_and_filters_non_vision():
    fake_main_fb_client = MagicMock(name="main_fb_vision_client")
    main_chain = [
        {"provider": "deepseek", "model": "deepseek-chat"},
        {"provider": "custom:text-only", "model": "text-only-model"},
        {"provider": "openai", "model": "gpt-4o"},
    ]
    with (
        patch.object(aux, "_vision_main_provider_client", return_value=(None, None)),
        patch.object(aux, "_try_configured_fallback_chain", return_value=(None, None, "")),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("hermes_cli.fallback_config.get_fallback_chain", return_value=main_chain),
        patch.object(
            aux,
            "_main_model_supports_vision",
            side_effect=lambda provider, model: model == "gpt-4o",
        ),
        patch.object(aux, "_is_provider_unhealthy", return_value=False),
        patch.object(aux, "_context_too_small", return_value=None),
        patch.object(
            aux,
            "_resolve_fallback_entry",
            return_value=(fake_main_fb_client, "gpt-4o"),
        ) as mock_resolve,
    ):
        provider, client, model = aux._vision_auto_route(
            {"provider": "custom:main", "model": "glm-text"},
            resolved_model=None,
            resolved_api_mode=None,
            async_mode=False,
        )

    assert provider == "openai"
    assert client is fake_main_fb_client
    assert model == "gpt-4o"
    mock_resolve.assert_called_once_with(
        {"provider": "openai", "model": "gpt-4o"},
        is_vision=True,
    )
