"""Regression tests for implicit and explicit Vertex auxiliary model routing."""

from unittest.mock import patch

import pytest

from agent.auxiliary_client import resolve_provider_client
from agent.vertex_adapter import build_vertex_base_url


@pytest.mark.parametrize(
    ("requested_model", "expected_model"),
    [
        (None, "google/gemini-3.8-flash"),
        ("google/gemini-4-hydrogen", "google/gemini-4-hydrogen"),
    ],
)
def test_vertex_auxiliary_model_resolution(requested_model, expected_model):
    url = build_vertex_base_url("test-project", "eu")
    with (
        patch("agent.vertex_adapter.has_vertex_credentials", return_value=True),
        patch("agent.vertex_adapter.get_vertex_config", return_value=("fake-token", url)),
        patch("openai.OpenAI") as openai_client,
    ):
        client, model = resolve_provider_client("vertex", model=requested_model)

    assert client is openai_client.return_value
    assert model == expected_model
    openai_client.assert_called_once_with(api_key="fake-token", base_url=url)
