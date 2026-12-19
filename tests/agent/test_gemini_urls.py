"""Gemini and Vertex routing depends on the parsed hostname."""

import pytest

from agent.gemini_urls import (
    is_gemini_openai_compat_base_url,
    is_native_gemini_base_url,
    is_vertex_express_base_url,
    normalize_gemini_base_url,
)


@pytest.mark.parametrize(
    ("classify", "host", "path"),
    [
        (is_vertex_express_base_url, "aiplatform.googleapis.com", "/v1beta1"),
        (is_native_gemini_base_url, "generativelanguage.googleapis.com", "/v1beta"),
        (is_gemini_openai_compat_base_url, "generativelanguage.googleapis.com", "/v1beta/openai"),
    ],
)
def test_google_surface_requires_matching_host(classify, host, path):
    assert classify(f"https://{host.upper()}.:443{path}")
    assert classify(f"{host}{path}")
    assert classify(f"//{host}{path}")
    assert not classify(f"https://{host}.example{path}")
    assert not classify(f"https://proxy.example/{host}{path}")
    assert not classify(f"https://{host}@proxy.example{path}")
    assert not classify(f"https://[broken{path}")


def test_regional_vertex_keeps_native_routing_but_not_openapi():
    base = "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1"
    assert is_native_gemini_base_url(base)
    assert normalize_gemini_base_url(base) == f"{base}/publishers/google"
    assert not is_native_gemini_base_url(f"{base}/endpoints/openapi")
    assert not is_vertex_express_base_url("https://us-central1-aiplatform.googleapis.com.example/v1")


@pytest.mark.parametrize(
    "base",
    [
        "https://generativelanguage.googleapis.com/v1beta",
        "https://generativelanguage.googleapis.com/v1alpha",
        "https://proxy.example/gemini/v1beta",
    ],
)
def test_versioned_interactions_endpoint_normalizes_to_api_base(base):
    assert normalize_gemini_base_url(f" {base}/interactions/ ") == base


@pytest.mark.parametrize("path", ["/interactions", "/v1beta/extra"])
def test_other_proxy_base_paths_are_preserved(path):
    base = f"https://proxy.example{path}"
    assert normalize_gemini_base_url(base) == f"{base}/v1beta"
