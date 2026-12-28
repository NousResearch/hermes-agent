"""Gemini and Vertex routing depends on the parsed hostname."""

import pytest

from agent.gemini_urls import (
    gemini_accepts_parameters_json_schema,
    is_gemini_openai_compat_base_url,
    is_native_gemini_base_url,
    is_vertex_express_base_url,
    normalize_gemini_base_url,
    uses_vertex_oauth_bearer,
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


_PROJECT_BASE = "https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global"
_REGIONAL_BASE = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/us-central1"


@pytest.mark.parametrize("base", [
    _PROJECT_BASE, f"{_PROJECT_BASE}/publishers/google", f"{_REGIONAL_BASE}/publishers/google"])
def test_credential_not_url_decides_vertex_bearer(base):
    assert uses_vertex_oauth_bearer(base, "ya29.token")
    assert uses_vertex_oauth_bearer(base, "federated-token")  # workload identity tokens have no fixed prefix
    assert not uses_vertex_oauth_bearer(base, "AQ.ExpressKey")
    assert not uses_vertex_oauth_bearer(base, "AIzaExpressKey")


def test_unrecognised_key_is_a_bearer_only_on_a_vertex_project_base():
    assert not uses_vertex_oauth_bearer("https://aiplatform.googleapis.com/v1beta1/publishers/google", "opaque")
    assert not uses_vertex_oauth_bearer("https://generativelanguage.googleapis.com/v1beta", "opaque")
    assert not uses_vertex_oauth_bearer("https://aiplatform.googleapis.com.example/v1beta1/projects/p", "opaque")


@pytest.mark.parametrize(("base", "accepts"), [
    ("https://generativelanguage.googleapis.com/v1beta", True),
    ("https://generativelanguage.googleapis.com/v1", False),
    (f"{_PROJECT_BASE}/publishers/google", True),
    (f"{_REGIONAL_BASE}/publishers/google/", True),
    (f"{_PROJECT_BASE}/publishers/google".replace("v1beta1", "v1"), False),
    (f"{_PROJECT_BASE}/endpoints/openapi", False),
    ("https://proxy.example/v1beta1/publishers/google", False),
])
def test_parameters_json_schema_surfaces(base, accepts):
    assert gemini_accepts_parameters_json_schema(base) is accepts
