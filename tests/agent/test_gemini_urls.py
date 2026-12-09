"""Host-identity tests for agent/gemini_urls.py.

The helpers classify Gemini/Vertex base URLs by PARSED hostname, not raw URL
substring, so lookalike hosts (suffix or path matches) must never be treated
as a real Google surface.
"""

from agent.gemini_urls import (
    DEFAULT_GEMINI_BASE_URL,
    VERTEX_EXPRESS_BASE_URL,
    is_gemini_openai_compat_base_url,
    is_gemini_studio_base_url,
    is_native_gemini_base_url,
    is_vertex_express_base_url,
    normalize_gemini_base_url,
)

STUDIO = "https://generativelanguage.googleapis.com/v1beta"


class TestStudioHostIdentity:
    def test_real_host(self):
        assert is_gemini_studio_base_url(STUDIO)
        assert is_gemini_studio_base_url("https://generativelanguage.googleapis.com")

    def test_lookalike_suffix_host_rejected(self):
        assert not is_gemini_studio_base_url("https://generativelanguage.googleapis.com.evil.example/v1beta")

    def test_lookalike_path_host_rejected(self):
        assert not is_gemini_studio_base_url("https://evil.example/generativelanguage.googleapis.com/v1beta")

    def test_credential_bearing_real_host_accepted(self):
        assert is_gemini_studio_base_url("https://user:pass@generativelanguage.googleapis.com/v1beta")

    def test_port_and_trailing_dot_tolerated(self):
        assert is_gemini_studio_base_url("https://generativelanguage.googleapis.com:443/v1beta")
        assert is_gemini_studio_base_url("generativelanguage.googleapis.com./v1beta")

    def test_empty_and_malformed(self):
        assert not is_gemini_studio_base_url("")
        assert not is_gemini_studio_base_url(None)
        assert not is_gemini_studio_base_url("http://[::1")


class TestVertexExpressHostIdentity:
    def test_real_host(self):
        assert is_vertex_express_base_url(VERTEX_EXPRESS_BASE_URL)
        assert is_vertex_express_base_url("https://aiplatform.googleapis.com")

    def test_lookalike_suffix_host_rejected(self):
        assert not is_vertex_express_base_url("https://aiplatform.googleapis.com.evil.example/v1beta1")

    def test_openapi_endpoints_form_is_not_native(self):
        assert not is_vertex_express_base_url("https://aiplatform.googleapis.com/v1beta1/endpoints/openapi")


class TestSurfaceRouting:
    def test_native_requires_real_host(self):
        assert is_native_gemini_base_url(STUDIO)
        assert is_native_gemini_base_url(VERTEX_EXPRESS_BASE_URL)
        assert not is_native_gemini_base_url("https://generativelanguage.googleapis.com.evil.example/v1beta")

    def test_openai_subpath_not_native(self):
        assert not is_native_gemini_base_url("https://generativelanguage.googleapis.com/v1beta/openai")

    def test_openai_compat_requires_real_host_and_subpath(self):
        assert is_gemini_openai_compat_base_url("https://generativelanguage.googleapis.com/v1beta/openai")
        assert not is_gemini_openai_compat_base_url("https://generativelanguage.googleapis.com.evil.example/v1beta/openai")
        assert not is_gemini_openai_compat_base_url(STUDIO)


class TestNormalize:
    def test_default_when_empty(self):
        assert normalize_gemini_base_url("") == DEFAULT_GEMINI_BASE_URL
        assert normalize_gemini_base_url(None) == DEFAULT_GEMINI_BASE_URL

    def test_version_segment_appended(self):
        assert normalize_gemini_base_url("https://generativelanguage.googleapis.com") == STUDIO

    def test_existing_version_kept(self):
        assert normalize_gemini_base_url(STUDIO) == STUDIO

    def test_openai_suffix_stripped(self):
        assert normalize_gemini_base_url("https://generativelanguage.googleapis.com/v1beta/openai") == STUDIO

    def test_vertex_completed_to_publishers_form(self):
        assert normalize_gemini_base_url("https://aiplatform.googleapis.com") == VERTEX_EXPRESS_BASE_URL

    def test_proxy_root_gets_version(self):
        assert normalize_gemini_base_url("http://localhost:4000/gemini") == "http://localhost:4000/gemini/v1beta"
