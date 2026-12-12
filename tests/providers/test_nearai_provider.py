"""NEAR AI Cloud provider profile.

The generic suites in this directory enumerate every registered profile, so the
tests here cover only what is specific to nearai: the alias set, the catalog
wiring, the ``_is_chat_model`` filter that keeps NEAR AI's non-chat products
(image generator, ASR, embedding, reranker, PII filter) out of the
``hermes model`` picker, and the ``fetch_models`` override's endpoint and auth
rules (the same as ``ProviderProfile.fetch_models``, #47009).

Claims about the catalog itself — is the curated list still spelled correctly,
is the aux model multimodal and served by NEAR AI — are checked against
``tests/fixtures/nearai_models_20261208.json``, an unedited copy of the public
``https://cloud-api.near.ai/v1/models`` response taken on 2026-12-08. Everything
here is offline; the catalog fetch is served from a ``127.0.0.1`` server. When
NEAR AI rotates its catalog, refresh the snapshot and the curated ids together.
"""

import importlib
import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from hermes_cli.provider_catalog import provider_catalog_by_slug
from providers import get_provider_profile

_SNAPSHOT = (
    Path(__file__).resolve().parents[1] / "fixtures" / "nearai_models_20261208.json"
)


def _plugin():
    """The bundled plugin module, as provider discovery imported it.

    Discovery loads bundled providers under ``plugins.model_providers.<name>``
    (the on-disk directory is ``model-providers``, so there is no package to
    import it through by path); looking the module up after discovery reuses
    that import instead of executing the file again and re-registering.
    """
    get_provider_profile("nearai")
    return importlib.import_module("plugins.model_providers.nearai")


def _snapshot_items() -> list[dict]:
    return json.loads(_SNAPSHOT.read_text(encoding="utf-8"))["data"]


def _profile():
    return get_provider_profile("nearai")


# ── Registration / wiring ────────────────────────────────────────────────


def test_registered_and_aliases_resolve():
    for alias in ("nearai", "near-ai", "near"):
        assert get_provider_profile(alias).name == "nearai"


def test_base_url_and_env_vars():
    p = _profile()
    assert p.base_url == "https://cloud-api.near.ai/v1"
    assert p.env_vars[0] == "NEAR_AI_API_KEY"
    assert p.get_hostname() == "cloud-api.near.ai"


def test_catalog_splits_base_url_off_the_credential_list():
    """``NEAR_AI_BASE_URL`` must not be prompted for as a credential.

    Guards the deliberate choice to keep the override in ``env_vars``: dropping
    it would silently disable the override, and moving it into
    ``api_key_env_vars`` would ask users for a second "key" they don't have.
    """
    d = provider_catalog_by_slug()["nearai"]
    assert d.label == "NEAR AI"
    assert d.tab == "keys"
    assert d.api_key_env_vars == ("NEAR_AI_API_KEY",)
    assert d.base_url_env_var == "NEAR_AI_BASE_URL"


# ── The non-chat filter ──────────────────────────────────────────────────
#
# Fixtures are trimmed copies of real /v1/models entries, so a catalog shape
# change shows up here rather than as a diffusion model in the picker.


def _entry(mid, inputs=("text",), outputs=("text",), ctx=131072, max_out=None):
    entry = {
        "id": mid,
        "input_modalities": list(inputs),
        "output_modalities": list(outputs),
        "context_length": ctx,
    }
    if max_out is not None:
        entry["max_output_length"] = max_out
    return entry


@pytest.mark.parametrize(
    "entry",
    [
        _entry("google/gemini-3.8-flash", ("text", "image"), ctx=1000000),
        _entry("anthropic/claude-sonnet-5", ("text", "image"), ctx=1000000, max_out=128000),
        # smallest declared output ceiling on a chat model
        _entry("moonshotai/kimi-k2.6", ("text", "image"), ctx=262144, max_out=8192),
        _entry("openai/gpt-oss-120b"),
        _entry("qwen/qwen3-32b", ctx=128000),
    ],
    ids=lambda e: e["id"],
)
def test_chat_models_are_kept(entry):
    assert _plugin()._is_chat_model(entry) is True


@pytest.mark.parametrize(
    "entry",
    [
        # image generator — text in, image out
        _entry("black-forest-labs/FLUX.2-klein-4B", outputs=("image",), ctx=128000),
        # ASR — audio in, no text input
        _entry("openai/whisper-large-v3", ("audio",), ctx=448),
        # embedding — text in, vector out
        _entry("Qwen/Qwen3-Embedding-0.6B", outputs=("embedding",), ctx=32768),
        # PII filter — text/text with a chat-sized window, but a 1024-token ceiling
        _entry("openai/privacy-filter", ctx=128000, max_out=1024),
        # decision classifier — text in, decisions out
        _entry("levanto/sage2", outputs=("decisions",), ctx=32768),
        # reranker — caught by its output ceiling
        _entry("Qwen/Qwen3-Reranker-0.6B", ctx=40960, max_out=1024),
        # reranker without max_output_length — caught by id
        _entry("Qwen/Qwen3-Reranker-0.6B", ctx=40960),
    ],
    ids=lambda e: e["id"],
)
def test_non_chat_models_are_dropped(entry):
    assert _plugin()._is_chat_model(entry) is False


def test_filter_tolerates_missing_metadata():
    """A catalog entry with no modality fields must not crash discovery."""
    assert _plugin()._is_chat_model({"id": "x/y"}) is False


def test_curated_models_lead_the_picker():
    """``fallback_models`` is merged curated-first for nearai, so its order is
    the picker's front page — not a list that only shows up on fetch failure.
    """
    from hermes_cli.models import _LIVE_FIRST_PICKER_PROVIDERS

    assert "nearai" not in _LIVE_FIRST_PICKER_PROVIDERS
    assert _profile().fallback_models[0] == "anthropic/claude-sonnet-5"


# ── Catalog snapshot ─────────────────────────────────────────────────────


def test_curated_ids_exist_in_the_catalog_snapshot():
    """Every curated id must be listed and spelled exactly — ids are
    case-sensitive and a retired one would sit dead at the top of the picker.
    """
    catalog = {m["id"]: m for m in _snapshot_items()}
    curated = _profile().fallback_models
    assert len(set(curated)) == len(curated)
    assert not [m for m in curated if m not in catalog]
    assert not [m for m in curated if not _plugin()._is_chat_model(catalog[m])]
    # The catalog flags retired ids with ``is_ready: false`` (older OpenAI and
    # Anthropic models); none of those may sit on the front page.
    assert not [m for m in curated if catalog[m].get("is_ready") is False]


def test_aux_model_is_multimodal_1m_and_served_by_nearai():
    """``resolve_provider_client`` fills an unset model from ``default_aux_model``
    on the vision path, so a text-only pick ships images to a blind model; and
    compaction sends the whole conversation, so the pick must be one NEAR AI
    serves itself rather than relays to another vendor. Among the entries that
    clear those bars it is the cheapest.
    """
    catalog = {m["id"]: m for m in _snapshot_items()}
    aux = _profile().default_aux_model
    assert aux in catalog, f"{aux} is not in the catalog snapshot"

    def eligible(m):
        return (
            m.get("owned_by") == "nearai"
            and "image" in (m.get("input_modalities") or [])
            and (m.get("context_length") or 0) >= 1_000_000
            and _plugin()._is_chat_model(m)
        )

    assert eligible(catalog[aux])
    cheapest = min(
        (m for m in catalog.values() if eligible(m)),
        key=lambda m: float(m["pricing"]["prompt"]),
    )
    assert float(catalog[aux]["pricing"]["prompt"]) == float(cheapest["pricing"]["prompt"])


def test_filter_on_the_catalog_snapshot_drops_exactly_the_non_chat_products():
    items = _snapshot_items()
    kept = _plugin()._chat_ids(items)
    assert len(items) == 64
    assert len(kept) == 56
    assert sorted({m["id"] for m in items} - set(kept)) == sorted(
        [
            "Qwen/Qwen3-Embedding-0.6B",
            "Qwen/Qwen3-Reranker-0.6B",
            "black-forest-labs/FLUX.2-klein-4B",
            "levanto/sage-2",
            "levanto/sage2",
            "openai/privacy-filter",
            "openai/whisper-large-v3",
            "typesafe/jev-1.13",
        ]
    )


# ── fetch_models: endpoint, auth, fail-soft ──────────────────────────────


class _CatalogHandler(BaseHTTPRequestHandler):
    """Serves the catalog snapshot at ``/v1/models`` and ``/models``."""

    seen: list = []
    extra: list = []

    def do_GET(self):
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        type(self).extra.append(self.headers.get("X-Test-Header"))
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            body = _SNAPSHOT.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


@pytest.fixture
def catalog_server():
    _CatalogHandler.seen = []
    _CatalogHandler.extra = []
    server = HTTPServer(("127.0.0.1", 0), _CatalogHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", _CatalogHandler.seen
    finally:
        server.shutdown()
        server.server_close()


def test_fetch_models_uses_a_custom_base_url_with_bearer(catalog_server):
    """A caller base_url that differs from the profile default (a proxy, or
    ``NEAR_AI_BASE_URL``) is fetched as ``base_url + "/models"`` with the key."""
    base, seen = catalog_server
    result = _plugin().nearai.fetch_models(api_key="test-key", base_url=f"{base}/v1")
    assert seen == [("/v1/models", "Bearer test-key")]
    assert result is not None and len(result) == 56
    assert "black-forest-labs/FLUX.2-klein-4B" not in result
    assert "z-ai/glm-5.3-flash" in result


def test_fetch_models_default_base_url_keeps_the_profile_endpoint(catalog_server):
    """Callers echo the profile default back when nothing is customised;
    that must keep the profile's own catalog endpoint (``models_url`` here)."""
    base, seen = catalog_server
    profile = replace(
        _plugin().nearai,
        base_url="http://127.0.0.1:1/v1",  # inference URL, unreachable
        models_url=f"{base}/v1/models",
    )
    result = profile.fetch_models(base_url="http://127.0.0.1:1/v1/")
    assert seen == [("/v1/models", None)]
    assert result is not None and len(result) == 56


def test_fetch_models_without_base_url_derives_from_profile_base(catalog_server):
    base, seen = catalog_server
    profile = replace(_plugin().nearai, base_url=f"{base}/v1")
    result = profile.fetch_models(api_key="test-key")
    assert seen == [("/v1/models", "Bearer test-key")]
    assert result is not None and len(result) == 56


def test_fetch_models_fails_soft_to_none():
    """None sends the picker to the curated list."""
    assert _plugin().nearai.fetch_models(base_url="http://127.0.0.1:1/v1", timeout=2) is None


def test_fetch_models_forwards_default_headers(catalog_server):
    base, seen = catalog_server
    profile = replace(
        _plugin().nearai, base_url=f"{base}/v1", default_headers={"X-Test-Header": "1"}
    )
    assert profile.fetch_models() is not None
    assert [path for path, _ in seen] == ["/v1/models"]
    assert _CatalogHandler.extra == ["1"]
