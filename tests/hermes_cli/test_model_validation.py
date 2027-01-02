"""Tests for provider-aware `/model` validation in hermes_cli.models."""

import base64
import json
import uuid

import pytest
from unittest.mock import MagicMock, patch

from hermes_cli.models import azure_foundry_model_api_mode, cached_provider_model_ids, curated_models_for_provider, fetch_api_models, opencode_model_api_mode, parse_model_input, probe_api_models, provider_model_ids
from hermes_cli.models_local import fetch_lmstudio_models
from hermes_cli.models_validate import validate_requested_model


# -- helpers -----------------------------------------------------------------

FAKE_API_MODELS = [
    "anthropic/claude-opus-4.6",
    "anthropic/claude-sonnet-4.5",
    "openai/gpt-5.4-pro",
    "openai/gpt-5.4",
    "google/gemini-3-pro-preview",
]


def _validate(model, provider="openrouter", api_models=FAKE_API_MODELS, **kw):
    """Shortcut: call validate_requested_model with mocked API."""
    probe_payload = {
        "models": api_models,
        "probed_url": "http://localhost:11434/v1/models",
        "resolved_base_url": kw.get("base_url", "") or "http://localhost:11434/v1",
        "suggested_base_url": None,
        "used_fallback": False,
    }
    with patch("hermes_cli.models.fetch_api_models", return_value=api_models), \
         patch("hermes_cli.models.probe_api_models", return_value=probe_payload):
        return validate_requested_model(model, provider, **kw)


# -- parse_model_input -------------------------------------------------------

class TestParseModelInput:
    def test_plain_model_keeps_current_provider(self):
        provider, model = parse_model_input("anthropic/claude-sonnet-4.5", "openrouter")
        assert provider == "openrouter"
        assert model == "anthropic/claude-sonnet-4.5"


# -- curated_models_for_provider ---------------------------------------------

class TestCuratedModelsForProvider:

    def test_live_catalog_projected_to_tuples_else_static_fallback(self):
        with patch("hermes_cli.models.provider_model_ids", return_value=["m-live"]):
            assert curated_models_for_provider("nous") == [("m-live", "")]
        with patch("hermes_cli.models.provider_model_ids", return_value=[]), patch.dict(
            "hermes_cli.models._PROVIDER_MODELS", {"nous": ["m-static"]}
        ):
            assert curated_models_for_provider("nous") == [("m-static", "")]

    def test_stepfun_merges_live_and_static(self):
        """StepFun Step Plan API returns a subset; curated list merges with static."""
        with patch(
            "hermes_cli.auth.resolve_api_key_provider_credentials",
            return_value={"api_key": "***", "base_url": "https://api.stepfun.ai/step_plan/v1"},
        ), patch(
            "hermes_cli.models.fetch_api_models",
            return_value=["step-3.5-flash", "step-3.5-flash-2603"],
        ):
            models = curated_models_for_provider("stepfun")
        model_ids = [m[0] for m in models]
        # Live models appear first, static-only models appended
        assert model_ids[0] == "step-3.5-flash"
        assert "step-3.7-flash" in model_ids
        # No duplicates
        assert len(model_ids) == len(set(model_ids))


# -- provider_model_ids ------------------------------------------------------

class TestProviderModelIds:


    def test_anthropic_provider_uses_configured_base_url_for_live_catalog(self):
        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return b'{"data": [{"id": "enterprise-claude"}]}'

        with patch(
            "hermes_cli.config.load_config",
            return_value={
                "model": {
                    "provider": "anthropic",
                    "base_url": "http://localhost:6655/anthropic/v1",
                    "api_key": "proxy-key",
                }
            },
        ), patch(
            "hermes_cli.models._urlopen_model_catalog_request",
            return_value=_Resp(),
        ) as mock_urlopen:
            assert provider_model_ids("anthropic") == ["enterprise-claude"]

        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "http://localhost:6655/anthropic/v1/models?limit=1000"
        assert req.get_header("X-api-key") == "proxy-key"

    def test_custom_provider_passes_anthropic_mode_for_versioned_proxy_catalog(self):
        with patch(
            "hermes_cli.config.load_config",
            return_value={
                "model": {
                    "provider": "custom",
                    "base_url": "http://localhost:6655/anthropic/v1",
                    "api_key": "proxy-key",
                }
            },
        ), patch(
            "hermes_cli.models.fetch_api_models",
            return_value=["enterprise-claude"],
        ) as mock_fetch:
            assert provider_model_ids("custom") == ["enterprise-claude"]

        mock_fetch.assert_called_once_with(
            "proxy-key",
            "http://localhost:6655/anthropic/v1",
            api_mode="anthropic_messages",
        )


# -- fetch_api_models --------------------------------------------------------

class TestFetchApiModels:
    def test_returns_none_when_no_base_url(self):
        assert fetch_api_models("key", None) is None


    def test_probe_api_models_tries_v1_fallback(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        calls = []

        class Catalog(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append(self.path)
                if self.path == "/v1/models":
                    body = b'{"data": [{"id": "local-model"}]}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

            def log_message(self, format, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Catalog) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                probe = probe_api_models("key", base)
            finally:
                server.shutdown()
                worker.join()

        assert calls == ["/models", "/v1/models"]
        assert probe["models"] == ["local-model"]
        assert probe["resolved_base_url"] == base + "/v1"
        assert probe["used_fallback"] is True

    # -- anthropic_messages Bearer retry (openmodel.ai takes x-api-key on /messages, bearer on /models)

    def _probe_with(self, monkeypatch, handler, **kw):
        import hermes_cli.models as mod

        # Unique host per call: the timeout case writes the 60s negative cache entry.
        host = f"gw-{uuid.uuid4().hex[:8]}.invalid"
        monkeypatch.setattr(mod, "_urlopen_model_catalog_request", handler)
        return mod.probe_api_models("key", f"https://{host}/v1", api_mode="anthropic_messages", **kw)

    def test_probe_api_models_retries_with_bearer_after_http_401_in_anthropic_mode(self, monkeypatch):
        import io
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.get_header("Authorization"))
            if req.get_header("Authorization") == "Bearer key":
                return io.BytesIO(b'{"data": [{"id": "claude-fable-5"}]}')
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] == ["claude-fable-5"]
        assert seen[:2] == [None, None] and seen[2] == "Bearer key"

    def test_probe_api_models_stops_after_one_bearer_pass_when_both_uris_401(self, monkeypatch):
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.full_url)
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] is None
        assert len(seen) == 4, seen  # 2 URL candidates x (native pass + one bearer pass)

    def test_probe_api_models_stops_after_one_bearer_pass_when_both_uris_403(self, monkeypatch):
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.full_url)
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] is None
        assert len(seen) == 4, seen

    def test_probe_api_models_no_bearer_retry_when_401_then_timeout(self, monkeypatch):
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.get_header("Authorization"))
            if len(seen) == 1:
                raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)
            raise TimeoutError()

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] is None
        assert seen == [None, None]  # no bearer pass after the timeout

    def test_probe_api_models_does_not_retry_on_http_500_in_anthropic_mode(self, monkeypatch):
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.get_header("Authorization"))
            raise urllib.error.HTTPError(req.full_url, 500, "Server Error", {}, None)

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] is None
        assert seen == [None, None]

    def test_probe_api_models_does_not_retry_on_timeout_in_anthropic_mode(self, monkeypatch):
        seen = []

        def handler(req, **kw):
            seen.append(req.get_header("Authorization"))
            raise TimeoutError()

        probe = self._probe_with(monkeypatch, handler)
        assert probe["models"] is None
        assert seen == [None]  # timeout breaks the URL sweep, one call only

    def test_probe_api_models_keeps_custom_authorization_in_anthropic_mode(self, monkeypatch):
        import urllib.error

        seen = []

        def handler(req, **kw):
            seen.append(req.get_header("Authorization"))
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

        probe = self._probe_with(monkeypatch, handler, request_headers={"Authorization": "Custom abc"})
        assert probe["models"] is None
        assert seen == ["Custom abc", "Custom abc"]  # no bearer retry overriding provider auth


class TestModelApiModeNormalization:

    @pytest.mark.parametrize("provider, model, mode", [
        # One row per family prefix the relay serves on a non-default wire, plus the default.
        ("opencode-go", "gpt-5.6-luna", "codex_responses"),
        ("opencode-go", "grok-4.5", "codex_responses"),
        ("opencode-go", "muse-spark-1.2", "codex_responses"),  # chat/completions returns HTTP 503
        ("opencode-go", "claude-haiku-5-5", "anthropic_messages"),  # chat/completions 400s (#134844)
        ("opencode-go", "minimax-m2.5", "anthropic_messages"),
        ("opencode-go", "qwen3.7-max", "anthropic_messages"),
        ("opencode-go", "union-alpha", "anthropic_messages"),
        ("opencode-go", "glm-5.2", "chat_completions"),
        ("opencode-zen", "gpt-5", "codex_responses"),
        ("opencode-zen", "grok-4.5", "codex_responses"),
        ("opencode-zen", "muse-spark-1.2", "codex_responses"),
        ("opencode-zen", "claude-3-5-sonnet", "anthropic_messages"),
        ("opencode-zen", "opencode-zen/union-alpha", "anthropic_messages"),  # own prefix stripped first
        ("opencode-zen", "x-preview-f-free", "chat_completions"),
        # Custom providers named after a family follow it, case-insensitively (#85589).
        ("OpenCode-Go-Bridge", "opencode-go-bridge/grok-4.5", "codex_responses"),
        ("opencode-go-bridge", "minimax-m2.5", "anthropic_messages"),
        ("opencode-zen-custom", "claude-3-5-sonnet", "anthropic_messages"),
    ])
    def test_opencode_api_mode_follows_the_model_family(self, provider, model, mode):
        assert opencode_model_api_mode(provider, model) == mode


class TestNormalizeOpencodeBaseUrl:
    """Symmetric /v1 normalization for OpenCode Zen / Go base URLs.

    Regression for the 'only minimax works on opencode-go' bug: switching into
    an anthropic-routed model strips /v1 from the base URL and that stripped
    URL gets persisted to model.base_url; every later chat_completions model
    (glm, deepseek, kimi) then POSTed to https://opencode.ai/zen/go/chat/completions
    — a 404 (the marketing site).  The normalizer must heal a stripped URL.
    """

    def test_strips_v1_for_anthropic_messages(self):
        from hermes_cli.models import normalize_opencode_base_url
        assert normalize_opencode_base_url(
            "opencode-go", "anthropic_messages", "https://opencode.ai/zen/go/v1"
        ) == "https://opencode.ai/zen/go"
        assert normalize_opencode_base_url(
            "opencode-zen", "anthropic_messages", "https://opencode.ai/zen/v1/"
        ) == "https://opencode.ai/zen"


    def test_non_opencode_provider_untouched(self):
        from hermes_cli.models import normalize_opencode_base_url
        assert normalize_opencode_base_url(
            "openrouter", "chat_completions", "https://openrouter.ai/api"
        ) == "https://openrouter.ai/api"


class TestNormalizeOpencodeBaseUrlFamilyPath:
    """A carried-over base_url is healed on the FAMILY path segment (``/zen`` vs ``/zen/go``), not
    just ``/v1`` (#112600): ``model.base_url`` pinned to the Zen relay survived a switch to
    ``opencode-go`` and every request 401'd ("Model mimo-v2.5 is not supported")."""

    @pytest.mark.parametrize("provider, api_mode, url, expected", [
        ("opencode-go", "chat_completions", "https://opencode.ai/zen/v1", "https://opencode.ai/zen/go/v1"),
        ("opencode-zen", "chat_completions", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/v1"),
        # Family healed first, then the /v1 strip for the Anthropic SDK — both apply.
        ("opencode-go", "anthropic_messages", "https://opencode.ai/zen/v1", "https://opencode.ai/zen/go"),
        ("opencode-zen", "anthropic_messages", "https://opencode.ai/zen/go", "https://opencode.ai/zen"),
        # A self-hosted OPENCODE_*_BASE_URL proxy has no family path to rewrite.
        ("opencode-go", "chat_completions", "https://gateway.internal.example/zen/v1", "https://gateway.internal.example/zen/v1"),
        # Non-/zen paths on the real host keep the pre-existing /v1 behaviour.
        ("opencode-go", "chat_completions", "https://opencode.ai/api", "https://opencode.ai/api/v1"),
        # A custom provider merely NAMED after a family declared its relay explicitly: no family
        # heal, but still the family's /v1 handling.
        ("opencode-zen-bridge", "chat_completions", "https://opencode.ai/zen/go/v1", "https://opencode.ai/zen/go/v1"),
        ("opencode-go-bridge", "chat_completions", "https://opencode.ai/zen/go", "https://opencode.ai/zen/go/v1"),
        # The host check is on the hostname, so a port does not defeat the heal; query survives.
        ("opencode-go", "chat_completions", "https://opencode.ai:443/zen/v1", "https://opencode.ai:443/zen/go/v1"),
        ("opencode-go", "anthropic_messages", "https://opencode.ai/zen/v1?x=1", "https://opencode.ai/zen/go?x=1"),
    ])
    def test_family_path_follows_the_resolved_provider(self, provider, api_mode, url, expected):
        from hermes_cli.models import normalize_opencode_base_url
        assert normalize_opencode_base_url(provider, api_mode, url) == expected


class TestAzureFoundryModelApiMode:
    """Azure Foundry deploys GPT-5.x / codex / o-series as Responses-API-only.

    Azure returns ``400 "The requested operation is unsupported."`` when
    /chat/completions is called against these deployments.  Verified in the
    wild by a user debug bundle on 2026-04-26: gpt-5.3-codex failed with
    that exact payload while gpt-4o-pure worked on the same endpoint.
    """

    @pytest.mark.parametrize("model, mode", [
        ("gpt-5.3-codex", "codex_responses"),
        ("gpt-5-mini", "codex_responses"),  # the mini exception is Copilot-specific
        ("codex-mini", "codex_responses"),
        ("gpt-4o-pure", None),
        ("gpt-3.5-turbo", None),
    ])
    def test_only_responses_only_families_are_routed_to_responses(self, model, mode):
        assert azure_foundry_model_api_mode(model) == mode


# -- validate — format checks -----------------------------------------------

class TestValidateFormatChecks:
    def test_empty_model_rejected(self):
        result = _validate("")
        assert result["accepted"] is False
        assert "empty" in result["message"]


    def test_no_slash_model_still_probes_api(self):
        result = _validate("gpt-5.4", api_models=["gpt-5.4", "gpt-5.4-pro"])
        assert result["accepted"] is True
        assert result["persist"] is True

    def test_no_slash_model_rejected_if_not_in_api(self):
        result = _validate("gpt-5.4", api_models=["openai/gpt-5.4"])
        assert result["accepted"] is False
        assert result["persist"] is False
        assert "not found" in result["message"]


# -- validate — API found ----------------------------------------------------


# -- validate — a name Hermes already holds, while the live list lacks it -----

def test_a_name_the_picker_saved_is_known_for_that_key_only(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-mine")
    with patch("hermes_cli.models.provider_model_ids", return_value=["new-model"]):
        cached_provider_model_ids("deepseek")

    def known(key):
        return _validate("new-model", "deepseek", ["other"], api_key=key, base_url="https://api.deepseek.com/v1")["recognized"]

    assert known("sk-mine")
    assert not known("sk-someone-else")


@pytest.mark.parametrize("org_has_policy", [False, True])
def test_the_users_config_does_not_outrank_an_org_model_policy(org_has_policy):
    claims = base64.urlsafe_b64encode(json.dumps({"policy_present": org_has_policy}).encode()).decode().rstrip("=")
    with patch("hermes_cli.models.fetch_nous_recommended_models", return_value={}):
        verdict = _validate("vendor/mine", "nous", ["other"], declared=True,
                            api_key=f"e30.{claims}.sig", base_url="https://inference-api.nousresearch.com/v1")
    assert verdict["accepted"] is not org_has_policy


# -- validate — API not found ------------------------------------------------

class TestValidateApiNotFound:

    def test_not_listed_rejects_with_suggestions(self):
        """A near-miss on an aggregator listing is rejected with the listed sibling offered, never
        silently swapped in (the user asked for 4.5, not 4.6)."""
        result = _validate("anthropic/claude-opus-4.5")
        assert result["accepted"] is False
        assert "anthropic/claude-opus-4.6" in result["message"]


# -- validate — API unreachable — soft-accept via catalog or warning --------

class TestValidateApiFallback:
    """When /models is unreachable, the validator must accept the model (with
    a warning) rather than reject it outright — otherwise provider switches
    fail in the gateway for any provider whose /models endpoint is down or
    doesn't exist (e.g. opencode-go returns 404 HTML).

    Two paths:
      1. Provider has a curated catalog (``_PROVIDER_MODELS`` / live fetch):
         validate against it (recognized=True for known models,
         recognized=False with 'Note:' for unknown).
      2. Provider has no catalog: accept with a generic 'Note:' warning.

    In both cases ``accepted`` and ``persist`` must be True so the gateway can
    write the ``_session_model_overrides`` entry.
    """


    def test_fetch_lmstudio_models_filters_embedding_type(self):
        mock_resp = MagicMock()
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        mock_resp.read.return_value = (
            b'{"models":['
            b'{"key":"publisher/chat-model","id":"publisher/chat-model","type":"llm"},'
            b'{"key":"publisher/embed-model","id":"publisher/embed-model","type":"embedding"}'
            b']}'
        )

        with patch("hermes_cli.models._urlopen_model_catalog_request", return_value=mock_resp):
            models = fetch_lmstudio_models(base_url="http://localhost:1234/v1")

        assert models == ["publisher/chat-model"]


    def test_validate_lmstudio_distinguishes_auth_failure(self):
        import urllib.error

        http_error = urllib.error.HTTPError(
            url="http://localhost:1234/api/v1/models",
            code=401,
            msg="Unauthorized",
            hdrs=None,
            fp=None,
        )

        with patch("hermes_cli.models._urlopen_model_catalog_request", side_effect=http_error):
            result = validate_requested_model(
                "publisher/chat-model",
                "lmstudio",
                base_url="http://localhost:1234/v1",
            )

        assert result["accepted"] is False
        assert "401" in result["message"]
        assert "LM_API_KEY" in result["message"]


# -- validate — the requested id is never rewritten -----------------------------

class TestRequestedIdIsNeverRewritten:
    """A selected id that is merely CLOSE to a catalog entry is the user's choice (a newer release,
    a dated snapshot, a qualifier), never a typo to "fix": the verdict may warn or reject, but no
    branch may return a different model under the user's label."""

    @pytest.mark.parametrize("requested, listing", [
        ("deepseek-v4.1-flash", ["deepseek-v4-flash-0731", "deepseek-v4-flash"]),   # custom endpoint (#mao)
        ("gemini-3.8-flash", ["gemini-3.6-flash", "gemini-3.6-pro"]),               # version bump (#101975)
        ("gpt5.3-codex", ["gpt-5.4", "gpt-5.3-codex"]),                             # genuine typo
    ])
    def test_live_listing_near_miss_keeps_requested_id(self, requested, listing):
        for provider, base_url in (("custom:hyper", "http://127.0.0.1:1/v1"), ("openrouter", None)):
            result = _validate(requested, provider, api_models=listing, base_url=base_url)
            assert result["recognized"] is False
            assert "Similar models" in (result["message"] or "") or listing[-1] in (result["message"] or "")

    def test_static_catalog_near_miss_keeps_requested_id(self):
        codex_models = ["gpt-5.4-mini", "gpt-5.4", "gpt-5.3-codex"]
        with patch("hermes_cli.models.provider_model_ids", return_value=codex_models):
            result = validate_requested_model("gpt5.3-codex", "openai-codex")
        assert result["recognized"] is False
        assert "gpt-5.3-codex" in result["message"]  # offered as a suggestion, not applied


class TestValidateCodex900kVariants:
    """`-900k` is a Hermes picker convention: valid variants come from the
    catalog; ineligible aliases are hard-rejected BEFORE the hidden-slug
    soft-accept (#92797 review)."""

    _CATALOG = ["gpt-5.6-sol", "gpt-5.6-sol-900k", "gpt-5.5", "gpt-5.4-mini"]

    def test_catalog_listed_variant_accepted(self):
        with patch("hermes_cli.models.provider_model_ids", return_value=self._CATALOG):
            result = validate_requested_model("gpt-5.6-sol-900k", "openai-codex")
        assert result["accepted"] is True
        assert result["recognized"] is True

    @pytest.mark.parametrize("alias", ["gpt-5.5-900k", "gpt-5.4-mini-900k", "gpt-5.6-sol-pro-900k"])
    def test_ineligible_900k_alias_rejected_not_soft_accepted(self, alias):
        with patch("hermes_cli.models.provider_model_ids", return_value=self._CATALOG):
            result = validate_requested_model(alias, "openai-codex")
        assert result["accepted"] is False
        assert result["persist"] is False
        assert "272K" in result["message"]

    def test_valid_variant_missing_from_catalog_still_accepted(self):
        """A verified variant not yet in the (possibly stale) catalog is
        accepted via the eligibility predicate, not the soft-accept."""
        with patch("hermes_cli.models.provider_model_ids", return_value=["gpt-5.6-sol"]):
            result = validate_requested_model("gpt-5.6-sol-900k", "openai-codex")
        assert result["accepted"] is True


# -- probe_api_models — Cloudflare UA mitigation --------------------------------

class TestProbeApiModelsUserAgent:
    """Probing custom /v1/models must send a Hermes User-Agent.

    Some custom Claude proxies (e.g. ``packyapi.com``) sit behind Cloudflare with
    Browser Integrity Check enabled. The default ``Python-urllib/3.x`` signature
    is rejected with HTTP 403 ``error code: 1010``, which ``probe_api_models``
    swallowed into ``{"models": None}``, surfacing to users as a misleading
    "Could not reach the ... API to validate ..." error — even though the
    endpoint is reachable and the listing exists.
    """

    def _make_mock_response(self, body: bytes):
        from unittest.mock import MagicMock
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.read = MagicMock(return_value=body)
        return mock_resp

    def test_probe_sends_hermes_user_agent(self):
        from unittest.mock import patch

        body = b'{"data":[{"id":"claude-opus-4.7"}]}'
        with patch(
            "hermes_cli.models._urlopen_model_catalog_request",
            return_value=self._make_mock_response(body),
        ) as mock_urlopen:
            result = probe_api_models("sk-test", "https://example.com/v1")

        assert result["models"] == ["claude-opus-4.7"]
        # The urlopen call receives a Request object as its first positional arg
        req = mock_urlopen.call_args[0][0]
        ua = req.get_header("User-agent")  # urllib title-cases header names
        assert ua, "probe_api_models must send a User-Agent header"
        assert ua.startswith("hermes-cli/"), (
            f"User-Agent must advertise hermes-cli, got {ua!r}"
        )
        # Must not fall back to urllib's default — that's what Cloudflare 1010 blocks.
        assert not ua.startswith("Python-urllib")

# -- validate — OpenRouter routing-variant suffixes (:nitro / :floor / ...) ----

class TestValidateOpenRouterVariantSuffixes:
    """OpenRouter's `:nitro`, `:floor`, `:exacto`, `:online` are request-time
    routing modifiers, not catalog models — /models lists only the base id.
    Validation must accept `base:variant` when `base` is listed, preserve the
    suffixed id (no auto-correct stripping the routing opt-in), and still
    reject variants on unknown bases and unknown suffixes."""

    _LISTING = [
        "~x-ai/grok-latest",
        "x-ai/grok-4.6",
        "deepseek/deepseek-v4-flash",
        "thinkingmachines/inkling:free",
    ]

    def _validate(self, model):
        return _validate(model, "openrouter", api_models=self._LISTING)

    @pytest.mark.parametrize("suffix", ["nitro", "floor", "exacto", "online"])
    def test_variant_on_listed_base_accepted_unmodified(self, suffix):
        result = self._validate(f"~x-ai/grok-latest:{suffix}")
        assert result["accepted"] is True
        assert result["recognized"] is True
        assert result["message"] is None


    def test_variant_on_unknown_base_rejected(self):
        result = self._validate("x-ai/notreal-model:nitro")
        assert result["accepted"] is False

    def test_unknown_suffix_keeps_old_behavior(self):
        result = self._validate("x-ai/grok-4.6:bogus")
        assert result["accepted"] is False

    def test_free_sku_still_direct_matched(self):
        """`:free` SKUs ARE catalog entries; direct membership handles them."""
        result = self._validate("thinkingmachines/inkling:free")
        assert result["accepted"] is True

    def test_variant_uppercase_suffix_accepted(self):
        result = self._validate("x-ai/grok-4.6:NITRO")
        assert result["accepted"] is True


    def test_static_catalog_fallback_accepts_variant(self):
        """Gateway path: /models unreachable → static catalog validates the
        base id and preserves the suffix."""
        with patch("hermes_cli.models.fetch_api_models", return_value=None), \
             patch(
                 "hermes_cli.models.provider_model_ids",
                 return_value=["x-ai/grok-4.6", "anthropic/claude-opus-4.6"],
             ):
            result = validate_requested_model(
                "x-ai/grok-4.6:floor",
                "openrouter",
                base_url="https://openrouter.ai/api/v1",
            )
        assert result["accepted"] is True
        assert result["recognized"] is True


class TestValidateRequestedModelNousPortalRecommendations:
    """Regression tests for issue #71312: the Nous Telegram picker (and any
    other messaging-platform /model validation, since they all share
    validate_requested_model()) rejected models that are live Nous Portal
    recommendations (/api/nous/recommended-models) but not yet in the
    hardcoded curated catalog -- even though `hermes chat` already accepts
    these via union_with_portal_free/paid_recommendations() at model-list
    build time. The per-message validation path now checks the same Portal
    feed as a fallback tier before rejecting, so Telegram/CLI agree.
    """

    PORTAL_PAYLOAD = {
        "freeRecommendedModels": [
            {"modelName": "inclusionai/ling-3.0-flash:free"},
        ],
        "paidRecommendedModels": [
            {"modelName": "inclusionai/ling-3.0-pro"},
        ],
    }

    def _validate_nous(self, model, api_models=None, portal_payload=None, portal_raises=False):
        api_models = api_models if api_models is not None else ["inclusionai/ling-2.6-flash"]
        probe_payload = {
            "models": api_models,
            "probed_url": "https://portal.nousresearch.com/v1/models",
            "resolved_base_url": "https://portal.nousresearch.com/v1",
            "suggested_base_url": None,
            "used_fallback": False,
        }

        def _fetch_portal(*a, **kw):
            if portal_raises:
                raise RuntimeError("portal unreachable")
            return portal_payload if portal_payload is not None else self.PORTAL_PAYLOAD

        with patch("hermes_cli.models.fetch_api_models", return_value=api_models), \
             patch("hermes_cli.models.probe_api_models", return_value=probe_payload), \
             patch("hermes_cli.models.fetch_nous_recommended_models", side_effect=_fetch_portal), \
             patch("hermes_cli.models._resolve_nous_portal_url", return_value="https://portal.nousresearch.com"), \
             patch("hermes_cli.models._model_in_provider_catalog", return_value=False):
            return validate_requested_model(model, "nous")

    def test_free_portal_recommendation_accepted(self):
        """The exact scenario from #71312: a free-tier Portal recommendation
        missing from the curated catalog and the live /v1/models listing
        must be accepted, not rejected."""
        result = self._validate_nous("inclusionai/ling-3.0-flash:free")
        assert result["accepted"] is True
        assert result["persist"] is True
        assert "Portal recommendation" in (result["message"] or "")

    def test_paid_portal_recommendation_accepted(self):
        result = self._validate_nous("inclusionai/ling-3.0-pro")
        assert result["accepted"] is True

    def test_model_absent_from_portal_and_catalog_still_rejected(self):
        """A model that's genuinely nowhere (not live, not curated, not a
        Portal recommendation) must still be rejected -- this fallback
        tier must not make validation permissive for everything."""
        result = self._validate_nous("totally-made-up-model-xyz")
        assert result["accepted"] is False
        assert result["recognized"] is False

    def test_portal_fetch_failure_falls_through_to_rejection_not_crash(self):
        """A network/parse failure fetching the Portal feed must not crash
        validation -- it degrades to the existing rejection path."""
        result = self._validate_nous(
            "inclusionai/ling-3.0-flash:free", portal_raises=True
        )
        assert result["accepted"] is False  # fails closed, doesn't crash

    def test_non_string_model_name_entries_ignored(self):
        """Malformed Portal entries (non-string / empty modelName) must be
        skipped via _extract_model_name -- never stringified into garbage
        matches (e.g. an int modelName 5 must not accept a model named "5")."""
        payload = {
            "freeRecommendedModels": [
                {"modelName": 5},
                {"modelName": ""},
                {"modelName": None},
                "not-a-dict",
                {"modelName": "inclusionai/ling-3.0-flash:free"},
            ],
            "paidRecommendedModels": [],
        }
        assert self._validate_nous("5", portal_payload=payload)["accepted"] is False
        result = self._validate_nous(
            "inclusionai/ling-3.0-flash:free", portal_payload=payload
        )
        assert result["accepted"] is True

    def test_non_nous_provider_does_not_consult_portal_feed(self):
        """This fallback tier is Nous-specific; a non-Nous provider must
        not have its rejection changed by (or trigger a call to) the Nous
        Portal feed."""
        probe_payload = {
            "models": ["some/other-model"],
            "probed_url": "https://api.example.com/v1/models",
            "resolved_base_url": "https://api.example.com/v1",
            "suggested_base_url": None,
            "used_fallback": False,
        }
        # The OpenRouter picker catalog is pinned too: left live, the verdict followed whatever
        # openrouter.ai listed that day (and the in-tree fallback lists this model, so offline
        # it was accepted).
        with patch("hermes_cli.models.provider_model_ids", return_value=["some/other-model"]), \
             patch("hermes_cli.models.fetch_api_models", return_value=["some/other-model"]), \
             patch("hermes_cli.models.probe_api_models", return_value=probe_payload), \
             patch("hermes_cli.models.fetch_nous_recommended_models") as mock_portal, \
             patch("hermes_cli.models._model_in_provider_catalog", return_value=False):
            result = validate_requested_model("inclusionai/ling-3.0-flash:free", "openrouter")
        mock_portal.assert_not_called()
        assert result["accepted"] is False


# -- validate — custom endpoint fallback when /models is unreachable (#12220) --

class TestValidateCustomUnreachableFallback:
    """A custom proxy without GET /models must not brick `/model` switches (#12220)."""

    def _validate(self, model, provider, models, **kw):
        probe = {"models": models, "probed_url": "http://localhost:8000/v1/models",
                 "resolved_base_url": "http://localhost:8000/v1", "suggested_base_url": None, "used_fallback": False}
        with patch("hermes_cli.models.probe_api_models", return_value=probe):
            return validate_requested_model(model, provider, api_key="k", base_url="http://localhost:8000/v1", **kw)

    @pytest.mark.parametrize("provider", ["custom", "custom:myproxy"])
    @pytest.mark.parametrize("api_mode", ["chat_completions", "anthropic_messages"])
    def test_unreachable_catalog_persists_unverified_for_chat_modes(self, provider, api_mode):
        result = self._validate("my-proxy-model", provider, models=None, api_mode=api_mode)
        assert (result["accepted"], result["persist"], result["recognized"]) == (True, True, False)
        assert "accepted without verification" in result["message"]

    @pytest.mark.parametrize("api_mode", [None, "codex_responses"])
    def test_unreachable_catalog_still_rejects_other_api_modes(self, api_mode):
        result = self._validate("my-proxy-model", "custom", models=None, api_mode=api_mode)
        assert result["accepted"] is False
        assert "was not saved" in result["message"]
        # A reachable catalog keeps authoritative validation regardless of mode.
        assert self._validate("my-model", "custom", models=["my-model"], api_mode="chat_completions")["recognized"] is True

    def test_anthropic_messages_reachable_listing_without_slug_is_not_called_unimplemented(self):
        """A listing that answered 200 but lacks the slug must not be described as a proxy that
        'does not implement GET /v1/models'; it names the alias candidates instead (#111436)."""
        result = self._validate("kimi-k3", "kimi-coding", models=["k3", "k3-turbo"], api_mode="anthropic_messages")
        assert (result["accepted"], result["persist"], result["recognized"]) == (True, True, False)
        assert "do not implement" not in result["message"]
        assert "`k3`" in result["message"]
        # Case-only spelling differences are a match, not a warning.
        assert self._validate("K3", "kimi-coding", models=["k3"], api_mode="anthropic_messages")["recognized"] is True


# -- validate — profile-owned catalog is authoritative (#116667) ----------------

class TestProfileCatalogAuthoritative:
    """A profile that points ``models_url`` at its own catalog endpoint (relay re-shape,
    #101705) owns validation: the generic ``{base_url}/models`` listing may expose a
    different product line that this deployment cannot serve, so a miss in the
    profile-owned catalog must not be turned into an acceptance by that generic
    listing (#116667). Unavailable/empty profile catalogs keep the generic fallback."""

    @pytest.fixture
    def relay_profile(self, monkeypatch):
        import providers
        from providers.base import ProviderProfile

        profile = ProviderProfile(
            name="relay-owned-catalog", auth_type="api_key",
            env_vars=("RELAY_TEST_KEY",), base_url="https://relay.example.invalid/v1",
            models_url="https://relay.example.invalid/catalog",
            fallback_models=("plan/model-1",),
        )
        monkeypatch.setitem(providers._REGISTRY, profile.name, profile)
        return profile

    def test_model_only_in_generic_listing_is_rejected(self, relay_profile):
        """Profile catalog: ["plan/model-1"]; generic /models: ["other-vendor/model-a"];
        requested "other-vendor/model-a" — the generic hit must not accept it."""
        result = _validate(
            "other-vendor/model-a", "relay-owned-catalog", api_models=["other-vendor/model-a"])
        assert result["accepted"] is False
        assert result["persist"] is False
        assert "plan/model-1" in result["message"]

    def test_unavailable_profile_catalog_keeps_generic_fallback(self, relay_profile):
        """The profile's own catalog unreachable/empty (e.g. no credentials yet):
        the generic listing stays the validator, as before (#116667's carve-out)."""
        with patch("hermes_cli.models.fetch_api_models", return_value=["other-vendor/model-a"]), \
             patch("hermes_cli.models.provider_model_ids", return_value=[]):
            result = validate_requested_model(
                "other-vendor/model-a", "relay-owned-catalog", api_key="k")
        assert result["accepted"] is True
        assert result["recognized"] is True

    def test_nebius_relay_base_url_validates_against_relay_listing(self, monkeypatch):
        """A configured relay base URL must decide Nebius Token Factory validation (#121388)."""
        relay_base_url = "https://relay.example.invalid/v1"
        calls = []

        def fetch_relay_models(_api_key, base_url, **_kwargs):
            calls.append(base_url)
            return ["relay-only/model"] if base_url == relay_base_url else ["canonical-only/model"]

        monkeypatch.setattr("hermes_cli.models.provider_model_ids", lambda _provider: ["canonical-only/model"])
        monkeypatch.setattr("hermes_cli.models.fetch_api_models", fetch_relay_models)

        result = validate_requested_model(
            "relay-only/model", "nebius-token-factory", api_key="k", base_url=relay_base_url)

        assert result["accepted"] is True
        assert result["recognized"] is True
        assert calls == [relay_base_url]


# -- validate — whitespace in self-hosted / user-configured ids --------------

def _spaces_message(result) -> bool:
    return "spaces" in (result.get("message") or "")


class TestModelIdWhitespace:
    """Cloud catalogs reject whitespace. Self-hosted providers and a user-configured
    base_url may serve ids that contain it. The picker must not offer an id this
    validator will refuse."""

    def test_cloud_providers_reject_whitespace(self):
        for provider, model in (
            ("anthropic", "claude opus"),
            ("openrouter", "anthropic/claude opus"),
            ("openai", "gpt 5.4"),
        ):
            result = _validate(model, provider=provider)
            assert result["accepted"] is False
            assert result["persist"] is False
            assert result["message"] == "Model names cannot contain spaces."

    def test_cloud_stock_base_url_still_rejects_whitespace(self):
        for provider, base_url in (
            ("anthropic", "https://api.anthropic.com"),
            ("openai", "https://api.openai.com/v1"),
            ("openrouter", "https://openrouter.ai/api/v1"),
        ):
            result = _validate("claude opus", provider=provider, base_url=base_url)
            assert result["accepted"] is False, provider
            assert _spaces_message(result), provider

    def test_custom_provider_accepts_listed_id_with_spaces(self):
        result = _validate(
            "My Custom Model", provider="custom", api_models=["My Custom Model"],
            base_url="http://127.0.0.1:8000/v1")
        assert result["accepted"] is True
        assert result["recognized"] is True
        assert result["persist"] is True

    def test_named_custom_endpoint_accepts_listed_id_with_spaces(self):
        result = _validate(
            "Go reasoning", provider="custom:omniroute", api_models=["Go reasoning"],
            base_url="http://127.0.0.1:20128/v1")
        assert result["accepted"] is True
        assert result["recognized"] is True

    def test_self_hosted_aliases_accept_listed_ids_with_whitespace(self):
        for provider in ("vllm", "ollama", "llamacpp", "local", "lmstudio"):
            model = "Meta Llama 3.1 8B"
            if provider == "lmstudio":
                with patch("hermes_cli.models_local.probe_lmstudio_models", return_value=[model]):
                    result = validate_requested_model(model, provider)
            else:
                result = _validate(
                    model, provider=provider, api_models=[model],
                    base_url="http://127.0.0.1:8000/v1")
            assert result["accepted"] is True, provider
            assert not _spaces_message(result), provider

    def test_user_configured_base_url_accepts_listed_id_with_spaces(self):
        """A router with its own slug is not ``custom``; the base_url is the exemption."""
        result = _validate(
            "Go reasoning", provider="omniroute", api_models=["Go reasoning"],
            base_url="http://127.0.0.1:20128/v1", api_key="sk-test")
        assert result["accepted"] is True
        assert result["recognized"] is True
        assert not _spaces_message(result)

    def test_tab_in_cloud_id_is_still_rejected(self):
        result = _validate("claude\topus", provider="anthropic")
        assert result["accepted"] is False
        assert result["message"] == "Model names cannot contain spaces."


def test_picker_payload_omits_ids_the_validator_rejects_for_whitespace():
    """Desktop model.options is this payload. A cloud row must not offer a spaced id;
    a self-hosted row and a user-configured base_url row must keep theirs."""
    from hermes_cli.inventory import ConfigContext, build_models_payload

    rows = [
        {
            "slug": "anthropic", "name": "Anthropic", "is_current": False,
            "is_user_defined": False, "models": ["claude-opus-4.6", "claude opus"],
            "total_models": 2, "source": "curated",
        },
        {
            "slug": "omniroute", "name": "OmniRoute", "is_current": False,
            "is_user_defined": True, "models": ["Go reasoning", "plain-id"],
            "total_models": 2, "source": "user-config",
            "api_url": "http://127.0.0.1:20128/v1",
        },
        {
            "slug": "lmstudio", "name": "LM Studio", "is_current": False,
            "is_user_defined": False, "models": ["Meta Llama 3.1 8B"],
            "total_models": 1, "source": "local",
        },
    ]
    ctx = ConfigContext(
        current_provider="anthropic", current_model="claude-opus-4.6",
        current_base_url="", user_providers={}, custom_providers=[])
    with patch("hermes_cli.model_switch.list_authenticated_providers", return_value=rows), \
         patch("hermes_cli.inventory._local_runtime_row", return_value=None), \
         patch("hermes_cli.inventory._moa_provider_row", return_value=None):
        payload = build_models_payload(ctx)
    by_slug = {row["slug"]: row["models"] for row in payload["providers"]}
    assert "claude opus" not in by_slug["anthropic"]
    assert "claude-opus-4.6" in by_slug["anthropic"]
    assert "Go reasoning" in by_slug["omniroute"]
    assert "Meta Llama 3.1 8B" in by_slug["lmstudio"]
