"""Tests for the models.dev-preferred merge behavior in provider_model_ids
and list_authenticated_providers.

These guard the contract:

  * For providers in ``_MODELS_DEV_PREFERRED`` (opencode-go, opencode-zen,
    xiaomi, deepseek, smaller inference providers), both the CLI model
    picker path (``provider_model_ids``) and the gateway ``/model`` picker
    path (``list_authenticated_providers``) merge fresh models.dev entries
    on top of the curated static list.
  * OpenRouter and Nous Portal are NEVER merged — they keep their curated
    (OpenRouter) or live-Portal (Nous) semantics.
  * If models.dev is unreachable (offline / CI), the curated list is the
    fallback — no crash, no empty list.

Merging is what lets new models (e.g. ``mimo-v2.5-pro`` on opencode-go)
appear in ``/model`` without a Hermes release.
"""

from unittest.mock import patch


from hermes_cli.models import (
    _PROVIDER_MODELS,
    _merge_with_models_dev,
    provider_model_ids,
)


class TestMergeHelper:
    def test_deepseek_picker_ignores_models_dev_retired_ids(self):
        """Native DeepSeek is curated-only: models.dev still indexes the retired ``deepseek-v4-flash*``
        ids, so the registry union must not re-add them or reorder the picker (#117516)."""
        with patch(
            "agent.models_dev.list_agentic_models",
            return_value=["deepseek-v4-flash-vision-exp", "deepseek-v4-flash", "deepseek-flash", "deepseek-v4-pro"],
        ), patch("hermes_cli.models._PROVIDER_CATALOG_FETCHERS", {}), \
                patch("hermes_cli.models._profile_live_catalog", return_value=None):
            out = provider_model_ids("deepseek")

        assert out == list(_PROVIDER_MODELS["deepseek"])
        assert "deepseek-v4-flash" not in out and "deepseek-v4-flash-vision-exp" not in out

    def test_merge_empty_mdev_returns_curated(self):
        """When models.dev returns nothing, curated list is preserved verbatim."""
        with patch("agent.models_dev.list_agentic_models", return_value=[]):
            out = _merge_with_models_dev("opencode-go", ["mimo-v2-pro", "kimi-k2.6"])
        assert out == ["mimo-v2-pro", "kimi-k2.6"]

    def test_merge_case_insensitive_dedup(self):
        """Dedup is case-insensitive but preserves the first occurrence's casing."""
        mdev = ["MiniMax-M2.7"]
        curated = ["minimax-m2.7", "minimax-m2.5"]
        with patch("agent.models_dev.list_agentic_models", return_value=mdev):
            out = _merge_with_models_dev("minimax", curated)
        # models.dev casing wins since it came first
        assert out == ["MiniMax-M2.7", "minimax-m2.5"]


class TestProviderModelIdsPreferred:

    def test_k3_live_discovery_is_scoped_to_kimi_coding_endpoint(self):
        """Coding keys discover K3; legacy Moonshot keys must not advertise it."""

        class Response:
            def __init__(self, body: bytes, headers: dict | None = None):
                self._body = body
                self.headers = headers or {}

            def read(self):
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_open(req, **_kwargs):
            if req.full_url == "https://api.kimi.com/coding/v1/models":
                return Response(b'{"data":[{"id":"k3"}]}')
            if req.full_url == "https://api.moonshot.ai/v1/models":
                return Response(b'{"data":[{"id":"K3"},{"id":"kimi-k2.6"}]}')
            if req.full_url == "https://example.invalid/v1/models":
                return Response(b'{"data":[{"id":"k3"},{"id":"kimi-k2.6"}]}')
            raise AssertionError(f"unexpected Kimi models URL: {req.full_url}")

        with patch("hermes_cli.urllib_security.open_credentialed_url", side_effect=fake_open):
            with patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={
                    "api_key": "sk-kimi-test",
                    "base_url": "https://api.kimi.com/coding",
                },
            ):
                coding_models = provider_model_ids("kimi-coding")

            with patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={
                    "api_key": "legacy-test",
                    "base_url": "https://api.moonshot.ai/v1",
                },
            ):
                legacy_models = provider_model_ids("kimi-coding")

            with patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={
                    "api_key": "custom-test",
                    "base_url": "https://example.invalid/v1",
                },
            ):
                custom_models = provider_model_ids("kimi-coding")

        # The live bare wire id ``k3`` folds into the curated public slug
        # ``kimi-k3`` (picker alias dedup) — one row, curated slug leads.
        assert coding_models[0] == "kimi-k3"
        assert all(model.lower() != "k3" for model in coding_models)
        assert all(model.lower() != "k3" for model in legacy_models)
        assert all(model.lower() != "k3" for model in custom_models)
        # Legacy / custom endpoints never advertise the k3 family at all
        # via live discovery (their curated floor may still carry kimi-k3).

    def _discover_kimi_coding_with_body(self, body: bytes, headers: dict | None = None) -> list[str]:
        """Run provider_model_ids('kimi-coding') against one canned /coding/v1/models body.

        Asserts the Kimi profile really advertised ``Accept-Encoding: gzip`` on the probe so
        these cases exercise the exact header/transport combination that fails in #156423.
        """
        class Response:
            def __init__(self, raw: bytes, resp_headers: dict | None = None):
                self._raw = raw
                self.headers = resp_headers or {}

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_open(req, **_kwargs):
            assert req.full_url == "https://api.kimi.com/coding/v1/models"
            sent = {k.lower(): v for k, v in req.header_items()}
            assert "gzip" in sent.get("accept-encoding", "").lower()
            return Response(body, headers)

        with (
            patch("hermes_cli.urllib_security.open_credentialed_url", side_effect=fake_open),
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={"api_key": "sk-kimi-test", "base_url": "https://api.kimi.com/coding"},
            ),
        ):
            return provider_model_ids("kimi-coding")

    def test_kimi_coding_gzip_catalog_discovers_live_only_id(self):
        """A gzip-encoded /models reply must surface a model absent from the static list."""
        import gzip

        assert "k3.2-flash" not in _PROVIDER_MODELS["kimi-coding"]
        body = gzip.compress(b'{"data":[{"id":"k3.2-flash"},{"id":"k3.1-pro"}]}')
        models = self._discover_kimi_coding_with_body(body, {"Content-Encoding": "gzip"})
        assert "k3.2-flash" in models
        assert all(m.lower() != "k3" for m in models)

    def test_kimi_coding_plain_catalog_discovers_live_only_id(self):
        """Control: plain JSON discovery still surfaces the same live-only ID."""
        assert "k3.2-flash" not in _PROVIDER_MODELS["kimi-coding"]
        body = b'{"data":[{"id":"k3.2-flash"}]}'
        models = self._discover_kimi_coding_with_body(body, {"Content-Type": "application/json"})
        assert "k3.2-flash" in models
        assert all(m.lower() != "k3" for m in models)

    def test_kimi_coding_malformed_gzip_falls_back_to_curated(self):
        """Corrupt gzip must hit the existing None -> curated fallback, never raise."""
        corrupt = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03not-a-valid-deflate-stream"
        models = self._discover_kimi_coding_with_body(corrupt, {"Content-Encoding": "gzip"})
        assert isinstance(models, list) and models
        assert "k3.2-flash" not in models
        assert all(mid in models for mid in _PROVIDER_MODELS["kimi-coding"])

    def test_kimi_setup_flow_uses_same_coding_plan_catalog(self):
        """The setup wizard must not carry a stale duplicate Kimi model list."""
        from hermes_cli.model_setup_flows import _model_flow_kimi

        captured = {}

        def fake_select(model_list, **_kwargs):
            captured["models"] = model_list

        with (
            patch("hermes_cli.main_provider_setup._prompt_api_key", return_value=("sk-kimi-test", False)),
            patch("hermes_cli.auth._prompt_model_selection", side_effect=fake_select),
            patch("hermes_cli.config.get_env_value", return_value=""),
            patch("hermes_cli.config.save_env_value"),
        ):
            _model_flow_kimi({}, current_model="")

        assert captured["models"] == _PROVIDER_MODELS["kimi-coding"]


def test_setup_menu_merge_leads_with_curated_in_full():
    from hermes_cli.model_setup_flows_common import _models_dev_merged
    with patch("agent.models_dev.list_agentic_models", return_value=["a/x", "b/Y", "c/z"]):
        assert _models_dev_merged("nvidia", ["B/y", "d/w"]) == ["b/Y", "d/w", "a/x", "c/z"]
        assert _models_dev_merged("opencode-zen", ["B/y", "d/w"]) == ["a/x", "b/Y", "c/z", "d/w"]
