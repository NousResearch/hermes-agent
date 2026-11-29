"""MiniMax catalog contract.

Two regressions this pins down:

1. The picker probed ``{base_url}/models`` -- i.e. ``/anthropic/models`` for the
   MiniMax profiles, whose inference base_url ends in ``/anthropic``. That path
   is a 404, so the live fetch always failed and the picker fell back to the
   curated list, which was missing the ``-highspeed`` variants and
   ``MiniMax-M3.1-Flash``. Anthropic-wire bases now probe ``{base}/v1/models``,
   the path the SDK itself would use.

2. MiniMax keeps retired ids in its ``/v1/models`` listing, but the inference
   endpoint rejects them with "no longer available" (2069). Offering them in
   the picker sends every user who picks one into a 404, so the final rows are
   filtered.
"""

from __future__ import annotations

import pytest

from hermes_cli.models_delisted import drop_delisted_models
from hermes_cli.models_catalog_static import _PROVIDER_MODELS


class TestMiniMaxCatalogPath:
    def test_profiles_are_anthropic_wire(self):
        """The /anthropic/models path is a 404 -- the catalog lives on the SDK's /v1 path."""
        from providers import get_provider_profile

        cn = get_provider_profile("minimax-cn")
        assert cn is not None
        assert cn.base_url == "https://api.minimaxi.com/anthropic"
        assert cn.api_mode == "anthropic_messages"

    def test_inference_base_url_is_untouched(self):
        """Only the catalog path moved -- inference must stay on the Anthropic wire."""
        from providers import get_provider_profile

        global_profile = get_provider_profile("minimax")
        assert global_profile is not None
        assert global_profile.base_url == "https://api.minimax.io/anthropic"

    def test_a_base_already_ending_in_v1_is_not_doubled(self):
        """A custom proxy at ``.../anthropic/v1`` must not become ``.../v1/v1/models``."""
        from providers import get_provider_profile

        seen = []

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self):
                return b'{"data": []}'

        def _open(req, timeout=0):
            seen.append(req.full_url)
            return _Response()

        import hermes_cli.urllib_security as us

        original = us.open_credentialed_url
        us.open_credentialed_url = _open
        try:
            profile = get_provider_profile("minimax")
            assert profile is not None
            profile.fetch_models(base_url="https://proxy.internal/anthropic/v1", api_key="k", timeout=1.5)
        finally:
            us.open_credentialed_url = original

        assert seen == ["https://proxy.internal/anthropic/v1/models"]


class TestMiniMaxRetiredModels:
    @pytest.mark.parametrize(
        "retired",
        ["MiniMax-M2", "MiniMax-M2.1", "MiniMax-M2.1-highspeed"],
    )
    def test_retired_models_are_filtered_from_the_final_rows(self, retired):
        rows = ["MiniMax-M3", retired, "MiniMax-M2.7-highspeed"]
        out = drop_delisted_models("minimax-cn", rows, frozenset())
        assert out is not None
        assert retired not in out
        assert "MiniMax-M3" in out

    def test_filter_is_case_insensitive(self):
        rows = ["minimax-m2.1-highspeed", "MiniMax-M3"]
        out = drop_delisted_models("minimax-cn", rows, frozenset())
        assert out == ["MiniMax-M3"]

    def test_filter_does_not_touch_other_providers(self):
        rows = ["MiniMax-M2", "some-model"]
        assert drop_delisted_models("anthropic", rows, frozenset()) == rows


class TestMiniMaxCuratedCatalog:
    def test_curated_list_holds_only_models_that_serve_inference(self):
        """Every curated id must be a model the inference endpoint accepts."""
        catalog = _PROVIDER_MODELS["minimax-cn"]
        for retired in ("MiniMax-M2", "MiniMax-M2.1", "MiniMax-M2.1-highspeed"):
            assert retired not in catalog

    def test_curated_list_includes_the_models_that_were_missing(self):
        """These were absent from the old 5-model list."""
        catalog = _PROVIDER_MODELS["minimax-cn"]
        for model in (
            "MiniMax-M3.1-Flash",
            "MiniMax-M2.7-highspeed",
            "MiniMax-M2.5-highspeed",
        ):
            assert model in catalog

    def test_global_and_china_share_the_same_curated_list(self):
        assert _PROVIDER_MODELS["minimax"] == _PROVIDER_MODELS["minimax-cn"]
