"""Kimi Coding Plan /model picker lists the live endpoint's real catalog.

One provider serves two disjoint platforms depending on the configured base
URL: the Kimi Code subscription endpoint (``api.kimi.com/coding/v1``) and the
Moonshot open platform (``api.moonshot.cn/v1``). Their model IDs do not
overlap in naming (``k3`` / ``k3.1-pro`` vs ``kimi-k3`` / ``kimi-k2.7-code``),
so the curated catalog — which mixes rows from both — offers models the
configured endpoint cannot serve. The picker must follow the live ``/models``
response instead of the stale static list; an unreachable endpoint keeps the
curated placeholder.
"""

from contextlib import contextmanager
from unittest.mock import patch

import pytest

from hermes_cli.models import provider_model_ids

KIMI_CREDS = {
    "provider": "kimi-coding",
    "api_key": "***",
    "base_url": "https://api.kimi.com/coding/v1",
}

CODING_PLAN_LIVE_IDS = [
    "kimi-for-coding", "kimi-for-coding-highspeed",
    "k3", "k3-256k", "k3.1-pro", "k3.1-pro-highspeed",
]

MOONSHOT_LIVE_IDS = ["kimi-k3", "kimi-k2.7-code", "kimi-k2.6", "kimi-k2.5"]


@pytest.fixture()
def hermetic_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so the picker cannot read a real disk cache row."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "kimi-home"
    home.mkdir()
    token = set_hermes_home_override(str(home))
    yield home
    reset_hermes_home_override(token)


@contextmanager
def kimi_live_listing(ids, creds=None):
    """Patch the kimi credential resolver and /v1/models probe."""
    with patch(
        "hermes_cli.auth.resolve_api_key_provider_credentials",
        return_value=dict(creds or KIMI_CREDS),
    ), patch("hermes_cli.models.fetch_api_models", return_value=list(ids)):
        yield


class TestKimiCodingPickerFollowsLiveCatalog:
    def test_coding_plan_live_ids_replace_stale_static_rows(self, hermetic_home):
        """The reported repro: picker showed moonshot-only IDs (``kimi-k3``)
        for a Coding Plan key, while the endpoint's real models (``k3.1-pro``)
        never appeared."""
        with kimi_live_listing(CODING_PLAN_LIVE_IDS):
            ids = provider_model_ids("kimi-coding")
        assert list(ids) == CODING_PLAN_LIVE_IDS
        assert "k3.1-pro" in ids
        assert "kimi-k2.7-code" not in ids, (
            "picker kept a curated row the configured endpoint does not serve"
        )

    def test_cn_variant_uses_same_live_fetch(self, hermetic_home):
        with kimi_live_listing(CODING_PLAN_LIVE_IDS):
            ids = provider_model_ids("kimi-coding-cn")
        assert list(ids) == CODING_PLAN_LIVE_IDS

    def test_moonshot_base_url_gets_moonshot_catalog(self, hermetic_home):
        """Same provider pointed at the open platform lists its models."""
        moonshot_creds = dict(KIMI_CREDS, base_url="https://api.moonshot.cn/v1")
        with kimi_live_listing(MOONSHOT_LIVE_IDS, creds=moonshot_creds):
            ids = provider_model_ids("kimi-coding")
        assert list(ids) == MOONSHOT_LIVE_IDS

    def test_failed_live_fetch_keeps_curated_placeholder(self, hermetic_home):
        """Outage fallback unchanged: the curated list, flagged as placeholder."""
        with kimi_live_listing([]):
            ids = provider_model_ids("kimi-coding")
        from hermes_cli.models_catalog_static import CuratedFallbackModels, _PROVIDER_MODELS

        assert list(ids) == list(_PROVIDER_MODELS["kimi-coding"])
        # The placeholder flag rides on the list subclass, so the disk cache can
        # tell an outage row from the account's real catalog.
        assert isinstance(ids, CuratedFallbackModels)

    def test_missing_credentials_fall_back_to_curated(self, hermetic_home):
        with kimi_live_listing([], creds={"provider": "kimi-coding", "api_key": "", "base_url": ""}):
            ids = provider_model_ids("kimi-coding")
        from hermes_cli.models_catalog_static import _PROVIDER_MODELS

        assert list(ids) == list(_PROVIDER_MODELS["kimi-coding"])
