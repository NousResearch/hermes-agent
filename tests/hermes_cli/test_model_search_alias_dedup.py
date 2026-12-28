"""Picker search aliases must not fold the Kimi Coding Plan wire id ``k3`` into ``kimi-k3``.

``kimi-k3`` is a Moonshot open-platform slug; on the Kimi Coding Plan the live model ID
served by ``/coding/v1/models`` is the bare ``k3``. ``kimi-k3`` stays a search-only token.
"""

from unittest.mock import patch

from hermes_cli.model_search import model_alias_canonical, model_search_text
from hermes_cli.models import provider_model_ids


class TestModelAliasCanonical:
    def test_bare_k3_keeps_its_wire_id(self):
        assert model_alias_canonical("k3") == "k3"
        assert model_alias_canonical("K3") == "k3"

    def test_kimi_k3_remains_a_search_token_for_k3(self):
        assert "kimi-k3" in model_search_text("k3")


class TestPickerMergeAliasDedup:
    def test_live_bare_k3_survives_as_wire_id(self):
        """Coding Plan live discovery returns bare ``k3``; it must surface as ``k3``,
        not be replaced by an open-platform ``kimi-k3`` slug from a static floor."""
        with (
            patch(
                "hermes_cli.auth.resolve_api_key_provider_credentials",
                return_value={
                    "api_key": "sk-kimi-x",
                    "base_url": "https://api.kimi.com/coding",
                },
            ),
            patch(
                "providers.base.ProviderProfile.fetch_models",
                return_value=["k3", "kimi-for-coding"],
            ),
        ):
            out = provider_model_ids("kimi-coding")

        assert [m for m in out if m.lower() == "k3"] == ["k3"], out
        assert "kimi-k3" not in out
        assert "kimi-for-coding" in out
