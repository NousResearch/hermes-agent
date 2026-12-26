"""OpenAI-compatible /models pricing quoted as currency objects (Venice).

Venice publishes ``model_spec.pricing.input = {"usd": 0.33, "diem": 0.33}``. Two
failures follow from that shape and both are silent:

* ``_extract_pricing``'s alias guard (``value not in {None, ""}``) hashes the
  value, so a dict raises ``TypeError: unhashable type: 'dict'`` and the whole
  ``/models`` payload is discarded — no pricing, no context window, no
  capability metadata for any model on the endpoint.
* Venice names the cached-input rate ``cache_input``, which is in no alias list,
  so even a successful parse yields no cache rate; ``estimate_usage_cost`` then
  returns ``unknown`` for every session that reports cache reads, hiding the
  cost entirely.
"""

from agent.model_metadata import _extract_pricing, _parse_models_payload
from agent.usage_pricing import _pricing_entry_from_metadata

# Trimmed from a real https://api.venice.ai/api/v1/models?type=text entry.
VENICE_ENTRY = {
    "id": "deepseek-v4-1-flash-1017-uncensored",
    "object": "model",
    "type": "text",
    "context_length": 1_000_000,
    "model_spec": {
        "name": "DeepSeek V4.1 Flash 1017 Uncensored",
        "availableContextTokens": 1_000_000,
        "maxCompletionTokens": 131_072,
        "pricing": {
            "input": {"usd": 0.33, "diem": 0.33},
            "cache_input": {"usd": 0.00825, "diem": 0.00825},
            "output": {"usd": 1.32, "diem": 1.32},
        },
    },
}


class TestCurrencyObjectRates:
    def test_rates_are_unwrapped_to_per_token_strings(self):
        pricing = _extract_pricing(VENICE_ENTRY)
        # $/MTok quote -> per-token, the contract usage_pricing multiplies by 1e6.
        assert abs(float(pricing["prompt"]) - 0.33 / 1_000_000) < 1e-15
        assert abs(float(pricing["completion"]) - 1.32 / 1_000_000) < 1e-15
        assert abs(float(pricing["cache_read"]) - 0.00825 / 1_000_000) < 1e-15

    def test_currency_object_without_usd_is_skipped_not_priced(self):
        assert _extract_pricing({"request": {"nested": 1}}) == {}
        assert _extract_pricing({"pricing": {"input": {"credits": 3}}}) == {}

    def test_usd_preferred_over_diem(self):
        assert float(_extract_pricing({"input": {"usd": 2.0, "diem": 9.0}})["prompt"]) == 2e-06

    def test_list_and_bool_aliases_still_do_not_crash(self):
        assert _extract_pricing({"modalities": {"input": ["text"], "output": ["text"]}}) == {}
        assert _extract_pricing({"input": True}) == {}


class TestEndpointPayloadSurvives:
    def test_parse_keeps_pricing_and_context_window(self):
        parsed = _parse_models_payload({"data": [VENICE_ENTRY]})
        entry = parsed["deepseek-v4-1-flash-1017-uncensored"]
        assert entry["context_length"] == 1_000_000
        assert abs(float(entry["pricing"]["prompt"]) - 0.33 / 1_000_000) < 1e-15

    def test_whole_catalog_parses(self):
        # One bad entry must not take the other models down with it.
        other = {"id": "b", "model_spec": {"pricing": {"input": {"usd": 1.0}, "output": {"usd": 2.0}}}}
        parsed = _parse_models_payload({"data": [VENICE_ENTRY, other]})
        assert set(parsed) == {"deepseek-v4-1-flash-1017-uncensored", "b"}


class TestMissingCacheRateDoesNotSinkTheEntry:
    def test_cache_reads_fall_back_to_the_input_rate(self):
        # A catalog that omits the cache rate must still price, never collapse to
        # unknown; cache reads are not pricier than input, so this cannot under-count.
        metadata = {"m": {"pricing": {"prompt": 0.00000033, "completion": 0.00000132}}}
        entry = _pricing_entry_from_metadata(
            metadata, "m", source_url="https://api.venice.ai/api/v1/models",
            pricing_version="test",
        )
        assert entry is not None
        assert entry.cache_read_cost_per_million == entry.input_cost_per_million


class TestPublishedFreeCacheRate:
    def test_numeric_zero_cache_read_is_not_billed_at_the_input_rate(self):
        row = {"id": "m", "pricing": {"prompt": 1e-6, "completion": 2e-6, "input_cache_read": 0}}
        entry = _pricing_entry_from_metadata(
            _parse_models_payload({"data": [row]}), "m",
            source_url="https://example.invalid/v1/models", pricing_version="test",
        )
        assert entry is not None
        assert entry.cache_read_cost_per_million == 0


class TestEstimateIsEstimated:
    """The user-visible assertion: a session that reports cache reads must price."""

    def test_venice_payload_yields_an_estimated_cost(self, monkeypatch):
        import agent.usage_pricing as up

        metadata = _parse_models_payload({"data": [VENICE_ENTRY]})
        entry = up._pricing_entry_from_metadata(
            metadata, "deepseek-v4-1-flash-1017-uncensored",
            source_url="https://api.venice.ai/api/v1/models", pricing_version="test",
        )
        assert entry is not None
        monkeypatch.setattr(up, "get_pricing_entry", lambda *a, **k: entry)
        result = up.estimate_usage_cost(
            "deepseek-v4-1-flash-1017-uncensored",
            up.CanonicalUsage(input_tokens=1000, output_tokens=500, cache_read_tokens=200),
            provider="custom", base_url="https://api.venice.ai/api/v1",
        )
        assert result.status == "estimated"
        assert result.amount_usd is not None and result.amount_usd > 0


class TestOtherPricingBranchesSurviveObjects:
    """The Novita/DeepInfra branches also call float() directly; objects must not crash them."""

    def test_novita_fields_with_currency_objects(self):
        pricing = _extract_pricing({
            "input_token_price_per_m": {"usd": 0.5},
            "output_token_price_per_m": {"usd": 1.0},
        })
        assert abs(float(pricing["prompt"]) - 0.5 / 10_000 / 1_000_000) < 1e-18

    def test_deepinfra_metadata_with_currency_objects(self):
        pricing = _extract_pricing({
            "metadata": {"pricing": {"input_tokens": {"usd": 1.0}, "output_tokens": {"usd": 2.0}}}
        })
        assert abs(float(pricing["prompt"]) - 1.0 / 1_000_000) < 1e-18

    def test_novita_fields_with_lists_do_not_crash(self):
        assert _extract_pricing({"input_token_price_per_m": ["a"], "output_token_price_per_m": [1]}) == {}


class TestNumericStrings:
    def test_usd_as_numeric_string_is_accepted(self):
        assert abs(float(_extract_pricing({"input": {"usd": "0.33"}})["prompt"]) - 0.33 / 1_000_000) < 1e-15

    def test_non_numeric_usd_string_is_skipped(self):
        assert _extract_pricing({"input": {"usd": "n/a"}}) == {}


class TestArrayAliasesBesideRealPricing:
    """Aliases that are arrays (a sibling ``modalities`` object) must not shadow real rates.

    Vercel AI Gateway ships ``modalities.input = ["text", "image", "pdf"]`` next to a
    ``pricing`` block whose ``input``/``output`` are real rates. The alias scan returns the
    first nested dict that yields *any* price, so an array-named alias has to be skipped
    rather than accepted-and-coerced, or the modalities dict could win the scan and price
    the model at nothing.
    """

    def test_an_array_beside_pricing_does_not_shadow_the_rates(self):
        # Trimmed from a live Vercel AI Gateway /models row.
        entry = {
            "id": "deepseek/deepseek-v4.1-flash",
            "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
            "pricing": {
                "input": "0.0000003",
                "output": "0.0000012",
                "input_cache_read": "0.000000007",
            },
        }

        pricing = _extract_pricing(entry)

        assert abs(float(pricing["prompt"]) - 3e-07) < 1e-18
        assert abs(float(pricing["completion"]) - 1.2e-06) < 1e-18
        assert abs(float(pricing["cache_read"]) - 7e-09) < 1e-18
