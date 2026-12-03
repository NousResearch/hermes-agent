"""Tests for MiniMax model validation via static catalog (issues #12611, #12460, #12399, #12547).

MiniMax and MiniMax-CN validate against the static catalog. The catalog used to be the only
source of truth because the profiles probed /anthropic/models (a 404) for their catalog; the
profiles now point at /v1/models, but the curated catalog remains the validation reference --
it holds only models that actually serve inference, while MiniMax's live listing still
advertises retired ids the inference endpoint rejects.
"""

from unittest.mock import patch

import pytest

from hermes_cli.models_validate import validate_requested_model


class TestMiniMaxModelValidation:
    """Test that validate_requested_model handles MiniMax providers correctly."""

    @pytest.fixture(autouse=True)
    def _isolate_minimax(self):
        """Ensure MiniMax catalog is used even if a live /v1/models endpoint exists."""
        # Simulate fetch_api_models returning None (i.e., /v1/models is unreachable),
        # proving that the catalog path is taken.
        probe_payload = {
            "models": None,
            "probed_url": "https://api.minimax.io/v1/models",
            "resolved_base_url": "https://api.minimax.io/v1",
            "suggested_base_url": None,
            "used_fallback": False,
        }
        with patch("hermes_cli.models.fetch_api_models", return_value=None), \
             patch("hermes_cli.models.probe_api_models", return_value=probe_payload):
            yield

    # -------------------------------------------------------------------------
    # Test 1: A known MiniMax model is accepted with recognized=True
    # -------------------------------------------------------------------------
    def test_valid_minimax_model_accepted(self):
        result = validate_requested_model("MiniMax-M2.7", "minimax")
        assert result["accepted"] is True
        assert result["persist"] is True
        assert result["recognized"] is True
        assert result["message"] is None

    # -------------------------------------------------------------------------
    # Test 1b: Case-insensitive lookup matches catalog entries
    # -------------------------------------------------------------------------

    def test_valid_minimax_model_uppercase(self):
        result = validate_requested_model("MINIMAX-M2.7", "minimax")
        assert result["accepted"] is True
        assert result["recognized"] is True

    # -------------------------------------------------------------------------
    # Test 2: A near-match model on minimax-cn triggers a suggestion (not auto-correct)
    # -------------------------------------------------------------------------
    def test_near_match_minimax_cn_suggests_similar(self):
        # "MiniMax-M2.7-highspeed" used to be only a near-match (it was missing from the
        # curated catalog). It IS a real, shippable model now, so it validates as recognized.
        # The near-match path is exercised with a genuinely unknown id below.
        result = validate_requested_model("MiniMax-M2.7-highspeed", "minimax-cn")
        assert result["accepted"] is True
        assert result["persist"] is True
        assert result["recognized"] is True
        assert "corrected_model" not in result

    def test_unknown_but_similar_minimax_cn_suggests_similar(self):
        # A close-but-absent id ("MiniMax-M2.7-highspeeed") is accepted without recognition
        # and offered the real "MiniMax-M2.7-highspeed" as a suggestion -- not auto-corrected.
        result = validate_requested_model("MiniMax-M2.7-highspeeed", "minimax-cn")
        assert result["accepted"] is True
        assert result["persist"] is True
        assert result["recognized"] is False
        # Should NOT auto-correct (ratio below the 0.9 cutoff)
        assert "corrected_model" not in result
        # But should suggest the real model (ratio above 0.5)
        assert "MiniMax-M2.7-highspeed" in result["message"]

    # -------------------------------------------------------------------------
    # Test 2b: The models that were missing from the old catalog are recognized
    # -------------------------------------------------------------------------
    @pytest.mark.parametrize(
        "model",
        ["MiniMax-M3.1-Flash", "MiniMax-M2.7-highspeed", "MiniMax-M2.5-highspeed"],
    )
    def test_previously_missing_models_are_recognized(self, model):
        result = validate_requested_model(model, "minimax-cn")
        assert result["accepted"] is True
        assert result["recognized"] is True
        assert result["message"] is None

    # -------------------------------------------------------------------------
    # Test 2c: Retired models are not in the catalog, so they are flagged as unknown
    # -------------------------------------------------------------------------
    @pytest.mark.parametrize(
        "model",
        ["MiniMax-M2", "MiniMax-M2.1", "MiniMax-M2.1-highspeed"],
    )
    def test_retired_models_are_not_recognized(self, model):
        """MiniMax's live listing still advertises these; the inference endpoint 404s them."""
        result = validate_requested_model(model, "minimax-cn")
        assert result["accepted"] is True
        assert result["recognized"] is False

    # -------------------------------------------------------------------------
    # Test 3: A completely unknown model is accepted (not rejected) with a warning
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # Test 4: Verify catalog path is used (probe_api_models returns None)
    # -------------------------------------------------------------------------


