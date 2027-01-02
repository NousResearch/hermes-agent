"""Regression tests for #28156 — Bedrock picker must be region-scoped.

Geo-prefixed cross-region inference profiles (us.*, eu.*, apac.*, ...) only
route from endpoints in their own geography. Offering us.* profiles to an
eu-central-2 picker produces configs AWS rejects regardless of credentials.
"""

import pytest

from hermes_cli.model_setup_flows_bedrock import (
    _bedrock_text_model_ids,
    bedrock_model_routable_from_region,
    bedrock_region_geo_prefix,
)

class TestRegionGeoPrefix:
    def test_known_geographies(self):
        assert bedrock_region_geo_prefix("us-east-1") == "us."
        assert bedrock_region_geo_prefix("eu-central-2") == "eu."
        assert bedrock_region_geo_prefix("ap-southeast-1") == "ap."
        assert bedrock_region_geo_prefix("ca-central-1") == "ca."
        assert bedrock_region_geo_prefix("sa-east-1") == "sa."
        assert bedrock_region_geo_prefix("me-south-1") == "me."
        assert bedrock_region_geo_prefix("af-south-1") == "af."

    def test_unknown_region_is_empty(self):
        assert bedrock_region_geo_prefix("") == ""
        assert bedrock_region_geo_prefix("moon-base-1") == ""

class TestRoutableFromRegion:
    def test_us_profile_not_offered_in_eu(self):
        assert not bedrock_model_routable_from_region(
            "us.anthropic.claude-sonnet-4-6", "eu-central-2"
        )


class TestProfileGeographies:
    """#147237: GovCloud, Australia, India and Canada inference profiles.

    The live ``ListInferenceProfiles`` answer from each Region is the reference:
    ca-central-1 lists ``ca.*`` and ``us.*``, ap-southeast-2 lists ``au.*``,
    ap-south-1 lists ``in.*``; GovCloud ids carry ``us-gov.``.
    """

    def test_govcloud_region_maps_to_its_own_prefix(self):
        assert bedrock_region_geo_prefix("us-gov-west-1") == "us-gov."
        assert bedrock_region_geo_prefix("us-gov-east-1") == "us-gov."
        assert bedrock_region_geo_prefix("us-west-2") == "us."

    @pytest.mark.parametrize("model_id, region, routable", [
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", "us-gov-west-1", True),
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", "us-east-1", False),
        ("us.anthropic.claude-sonnet-4-6", "us-gov-west-1", False),
        ("global.anthropic.claude-sonnet-4-6", "us-gov-west-1", False),
        ("global.anthropic.claude-sonnet-4-6", "eu-central-1", True),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", "us-gov-west-1", True),
        ("us.anthropic.claude-sonnet-4-6", "ca-central-1", True),
        ("ca.amazon.nova-lite-v1:0", "ca-central-1", True),
        ("ca.amazon.nova-lite-v1:0", "us-east-1", False),
        ("au.anthropic.claude-sonnet-4-6", "ap-southeast-2", True),
        ("au.anthropic.claude-sonnet-4-6", "us-east-1", False),
        ("in.anthropic.claude-sonnet-5", "ap-south-1", True),
        ("in.anthropic.claude-sonnet-5", "eu-central-1", False),
    ])
    def test_routable(self, model_id, region, routable):
        assert bedrock_model_routable_from_region(model_id, region) is routable


def _live(*ids):
    return [{"id": i, "name": i} for i in ids]


class TestTextModelIds:
    def test_non_chat_families_hidden_under_every_profile_prefix(self):
        ids = _bedrock_text_model_ids(_live(
            "eu.cohere.embed-v4:0", "eu.twelvelabs.pegasus-1-2-v1:0", "eu.anthropic.claude-sonnet-4-6",
        ), "eu-central-1")
        assert ids == ["eu.anthropic.claude-sonnet-4-6"]
        ids = _bedrock_text_model_ids(_live(
            "us-gov.cohere.embed-v4:0", "us-gov.stability.sd3-5-large-v1:0", "us-gov.twelvelabs.pegasus-1-2-v1:0",
            "us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0",
        ), "us-gov-west-1")
        assert ids == ["us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0"]

    @pytest.mark.parametrize("region, prefix", [("ap-southeast-2", "au."), ("ap-south-1", "in."), ("ca-central-1", "us.")])
    def test_in_region_profile_is_recommended_before_global(self, region, prefix):
        ids = _bedrock_text_model_ids(_live(
            "global.anthropic.claude-haiku-4-5-20251001-v1:0", f"{prefix}anthropic.claude-haiku-4-5-20251001-v1:0",
            "anthropic.claude-haiku-4-5-20251001-v1:0",
        ), region)
        assert ids == [f"{prefix}anthropic.claude-haiku-4-5-20251001-v1:0", "global.anthropic.claude-haiku-4-5-20251001-v1:0"]
