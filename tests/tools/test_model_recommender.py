"""Tests for model_recommender tool."""

import json
import pytest


class TestModelRecommender:
    def test_check_requirements(self):
        from tools.model_recommender import check_model_recommend_requirements
        assert check_model_recommend_requirements() is True

    def test_recommend_code_gen(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("Write a Python function to sort a list of dictionaries by a key")
        data = json.loads(output)
        assert data["success"] is True
        assert data["task_type"] in ("code-gen", "explain")
        assert len(data["recommendations"]) >= 1

    def test_recommend_debug(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("Fix this bug: the login function crashes when password is empty")
        data = json.loads(output)
        assert data["success"] is True
        assert data["task_type"] == "debug"

    def test_recommend_simple_task_auto_downgrade(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("hi")
        data = json.loads(output)
        assert data["success"] is True

    def test_recommend_with_provider_filter(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("Write a complex algorithm", preferred_provider="google")
        data = json.loads(output)
        assert data["success"] is True

    def test_recommend_with_max_cost(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("Write code", max_cost_per_mtok=1.0)
        data = json.loads(output)
        assert data["success"] is True
        assert all(r["avg_cost_per_mtok"] <= 1.0 for r in data["recommendations"])

    def test_recommend_prefer_speed(self):
        from tools.model_recommender import model_recommend
        output = model_recommend("Quick task", prefer_speed=True)
        data = json.loads(output)
        assert data["success"] is True

    def test_classify_task_code(self):
        from tools.model_recommender import _classify_task
        task_type, complexity = _classify_task("Write a function to parse JSON")
        assert task_type in ("code-gen",)
        assert 0 <= complexity <= 1

    def test_classify_task_debug(self):
        from tools.model_recommender import _classify_task
        task_type, complexity = _classify_task("Fix the crash when loading config file with missing keys")
        assert task_type == "debug"

    def test_classify_task_empty(self):
        from tools.model_recommender import _classify_task
        task_type, complexity = _classify_task("hello world")
        assert task_type == "explain"
        assert complexity <= 0.5

    def test_openrouter_not_advertised_as_provider(self):
        """openrouter has no static pricing catalog here, so it is not an advertised provider."""
        from tools.model_recommender import MODEL_RECOMMEND_SCHEMA, _supported_providers
        enum = MODEL_RECOMMEND_SCHEMA["parameters"]["properties"]["preferred_provider"]["enum"]
        assert "openrouter" not in enum
        assert "openrouter" not in _supported_providers()
        assert "anthropic" in enum and "openai" in enum

    def test_openrouter_request_rejected_instead_of_silently_unfiltered(self):
        """preferred_provider='openrouter' must be distinguishable from an unfiltered call."""
        from tools.model_recommender import model_recommend
        unfiltered = json.loads(model_recommend("Write code"))
        assert unfiltered["success"] is True
        assert unfiltered["recommendations"]
        out = json.loads(model_recommend("Write code", preferred_provider="openrouter"))
        assert out["success"] is False
        assert "openrouter" in out["error"]
        assert "recommendations" not in out

    def test_candidates_derived_from_pricing_catalog(self):
        """Candidates come from the usage_pricing catalog, beyond the old static 7-model table."""
        from tools.cost_optimizer import known_models
        from tools.model_recommender import model_recommend
        anthropic_catalog = [r for r in known_models() if r["provider"] == "anthropic"]
        assert len(anthropic_catalog) > 2
        assert any(r["model"] == "claude-opus-4-6" for r in anthropic_catalog)
        data = json.loads(model_recommend("Write a complex algorithm", preferred_provider="anthropic"))
        assert data["success"] is True
        assert data["recommendations"]
        assert all(r["provider"] == "anthropic" for r in data["recommendations"])


class TestModelRecommenderSchema:
    def test_schema_has_required_fields(self):
        from tools.model_recommender import MODEL_RECOMMEND_SCHEMA
        assert MODEL_RECOMMEND_SCHEMA["name"] == "model_recommend"
        props = MODEL_RECOMMEND_SCHEMA["parameters"]["properties"]
        assert "prompt" in props
        assert "preferred_provider" in props
        assert "task_id" in props

    def test_openrouter_not_in_enum(self):
        from tools.model_recommender import MODEL_RECOMMEND_SCHEMA
        enum = MODEL_RECOMMEND_SCHEMA["parameters"]["properties"]["preferred_provider"]["enum"]
        assert "openrouter" not in enum
