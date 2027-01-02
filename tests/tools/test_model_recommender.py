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
        task_type, _ = _classify_task("Fix the crash when loading config file with missing keys")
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
        assert "current_model" in props

    def test_openrouter_not_in_enum(self):
        from tools.model_recommender import MODEL_RECOMMEND_SCHEMA
        enum = MODEL_RECOMMEND_SCHEMA["parameters"]["properties"]["preferred_provider"]["enum"]
        assert "openrouter" not in enum

    def test_task_type_description_matches_classifier_outputs(self):
        from tools.model_recommender import (
            MODEL_RECOMMEND_SCHEMA,
            _SUPPORTED_TASK_TYPES,
            _classify_task,
        )
        expected = {
            "debug", "code-gen", "code-review", "test-write",
            "config", "search", "documentation", "explain",
        }
        assert set(_SUPPORTED_TASK_TYPES) == expected
        paragraphs = MODEL_RECOMMEND_SCHEMA["description"].split("\n\n")
        task_paragraph = paragraphs[1]
        for task_type in expected:
            assert task_type in task_paragraph
        # Stale labels that the classifier never emits must not be advertised.
        assert "refactor" not in MODEL_RECOMMEND_SCHEMA["description"]
        assert "docs" not in task_paragraph
        samples = {
            "fix this bug crash": "debug",
            "write a function": "code-gen",
            "review this code audit": "code-review",
            "write a pytest unit test": "test-write",
            "update yaml config setting": "config",
            "search lookup find": "search",
            "update readme documentation": "documentation",
        }
        for prompt, expected_type in samples.items():
            assert _classify_task(prompt)[0] == expected_type
        assert _classify_task("hello world")[0] == "explain"


class TestModelRecommenderRankingAndDowngrade:
    def test_auto_downgrade_compares_explicit_current_model(self):
        from tools.model_recommender import model_recommend
        data = json.loads(model_recommend("hi", current_model="claude-opus-4-6"))
        assert data["success"] is True
        downgrade = data["auto_downgrade"]
        assert downgrade["from"] == "claude-opus-4-6"
        assert downgrade["to"] == data["recommendations"][0]["model"]
        assert downgrade["to"] != downgrade["from"]
        assert downgrade["savings_per_mtok"] > 0

    def test_no_auto_downgrade_without_explicit_current_model(self):
        from tools.model_recommender import model_recommend
        data = json.loads(model_recommend("hi"))
        assert "auto_downgrade" not in data

    def test_prefer_speed_changes_ranking_for_complex_task(self):
        from tools.model_recommender import model_recommend
        prompt = "Debug the crash in distributed scheduler with deep error analysis"
        normal = json.loads(model_recommend(prompt, prefer_speed=False))
        fast = json.loads(model_recommend(prompt, prefer_speed=True))
        normal_models = [r["model"] for r in normal["recommendations"]]
        fast_models = [r["model"] for r in fast["recommendations"]]
        assert normal_models != fast_models
        # A complex debug task prefers quality by default, speed preference jumps to cheaper fast models.
        assert normal_models[0] != fast_models[0]

    def test_task_type_changes_ranking_weights_and_results(self):
        from tools.model_recommender import _ranking_weights, model_recommend
        assert _ranking_weights("debug", 0.6, False) != _ranking_weights("search", 0.6, False)
        debug = json.loads(model_recommend(
            "Debug the crash in the distributed scheduler with deep error analysis in the pipeline"
        ))
        search = json.loads(model_recommend(
            "Search find lookup query where in the distributed scheduler with deep analysis in the pipeline"
        ))
        assert debug["task_type"] == "debug"
        assert search["task_type"] == "search"
        assert [r["model"] for r in debug["recommendations"]] != [
            r["model"] for r in search["recommendations"]
        ]

    def test_model_recommend_discovered_via_normal_registry(self):
        from tools.registry import discover_builtin_tools, registry
        discover_builtin_tools()
        entry = registry.get_entry("model_recommend")
        assert entry is not None and entry.toolset == "cost"
        result = json.loads(registry.dispatch(
            "model_recommend", {"prompt": "hi", "current_model": "claude-opus-4-6"},
        ))
        assert result["success"] is True
        assert result["auto_downgrade"]["from"] == "claude-opus-4-6"
