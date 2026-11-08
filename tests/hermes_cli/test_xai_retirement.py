"""Unit tests for hermes_cli.xai_retirement (xAI model retirements)."""
from __future__ import annotations

import pytest

import hermes_yaml as yaml

from hermes_cli.xai_retirement import (
    RetirementIssue,
    _RETIRED_MODELS,
    _normalize,
    apply_migration,
    find_retired_xai_refs,
)


def test_apply_migration_preserves_long_double_quoted_scalar(tmp_path, monkeypatch):
    """Same fold-after-backslash class as #119844: the migration's own emitter must not mutate
    unrelated long quoted values while it rewrites the model key."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    value = "A" * 74 + r"D:\CentBrowserPortable " + "B" * 40
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        'model:\n  provider: xai\n  model: grok-3\napprovals:\n  smart_policy: "'
        + value.replace("\\", "\\\\") + '"\n',
        encoding="utf-8",
    )

    apply_migration(cfg, [RetirementIssue("model.model", "grok-3", "grok-4")], backup=False)

    loaded = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert loaded["model"]["model"] == "grok-4"
    assert loaded["approvals"]["smart_policy"] == value

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _paths(issues):
    return [i.config_path for i in issues]

# ---------------------------------------------------------------------------
# _normalize
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_strips_x_ai_prefix(self):
        assert _normalize("x-ai/grok-4") == "grok-4"

# ---------------------------------------------------------------------------
# find_retired_xai_refs — config scanning
# ---------------------------------------------------------------------------

class TestFindRetiredEdgeCases:
    def test_empty_config_no_issues(self):
        assert find_retired_xai_refs({}) == []

    def test_non_dict_config_returns_empty(self):
        assert find_retired_xai_refs(None) == []  # type: ignore[arg-type]
        assert find_retired_xai_refs("nope") == []  # type: ignore[arg-type]

    def test_no_xai_models_no_issues(self):
        cfg = {
            "model": {"provider": "openai", "default": "gpt-4o"},
            "auxiliary": {"vision": {"model": "claude-sonnet-4-6"}},
            "delegation": {"model": "openai/o3"},
        }
        assert find_retired_xai_refs(cfg) == []

class TestFindRetiredPerSlot:
    @pytest.mark.parametrize("main_model, path", [
        ({"provider": "xai", "default": "grok-3"}, "model.default"),
        ({"provider": "xai", "model": "grok-3"}, "model.model"),  # alias read when default unset
        ({"provider": "xai", "default": "grok-3", "model": "grok-4.3"}, "model.default"),
        ({"provider": "x.ai", "default": "grok-3"}, "model.default"),  # provider alias
        ({"provider": "grok-oauth", "default": "grok-3"}, "model.default"),  # xAI OAuth route
        ({"provider": "grok", "default": "grok-3", "_providers": {"grok": {"base_url": "http://localhost:8000/v1"}}},
         None),  # user-defined endpoint owns the name
        ({"provider": "xai", "default": "grok-3", "_providers": {"xai": {"base_url": "https://api.x.ai/v1"}}},
         "model.default"),  # user entry that is xAI itself
        ({"provider": "grok", "default": "grok-3", "_providers": {"xai": {"base_url": "https://relay.example/v1"}}},
         "model.default"),  # runtime looks up only the written name: `grok` still goes to api.x.ai
        ({"provider": "custom", "base_url": "http://localhost:8000/v1", "default": "grok-3"}, None),  # served elsewhere
        ({"default": "grok-3"}, None),  # no xAI provider named: may be served by another route
        ({"default": "grok-4.3", "model": "grok-3"}, None),  # inactive alias: runtime never reads it
        ("xai/grok-3", "model"),  # bare root string
    ])
    def test_main_model_scanned_at_the_slot_runtime_reads(self, main_model, path):
        """The main model lives where runtime_provider._get_model_config reads it."""
        cfg: dict = {"model": main_model}
        if isinstance(main_model, dict) and "_providers" in main_model:
            main_model = dict(main_model)
            cfg = {"providers": main_model.pop("_providers"), "model": main_model}
        assert _paths(find_retired_xai_refs(cfg)) == ([path] if path else [])

# ---------------------------------------------------------------------------
# Migration semantics
# ---------------------------------------------------------------------------

class TestMigrationSemantics:

    def test_imagine_pro_and_quality_follow_quality_to_2(self):
        """quality retires Nov 2, 2026 (served by 2.0); pro already redirected to quality, so it follows."""
        pro = find_retired_xai_refs({"plugins": {"image_gen": {"xai": {"model": "grok-imagine-image-pro"}}}})[0]
        quality = find_retired_xai_refs({"plugins": {"image_gen": {"xai": {"model": "grok-imagine-image-quality"}}}})[0]
        assert pro.replacement == quality.replacement == "grok-imagine-image-2.0"
        assert (pro.retires_on, quality.retires_on) == ("May 15, 2026", "November 2, 2026")
        assert pro.guide_url != quality.guide_url

    def test_image_gen_keys_the_picker_and_plugin_use_are_scanned(self):
        """``hermes tools`` writes ``image_gen.model``; the plugin also reads ``image_gen.xai.model``."""
        picked = {"image_gen": {"provider": "xai", "model": "grok-imagine-image-quality"}}
        nested = {"image_gen": {"provider": "xai", "xai": {"model": "grok-imagine-image-pro"}}}
        other = {"image_gen": {"provider": "fal", "model": "grok-imagine-image-quality"}}
        assert [i.config_path for i in find_retired_xai_refs(picked)] == ["image_gen.model"]
        assert [i.config_path for i in find_retired_xai_refs(nested)] == ["image_gen.xai.model"]
        assert find_retired_xai_refs(other) == []
        spaced = {"image_gen": {"provider": " xai ", "model": "grok-imagine-image-quality"}}
        assert [i.config_path for i in find_retired_xai_refs(spaced)] == ["image_gen.model"]

    def test_all_retired_have_replacement(self):
        for name, entry in _RETIRED_MODELS.items():
            assert entry.get("replacement"), f"{name} has no replacement"

# ---------------------------------------------------------------------------
# format_issue
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Module-level constants sanity
# ---------------------------------------------------------------------------
