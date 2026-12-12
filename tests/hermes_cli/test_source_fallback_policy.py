"""Profile fallback source selection preserves absence, explicit empty and root chat policy."""
import json

import pytest

from hermes_cli.config import load_config_readonly, validate_config_structure
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.fallback_config import get_fallback_chain, source_fallback_chain

ROOT = [{"provider": "openrouter", "model": "chat"}]
LEGACY = {"provider": "deepseek", "model": "legacy"}
SOURCE = [{"provider": "gemini", "model": "worker"}]


@pytest.mark.parametrize("source", ["kanban", "cron", "subagent", "auxiliary"])
@pytest.mark.parametrize("mapping, expected", [(None, ROOT + [LEGACY]), ({}, ROOT + [LEGACY]),
                                               ([], []), (SOURCE, SOURCE)])
def test_source_lists_replace_both_roots_through_real_loaders(tmp_path, monkeypatch, source, mapping, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = {"fallback_providers": ROOT, "fallback_model": LEGACY}
    if mapping is not None:
        cfg["fallback_providers_by_source"] = {} if mapping == {} else {source: mapping}
    (tmp_path / "config.yaml").write_text(json.dumps(cfg))
    for loaded in (load_config_readonly(), load_user_config_effective(tmp_path / "config.yaml")):
        assert get_fallback_chain(loaded, source=source) == expected
        assert get_fallback_chain(loaded) == ROOT + [LEGACY]
        assert get_fallback_chain(loaded, source="telegram") == ROOT + [LEGACY]


def test_absent_subagent_policy_preserves_parent_not_root():
    parent = [{"provider": "gemini", "model": "parent-route"}]
    assert source_fallback_chain({"fallback_providers": ROOT}, "subagent", parent) is parent


@pytest.mark.parametrize("declaration", [None, "[]", False, {"provider": "openrouter", "model": "chat"}])
def test_bad_source_list_never_reactivates_root(declaration):
    cfg = {"fallback_providers": ROOT, "fallback_providers_by_source": {"kanban": declaration}}
    assert get_fallback_chain(cfg, source="kanban") == []
    assert validate_config_structure(cfg)


def test_selected_entries_are_copied_and_normalized():
    cfg = {"fallback_providers_by_source": {"cron": SOURCE + SOURCE}}
    result = get_fallback_chain(cfg, source="cron")
    assert result == SOURCE
    result[0]["model"] = "changed"
    assert get_fallback_chain(cfg, source="cron") == SOURCE
