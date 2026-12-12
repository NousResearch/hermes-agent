"""Auxiliary fallback policy is native-source scoped, without replacing task-owned chains."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import hermes_yaml as yaml

from agent import auxiliary_client as aux
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

ROOT = [{"provider": "openrouter", "model": "interactive"}]
LEGACY = {"provider": "deepseek", "model": "legacy"}
SOURCE = [{"provider": "openai", "model": "auxiliary-only"}]
TASK = [{"provider": "deepseek", "model": "task-owned"}]


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    token = set_hermes_home_override(tmp_path)
    try:
        yield tmp_path
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("policy, expected", [(None, ROOT + [LEGACY]), ({"cli": []}, ROOT + [LEGACY]), ({"auxiliary": []}, []), ({"auxiliary": SOURCE}, SOURCE)])
def test_auxiliary_source_chain_uses_real_config(config_home, policy, expected):
    cfg = {"fallback_providers": ROOT, "fallback_model": LEGACY}
    if policy is not None:
        cfg["fallback_providers_by_source"] = policy
    (config_home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    attempted = []

    def transport(provider, **kwargs):
        attempted.append({"provider": provider, "model": kwargs["model"]})
        return None, None

    with patch.object(aux, "resolve_provider_client", side_effect=transport):
        assert aux._try_main_fallback_chain("title") == (None, None, "")
    assert attempted == expected


def test_task_owned_chain_survives_disabled_source(config_home):
    (config_home / "config.yaml").write_text(yaml.safe_dump({
        "fallback_providers": ROOT,
        "fallback_model": LEGACY,
        "fallback_providers_by_source": {"auxiliary": []},
        "auxiliary": {"title": {"provider": "auto", "fallback_chain": TASK}},
    }), encoding="utf-8")
    client = SimpleNamespace()
    with patch.object(aux, "resolve_provider_client", return_value=(client, "task-owned")) as transport:
        assert aux._try_main_fallback_chain("title") == (None, None, "")
        transport.assert_not_called()
        result = aux._try_configured_fallback_chain("title", "openrouter")
    assert result[0] is client
    assert result[1] == "task-owned"
    assert transport.call_args.args == ("deepseek",)
