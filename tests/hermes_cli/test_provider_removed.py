"""A client drops a saved model pick only when the agent itself says the pick's provider is gone (#171299). The
provider list cannot say so: two entries on one endpoint are listed as one, and the message of a pick dropped by
mistake goes to the agent's default model, maybe a paid one."""

import asyncio
import os
from pathlib import Path

import pytest

from hermes_cli.web_routers.models import get_model_options

ENDPOINT = {"base_url": "http://127.0.0.1:9/v1", "api_key": "k"}
KEPT = {"providers": {"fast-local": {**ENDPOINT, "models": ["a"]},
                      "local-qwen": {**ENDPOINT, "name": "Qwen Box", "models": ["b"]}}}


def _config(value) -> None:
    import hermes_yaml as yaml
    text = value if isinstance(value, str) else yaml.safe_dump(value)
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(text, encoding="utf-8")


def _removed(name: str) -> bool:
    return asyncio.run(get_model_options(removed_provider=name))["provider_removed"]


def test_a_provider_grouped_out_of_the_list_is_not_removed():
    _config(KEPT)
    rows = asyncio.run(get_model_options(include_unconfigured=True))["providers"]
    listed = {name for row in rows for name in (row["slug"], *(row.get("aliases") or []))}
    assert "fast-local" in listed and "local-qwen" not in listed  # the list alone would call it gone

    for name in ("local-qwen", "custom:local-qwen", "Qwen Box", "custom:qwen-box", "fast-local"):
        assert _removed(name) is False, name

    _config({"providers": {"fast-local": KEPT["providers"]["fast-local"]}})
    assert _removed("local-qwen") and _removed("custom:local-qwen")
    assert not _removed("fast-local")


@pytest.mark.parametrize("name,config", [
    ("deepseek", {}), ("claude", {}), ("openai", {}), ("openrouter", {}), ("custom", {}), ("moa", {}),
    ("llama.cpp", {}), ("google-vertex", {}), ("ollama", {}),  # signed out, aliases, names the resolver special-cases
    ("box", {"providers": {"box": {**ENDPOINT, "enabled": False}}}),
    ("box", {"providers": {"box": {"name": "Box"}}}),
    ("custom:box", {"custom_providers": [{"name": "Box", **ENDPOINT}]}),
    ("box", {"custom_providers": {"name": "Box", **ENDPOINT}}),
])
def test_doubt_is_not_removal(name, config):
    _config({"model": {"provider": "auto"}, **config})
    assert _removed(name) is False


def test_an_unreadable_config_gives_no_verdict():
    _config("providers: [unclosed")
    with pytest.raises(Exception):
        _removed("local-qwen")


def test_a_provider_plugin_that_is_not_serving_is_not_removed():
    _config({"plugins": {"disabled": ["acme"]}})
    plugin = Path(os.environ["HERMES_HOME"], "plugins", "model-providers", "acme")
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("", encoding="utf-8")
    assert _removed("acme") is False
    assert _removed("gone") is True
