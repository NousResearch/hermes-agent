from copy import deepcopy
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.left_core_memory import Memory
from hermes_upgrade.routines.left_core_preserve_scope import VARIANTS


def apply(target, raw, env=None, files=None, trees=()):
    home = Mock(spec=HomeView)
    files = files or {}
    home.is_file.side_effect = files.__contains__
    home.read_bytes.side_effect = files.__getitem__
    home.exists.side_effect = files.__contains__
    home.is_dir.side_effect = lambda path: path in {"plugins/" + p for p in trees}
    variant = next(v for v in VARIANTS if v.since == target)
    work = deepcopy(raw)
    for i in range(2):
        before = deepcopy(work)
        state = PassState(
            target,
            home,
            "config.yaml",
            # HASS_TOKEN is read by the profile tokenizer (secrets), other names by the startup reader.
            Memory(b"", before, before, env or {}, frozenset(), True, secrets=env or {}),
            Mock(spec=StepContext),
        )
        needed = variant.pending(work, state)
        variant.run(work, state)
        assert needed == (work != before)
        if i:
            assert not needed
    return work


@pytest.mark.parametrize("variant", VARIANTS)
def test_absent_and_installed(variant):
    env = {"HASS_TOKEN": "x"}
    assert apply(variant.since, {}) == {}
    assert apply(variant.since, {}, env) == {
        "known_plugin_toolsets": {"acp": ["homeassistant"], "webhook": ["homeassistant"]},
        "_left_core_scoped": ["homeassistant"],
    }
    marked = {"_left_core_installed": ["homeassistant"]}
    assert apply(variant.since, marked, env) == marked


def test_own_exclusion_and_selections():
    raw = {
        "platform_toolsets": {
            "homeassistant": ["homeassistant"],
            "acp": "['hermes-cli']",
            "webhook": [],
            "telegram": ["hermes-acp"],
            "cli": None,
        },
        "_left_core_scoped": "homeassistant",
    }
    assert apply("0.21.6", raw)["known_plugin_toolsets"] == {
        "webhook": ["homeassistant"],
        "telegram": ["homeassistant"],
    }
    assert apply("0.22.0", raw) == raw
    assert (
        apply("0.22.0", raw, files={"gateway.json": b'{"platforms":{"homeassistant":{"token":"x"}}}'}) != raw
    )
    raw["gateway"] = {"homeassistant": {"enabled": False}}
    assert (
        apply("0.22.0", raw, files={"gateway.json": b'{"platforms":{"homeassistant":{"token":"x"}}}'}) == raw
    )


def test_replace_and_age():
    raw = {
        "_config_version": 52,
        "platform_toolsets": {"cli": ["browser", "x"]},
        "agent": {"disabled_toolsets": "browser"},
    }
    env = {"CAMOFOX_URL": "x"}
    assert apply("0.22.6", raw, env) == raw
    raw["_left_core_used"] = ["camofox"]
    assert apply("0.22.6", raw, {**env, "BROWSER_CDP_URL": "x"}) == raw
    out = apply("0.22.6", raw, env)
    assert out["platform_toolsets"] == {"cli": ["x", "camofox"]}
    assert out["agent"]["disabled_toolsets"] == ["browser", "camofox"]
    assert out["known_plugin_toolsets"] == {"webhook": ["camofox"]}


def test_yuanbao_and_feishu():
    raw = {
        "platform_toolsets": {
            "yuanbao": ["yuanbao"],
            "cli": ["hermes"],
            "feishu": [],
            "teams": ["feishu_doc"],
        },
        "agent": {"disabled_toolsets": ["hermes-gateway"]},
    }
    assert apply("0.23.1", raw) == raw
    env = {"YUANBAO_APP_KEY": "x", "YUANBAO_APP_SECRET": "x"}
    once = apply("0.23.1", raw, env)
    assert once["known_plugin_toolsets"]["cli"] == ["yuanbao"]
    assert once["agent"]["disabled_toolsets"] == ["hermes-gateway", "yuanbao"]
    out = apply("0.23.6", once)
    assert out["known_plugin_toolsets"]["teams"] == ["feishu_drive", "yuanbao"]
    assert out["known_plugin_toolsets"]["feishu"] == ["yuanbao"]
    assert out["agent"]["disabled_toolsets"][-2:] == ["feishu_doc", "feishu_drive"]
