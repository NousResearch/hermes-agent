from copy import deepcopy
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.left_core_memory import Memory
from hermes_upgrade.routines.left_core_record_existing_install import VARIANTS


def apply(target, raw, env=None, files=None, trees=()):
    home = Mock(spec=HomeView)
    files = files or {}
    home.is_file.side_effect = files.__contains__
    home.read_bytes.side_effect = files.__getitem__
    home.exists.side_effect = files.__contains__
    home.is_dir.side_effect = lambda path: path in {"plugins/" + p for p in trees}
    tree_paths = sorted("plugins/" + p for p in trees)
    home.iterdir.side_effect = lambda rel="": iter(tree_paths if rel == "plugins" else ())
    variant = next(v for v in VARIANTS if v.since == target)
    work = deepcopy(raw)
    for i in range(2):
        before = deepcopy(work)
        state = PassState(
            target,
            home,
            "config.yaml",
            Memory(b"", before, before, env or {}, frozenset(), True),
            Mock(spec=StepContext),
        )
        needed = variant.pending(work, state)
        variant.run(work, state)
        assert needed == (work != before)
        if i:
            assert not needed
    return work


@pytest.mark.parametrize("v", VARIANTS)
def test_without_tree_and_disabled(v):
    raw = {"toolsets": ["homeassistant"], "plugins": {"disabled": ["homeassistant"]}}
    assert apply(v.since, raw) == raw
    assert apply(v.since, raw, trees=["homeassistant"]) == {**raw, "_left_core_installed": ["homeassistant"]}


def test_spotify_and_langfuse():
    auth = {"auth.json": b'{"providers":{"spotify":{"refresh_token":"x"}}}'}
    raw = {
        "_left_core_installed": ["z", "z"],
        "plugins": {"enabled": ["observability/langfuse"], "disabled": ["langfuse"]},
    }
    trees = ["spotify", "langfuse"]
    for target in ("0.21.7", "0.22.0"):
        assert apply(target, raw, files=auth, trees=trees)["_left_core_installed"] == ["spotify", "z"]
    raw["plugins"].pop("disabled")
    assert apply("0.22.0", raw, files={"auth.json": b"bad"}, trees=trees)["_left_core_installed"] == [
        "langfuse",
        "z",
    ]


def test_import_and_terminal():
    trees = ["agent-importers", "mcp-serve", "singularity"]
    out = apply(
        "0.22.5", {"terminal": {"env_type": "Singularity"}}, files={"import-sync.json": b"bad"}, trees=trees
    )
    assert out["_left_core_installed"] == ["agent-importers", "singularity"]


def test_placement():
    files = {"cache/left-core.placed-homeassistant": b""}
    raw = {"toolsets": ["homeassistant"]}
    trees = ["homeassistant"]
    assert apply("0.23.1", raw, files=files, trees=trees) != raw
    assert apply("0.23.5", raw, files=files, trees=trees) == raw
    raw["plugins"] = {"disabled": trees}
    assert apply("0.23.5", raw, files=files, trees=trees) != raw
    files = {"cache/default-plugins.installing-homeassistant": b""}
    raw.pop("plugins")
    assert apply("0.23.6", raw, files=files, trees=trees) == raw


def test_extracted_platforms():
    raw = {"plugins": {"enabled": ["google_meet", "teams_pipeline"]}}
    trees = ["google-meet", "teams-pipeline", "dingtalk", "wecom", "weixin", "qqbot", "feishu"]
    env = dict.fromkeys(
        [
            "DINGTALK_WEBHOOK_URL",
            "WECOM_CALLBACK_CORP_ID",
            "WECOM_CALLBACK_CORP_SECRET",
            "WEIXIN_ACCOUNT_ID",
            "WEIXIN_TOKEN",
            "QQ_APP_ID",
            "QQ_CLIENT_SECRET",
            "FEISHU_APP_ID",
            "FEISHU_APP_SECRET",
        ],
        "x",
    )
    assert apply("0.23.6", raw, env, trees=trees)["_left_core_installed"] == sorted(
        set(trees) - {"dingtalk", "wecom"}
    )
    raw["_config_version"] = 54
    assert apply("0.23.6", raw, env, trees=trees)["_left_core_installed"] == sorted(trees)
    raw["plugins"]["disabled"] = ["platforms/qqbot", "weixin-platform"]
    assert apply("0.23.6", raw, env, trees=trees)["_left_core_installed"] == sorted(
        set(trees) - {"qqbot", "weixin"}
    )


def test_provider_choices():
    trees = ["github-copilot", "google"]
    assert not apply("0.22.6", {}, {"GITHUB_TOKEN": "x"}, trees=trees)
    raw = {"auxiliary": {"vision": {"base_url": "https://api.githubcopilot.com"}}}
    assert apply("0.22.6", raw, trees=trees)["_left_core_installed"] == ["github-copilot"]
    env = {"GOOGLE_API_KEY": "test"}
    assert apply("1.0.0", {}, env, trees=trees)["_left_core_installed"] == ["google"]
    assert not apply("1.0.0", {}, {**env, "OPENAI_API_KEY": "test"}, trees=trees)
