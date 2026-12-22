"""Per-variant direct probe and action checks; no plugin code is loaded."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine import api
from hermes_upgrade.lib.writers import POSIX
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plugin_defaults_memory import Memory
from hermes_upgrade.routines.plugins_record_settled_defaults import VARIANTS


@pytest.fixture
def home():
    view = Mock(spec=api.HomeView)
    view.is_file.return_value = False
    view.is_dir.return_value = False
    view.exists.return_value = False
    view.iterdir.return_value = []
    view.info.return_value.mode = 0o644
    return view


def state(home, target, settings):
    machine = replace(Machine.current(), platform=POSIX, host_file=lambda _: None, hermes_env=lambda _: None)
    return PassState(target, home, "config.yaml", Memory(b"x: 1\n", settings), Mock(), machine)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_empty_checkout(variant, home):
    home.is_dir.return_value = True
    work = {"_default_plugins_installed": ["z", "z"]}
    for _ in range(2):
        current = state(home, variant.since, {"plugins": {"disabled": ["google", "weixin"]}})
        assert not variant.pending(work, current)
        variant.run(work, current)
        assert work == {"_default_plugins_installed": ["z", "z"]}
    home.write_bytes.assert_not_called()


@pytest.mark.parametrize(
    "tree,markers,enabled,disabled,expected",
    [
        (False, [], [], [], False),
        (False, ["default-plugins.placed"], [], [], True),
        (False, ["left-core.placed"], [], [], True),
        (False, ["left-core.installing"], ["google"], [], False),
        (False, ["default-plugins.installing", "left-core.placed"], [], [], False),
        (False, ["default-plugins.installing"], [], ["model-providers/google"], True),
        (True, ["default-plugins.installing"], ["google"], [], False),
        (True, ["default-plugins.installing"], ["google"], ["google"], True),
        (True, ["left-core.placed"], [], [], False),
        (True, ["left-core.installing"], [], [], False),
        (True, ["left-core.installing"], ["google"], [], True),
        (True, ["failed"], [], [], False),
        (True, ["failed"], ["google"], [], True),
        (True, ["default-plugins.placed"], [], [], True),
        (True, [], [], [], True),
    ],
)
def test_verdict(home, tree, markers, enabled, disabled, expected):
    paths = {
        "cache/left-core-default-google.failed" if k == "failed" else f"cache/{k}-google" for k in markers
    }
    home.exists.side_effect = paths.__contains__
    home.is_dir.side_effect = lambda name: tree and name == "plugins/google"
    work = {"x": 1}
    variant = VARIANTS[-1]
    for first in (True, False):
        current = state(home, "1.0.2", {"plugins": {"enabled": enabled, "disabled": disabled}})
        assert variant.pending(work, current) is (expected and first)
        variant.run(work, current)
        assert not variant.pending(work, current)
    if expected:
        home.write_bytes.assert_called_once_with(
            "config.yaml", b"x: 1\n_default_plugins_installed:\n  - google\n"
        )
    else:
        home.write_bytes.assert_not_called()


@pytest.mark.parametrize("key", ["_left_core_installed", "_default_plugins_installed"])
def test_either_list_suppresses(home, key):
    current = state(home, "1.0.0", {"plugins": {"disabled": ["google"]}})
    work = {key: ["google"]}
    assert not VARIANTS[-1].pending(work, current)
    VARIANTS[-1].run(work, current)
    home.write_bytes.assert_not_called()
