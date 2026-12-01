"""HookName offers exactly the events the plugin manager accepts."""

from typing import get_args

from hermes_cli.plugins import VALID_HOOKS
from hermes_sdk import HookName


def test_hook_name_matches_the_runtime_hook_list():
    assert set(get_args(HookName)) == VALID_HOOKS
