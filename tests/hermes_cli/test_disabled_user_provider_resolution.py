"""#99089: ``providers.<name>.enabled: false`` must be honored by shared provider resolution."""

from __future__ import annotations

import pytest

from hermes_cli.providers import resolve_provider_full, resolve_user_provider


DISABLED_ENTRY = {
    "name": "My Local",
    "base_url": "http://127.0.0.1:1234/v1",
    "enabled": False,
}


def test_resolve_provider_full_skips_disabled_user_provider():
    result = resolve_provider_full("my-local-disabled-test", user_providers={"my-local-disabled-test": DISABLED_ENTRY})
    assert result is None


@pytest.mark.parametrize("flag", [False, "false", "False"])
def test_resolve_user_provider_skips_explicitly_disabled_entries(flag):
    entry = {**DISABLED_ENTRY, "enabled": flag}
    assert resolve_user_provider("my-local-disabled-test", {"my-local-disabled-test": entry}) is None


def test_resolve_user_provider_still_resolves_enabled_entry():
    entry = {**DISABLED_ENTRY, "enabled": True}
    pdef = resolve_user_provider("my-local-enabled-test", {"my-local-enabled-test": entry})
    assert pdef is not None
    assert pdef.base_url == "http://127.0.0.1:1234/v1"


def test_resolve_user_provider_default_is_enabled():
    entry = {"name": "My Local", "base_url": "http://127.0.0.1:1234/v1"}
    assert resolve_user_provider("my-local-default-test", {"my-local-default-test": entry}) is not None
