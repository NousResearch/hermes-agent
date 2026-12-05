"""Every name hermes_sdk publishes resolves. A core move that breaks one fails here, in the PR that moves it,
instead of in a plugin repository after the release."""

import importlib

import pytest

import hermes_sdk

MODULES = [name for name in hermes_sdk.__all__ if name[0].islower()]


@pytest.mark.parametrize("module", MODULES)
def test_every_published_name_resolves(module):
    mod = importlib.import_module(f"hermes_sdk.{module}")
    missing = [name for name in mod.__all__ if not hasattr(mod, name)]
    assert missing == []


def test_top_level_names_resolve():
    assert [name for name in hermes_sdk.__all__ if getattr(hermes_sdk, name, None) is None] == []
