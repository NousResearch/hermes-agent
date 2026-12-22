"""What a platform declaration accepts, and its settings and silence helpers, without a gateway."""

import subprocess
import sys

import pytest

from hermes_cli.plugin_sdk.platform import _with_settings
from hermes_sdk.platform import (
    Platform,
    PlatformSettings,
    SendPolicy,
    is_silent,
    strip_silence_marker,
)
from hermes_sdk.testing import FakeServices, FakeSettings


def _platform(**fields) -> Platform:
    return Platform(name="x", label="X", available=lambda: True, create=lambda services: None, **fields)


@pytest.mark.parametrize("fields, message", [
    ({"allowed_users_env": "lower"}, "environment variable"),
    ({"dm_policy_env": "X_DM"}, "need access_policy"),
    ({"send_policy": SendPolicy()}, "needs standalone_send"),
    ({"standalone_send": lambda services, message: None, "send_policy": SendPolicy(all_sends=True, while_disabled=True)},
     "needs configured"),
])
def test_a_declaration_that_would_do_nothing_is_refused(fields, message):
    with pytest.raises(ValueError, match=message):
        _platform(**fields)


@pytest.mark.parametrize("fields", [{"while_disabled": True}, {"captionable": True}, {"max_length": -1}])
def test_send_policy_refuses_a_combination_core_ignores(fields):
    with pytest.raises(ValueError):
        SendPolicy(**fields)


def test_settings_reach_only_a_callback_that_asks_for_them():
    def optional(services, retries=3):
        return services, retries

    def annotated(services, own: PlatformSettings | None = None):
        return services, own

    def keyword(services, *, settings):
        return services, settings

    assert _with_settings(lambda services: services, 1)("s", "settings") == "s"
    assert _with_settings(optional, 1)("s", "settings") == ("s", 3)
    for asks in (annotated, keyword, lambda services, config: (services, config)):
        assert _with_settings(asks, 1)("s", "settings") == ("s", "settings")


def test_settings_cannot_be_changed_or_printed_with_their_credentials():
    source = {"room": {"ids": [1, 2]}}
    settings = PlatformSettings(token="hidden", api_key="hidden", extra=source)
    source["room"]["ids"].append(3)
    assert settings.extra["room"]["ids"] == (1, 2)
    with pytest.raises(TypeError):
        settings.extra["room"]["ids2"] = 1
    with pytest.raises(AttributeError):
        settings.token = "other"
    assert "hidden" not in repr(settings) and "room" not in repr(settings)


def test_fake_services_answer_only_for_supplied_platforms():
    own = PlatformSettings(enabled=True)
    services = FakeServices(settings=FakeSettings(platforms={"x": own}))
    assert services.settings.platform("x") is own
    with pytest.raises(ValueError):
        services.settings.platform("telegram")


def test_silence_helpers_follow_core():
    assert is_silent("NO_REPLY") and not is_silent("[SILENT] nothing new")
    assert is_silent("[SILENT] nothing new", autonomous=True) and not is_silent("done", autonomous=True)
    assert strip_silence_marker("Done.\n\nNO_REPLY") == "Done." and strip_silence_marker("NO_REPLY") == "NO_REPLY"


def test_declaring_a_platform_imports_no_core():
    code = (
        "import sys; from hermes_sdk.platform import Platform, PlatformTraits, SendPolicy\n"
        "Platform(name='x', label='X', available=lambda: True, create=lambda s: None, traits=PlatformTraits())\n"
        "core = {'agent', 'gateway', 'hermes_cli', 'persistence', 'providers', 'tools'}\n"
        "sys.exit(str(sorted(core & {name.split('.')[0] for name in sys.modules})) if core & set(sys.modules) else 0)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
