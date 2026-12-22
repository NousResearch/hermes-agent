"""What a platform declaration accepts, and its settings and silence helpers, without a gateway."""

import subprocess
import sys
from collections.abc import Mapping
from typing import Optional

import pytest

from hermes_cli.plugin_sdk.platform import _is_settings, _predicate, _with_settings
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


@pytest.mark.parametrize("annotation, expected", [
    (PlatformSettings, True), ("PlatformSettings", True), (PlatformSettings | None, True),
    (Optional[PlatformSettings], True), (Optional["PlatformSettings"], True), ("PlatformSettings | None", True),
    ("None | PlatformSettings", True), ("typing.Optional[PlatformSettings]", True), ("platform.PlatformSettings", True),
    ("'PlatformSettings'", True), (Mapping[str, PlatformSettings], False), ("Mapping[str, PlatformSettings]", False),
    ("Mapping[str, PlatformSettings] | None", False), (Mapping[str, PlatformSettings] | None, False),
    ("list[PlatformSettings]", False), ("MyPlatformSettings", False), ("PlatformSettings | str", False),
    (PlatformSettings | str, False), ("PlatformSettingsMap", False), (None, False), (str, False),
])
def test_only_the_settings_type_itself_asks_for_the_settings(annotation, expected):
    assert _is_settings(annotation) is expected


def test_an_unrelated_optional_argument_keeps_its_default():
    def create(services, peers: Mapping[str, PlatformSettings] | None = None):
        return services, peers

    def check(services, peers: "Mapping[str, PlatformSettings] | None" = None):
        return services == "s" and peers is None

    assert _with_settings(create, 1)("s", "settings") == ("s", None)
    assert _predicate(check, "s")(lambda: pytest.fail("read the settings"))


def test_predicates_and_factories_follow_one_call_plan():
    own = PlatformSettings(enabled=True)

    def named_first(services, *, own: PlatformSettings, retries=3):
        return services == "s" and own.enabled and retries == 3

    def by_position(services, settings, /):
        return services == "s" and settings.enabled

    for check in (named_first, by_position, lambda services, settings: settings.enabled):
        assert _predicate(check, "s")(lambda: own)
        assert _with_settings(check, 1)("s", own)
    assert _predicate(lambda: True, "s")(lambda: None) and _predicate(lambda services: True, "s")(lambda: None)


@pytest.mark.parametrize("callback, message", [
    (lambda services, settings, extra: True, "no value for extra"),
    (lambda *, settings: True, "must come after"),
])
def test_a_callback_hermes_could_never_call_is_refused(callback, message):
    for bind in (lambda: _with_settings(callback, 1), lambda: _predicate(callback, "s")):
        with pytest.raises(TypeError, match=message):
            bind()


def test_settings_in_place_of_the_services_are_refused():
    def swapped(settings: PlatformSettings, services=None):
        return True

    with pytest.raises(TypeError, match="after the 1 other"):
        _with_settings(swapped, 1)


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
