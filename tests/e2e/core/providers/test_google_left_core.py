"""A home set up for native Gemini, now that Google left core for the catalog plugin ``google``.

The native Gemini provider (API key and Google AI Ultra) ships as the ``google`` catalog plugin
(``plugin-catalog/google.yaml``); its wire behaviour is that plugin's to test. Core owns the
left-core contract (``hermes_cli/left_core_migration``) for a home configured for it without the
plugin: one real ``hermes chat -q`` turn says to install the ``google`` plugin, exits cleanly
with no traceback, and sends nothing anywhere: not to Google, not to another provider, and not
to the catalog (``security.allow_lazy_installs`` is off, so the turn never fetches the plugin).

The loopback fake (``tests/fakes/providers/gemini_native.py``) is the child's only HTTPS route
and records every host it is asked for, so an empty request log proves the turn made no egress.
"""

from __future__ import annotations

import pytest

from tests.e2e.core.providers import _native_helpers as nh
from tests.fakes.providers.gemini_native import HERMES_CONFIG, HERMES_ENV, GeminiFake, Text, hermes_model

ANSWER = "GEMINI-MUST-NOT-BE-SHOWN"
INSTALL = "hermes plugins install google"


@pytest.fixture(scope="module")
def outcome(tmp_path_factory: pytest.TempPathFactory) -> tuple[nh.NativeHome, nh.ChatResult, list]:
    root = tmp_path_factory.mktemp("google_left_core")
    home = nh.make_home(root, hermes_model(), env_file=HERMES_ENV,
                        extra_config={**HERMES_CONFIG, "security": {"allow_lazy_installs": False}})
    with GeminiFake(root / "fake", [Text(ANSWER)]) as fake:
        result = nh.run_chat(home, "Say hello.", env=fake.child_env())
        requests = list(fake.requests)
    return home, result, requests


def test_gemini_home_without_the_plugin_is_told_to_install_it(outcome) -> None:
    home, result, _ = outcome
    output = result.stdout + result.stderr
    assert result.returncode != 0, result.describe()
    assert "'google' plugin" in output and INSTALL in output, result.describe()
    assert "Traceback" not in output, result.describe()
    assert ANSWER not in output, result.describe()
    assert not (home.hermes_home / "plugins" / "google").exists(), "the turn fetched the plugin"


def test_gemini_home_without_the_plugin_sends_nothing_anywhere(outcome) -> None:
    home, result, requests = outcome
    assert requests == [], f"egress from a home whose provider is off: {requests}\n{result.describe()}"
    assistant = [r for r in nh.messages(home) if r["role"] == "assistant"]
    assert assistant == [], assistant
