"""Support text leaves out the profile's own configured secrets, also where no pattern knows them."""

import json
from unittest.mock import patch

import pytest

from hermes_cli.debug import collect_share_bundle
from hermes_cli.debug_redaction import redact_debug_support_text
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

OPAQUE = "quiet-otter-4417-lamp"
QUOTED = 'pine"cone-7731-dusk'
EMAIL_LIKE = "harbor7731@lantern.example/9054-dusk"


@pytest.fixture
def home(_isolate_hermes_home):
    path = get_hermes_home()
    (path / "logs").mkdir(parents=True, exist_ok=True)
    return path


def _bundle(**kwargs) -> dict[str, str]:
    with patch("hermes_cli.dump.run_dump", side_effect=lambda *a, **kw: print(f"dump saw {OPAQUE} here")):
        return collect_share_bundle(log_lines=50, **kwargs)


def test_a_configured_secret_standing_alone_is_left_out(home):
    (home / ".env").write_text(f"ACME_API_KEY={OPAQUE}\n")
    (home / "logs" / "agent.log").write_text(f"INFO worker: call with {OPAQUE} failed, retrying\n")

    bundle = _bundle()

    assert OPAQUE not in "\n".join(bundle.values())
    assert "call with REDACTED-ENV-VALUE failed, retrying" in bundle["report"]
    assert "call with REDACTED-ENV-VALUE failed, retrying" in bundle["agent.log"]
    assert "dump saw REDACTED-ENV-VALUE here" in bundle["report"]
    assert OPAQUE in _bundle(redact=False)["agent.log"]


def test_ordinary_settings_stay_readable(home):
    settings = {"PROJECT_DIR": "/srv/projects/atlas", "DEFAULT_MODEL_NAME": "atlas-large-2026",
                "AUTH_MODE": "passwordless", "ACME_TOKEN": "short"}
    (home / ".env").write_text("".join(f"{name}={value}\n" for name, value in settings.items()))
    line = "INFO worker: saw " + " and ".join(settings.values())
    (home / "logs" / "agent.log").write_text(line + "\n")

    assert line in _bundle()["agent.log"]


@pytest.mark.parametrize("secret, shown", [
    (QUOTED, json.dumps({"note": QUOTED})),
    # A pattern pass on its own masks only the address in it.
    (EMAIL_LIKE, f"sent {EMAIL_LIKE} on"),
    (OPAQUE, f"sent {OPAQUE[:9]}\x1b[0m{OPAQUE[9:]} on"),
])
def test_other_spellings_of_a_configured_secret(home, secret, shown):
    (home / ".env").write_text(f"ACME_API_KEY='{secret}'\n")

    out = redact_debug_support_text(shown)

    assert "REDACTED-ENV-VALUE" in out
    assert secret[-6:] not in out


def test_text_around_a_configured_secret_in_a_link_survives(home):
    (home / ".env").write_text(f"ACME_API_KEY={OPAQUE}\n")

    out = redact_debug_support_text(f"GET https://{OPAQUE}@api.example/v1/{OPAQUE}/items?page=2 -> 500")

    assert OPAQUE not in out
    assert "api.example/v1/" in out and "/items?page=2 -> 500" in out
    assert redact_debug_support_text(out) == out


@pytest.mark.parametrize("template", [
    'password="{} {}"', "db password: {}-{}", "Bearer {}.{}", "--token {}{}", "https://u:{}{}@api.example/x",
])
def test_a_credential_beside_a_configured_secret_stays_masked(home, template):
    (home / ".env").write_text(f"ACME_API_KEY={OPAQUE}\n")
    neighbour = "brisk7heron9054tile"

    out = redact_debug_support_text(template.format(OPAQUE, neighbour))

    assert neighbour not in out and OPAQUE not in out


def test_only_the_profile_being_shared_is_read(home):
    other = home / "profiles" / "work"
    other.mkdir(parents=True)
    (home / ".env").write_text(f"ACME_API_KEY={OPAQUE}\n")
    (other / ".env").write_text("ACME_API_KEY=brisk-heron-9054-tile\n")

    token = set_hermes_home_override(other)
    try:
        out = redact_debug_support_text(f"own brisk-heron-9054-tile other {OPAQUE}")
    finally:
        reset_hermes_home_override(token)

    assert out == f"own REDACTED-ENV-VALUE other {OPAQUE}"
