"""Regression tests for ``session_rules.legacy_local`` (#159269).

Unrouted client-app rows (``ios``, ``mobile``) stamped with a Nous account label
(``nous:...``) are treated like Desktop's legacy Nous-account label when an
``OwnerRule`` classifies the source as a client app. Routed rows (carrying
``session_key``, ``chat_id``, or ``origin_json``) and non-client sources never
qualify.
"""

from __future__ import annotations

import pytest

from persistence.authority.vocabulary import OwnerRule
from persistence.core.errors import AuthorityRefusal
from session_rules.legacy_local import legacy_account_label, validate_legacy_row

OWNER = "uid:501"
NOUS_LABEL = "nous:nas_user:12345678-1234-5678-1234-567812345678"
RULE = OwnerRule(
    host_subject=OWNER,
    login_providers=frozenset({"basic", "nous", "self-hosted", "session-token", "server-internal"}),
    messaging_labels=frozenset({"telegram", "discord", "teams"}),
)


@pytest.mark.parametrize("source", ["ios", "mobile"])
def test_client_app_nous_label_recognized_under_owner_rule(source):
    row = {"source": source, "user_id": NOUS_LABEL}
    assert legacy_account_label(row, RULE) is True
    # Backward-compatible 1-arg call (rule=None) keeps client labels strict.
    assert legacy_account_label(row) is False
    assert legacy_account_label(row, None) is False


def test_desktop_nous_label_preserves_one_arg_compatibility():
    row = {"source": "desktop", "user_id": NOUS_LABEL}
    assert legacy_account_label(row) is True
    assert legacy_account_label(row, None) is True
    assert legacy_account_label(row, RULE) is True


@pytest.mark.parametrize("route_field, route_value", [
    ("session_key", "agent:main:mobile:dm:1"),
    ("chat_id", "device-1"),
    ("origin_json", '{"platform":"mobile"}'),
])
@pytest.mark.parametrize("source", ["ios", "mobile"])
def test_routed_client_app_row_is_never_a_legacy_account_label(source, route_field, route_value):
    row = {"source": source, "user_id": NOUS_LABEL, route_field: route_value}
    assert legacy_account_label(row, RULE) is False


@pytest.mark.parametrize("row", [
    {"source": "cli", "user_id": NOUS_LABEL},
    {"source": "tui", "user_id": NOUS_LABEL},
    {"source": "telegram", "user_id": NOUS_LABEL},
    {"source": "webui", "user_id": NOUS_LABEL},
    {"source": "api_server", "user_id": NOUS_LABEL},
    {"source": "ios", "user_id": "telegram:42"},
    {"source": "mobile", "user_id": "basic:mallory"},
    {"source": "ios", "user_id": None},
])
def test_non_client_or_non_nous_rows_are_not_legacy_account_labels(row):
    assert legacy_account_label(row, RULE) is False


@pytest.mark.parametrize("source", ["ios", "mobile"])
def test_validate_legacy_row_accepts_unrouted_client_app_nous_row_and_rejects_routed(source):
    validate_legacy_row("default", {"source": source, "user_id": NOUS_LABEL}, subject=OWNER, rule=RULE)
    for bad in (
        {"source": source, "user_id": NOUS_LABEL, "session_key": "agent:main:mobile:dm:1"},
        {"source": source, "user_id": NOUS_LABEL, "chat_id": "device-1"},
        {"source": source, "user_id": NOUS_LABEL, "origin_json": '{"platform":"ios"}'},
        {"source": source, "user_id": "telegram:42"},
        {"source": "cli", "user_id": NOUS_LABEL},
    ):
        with pytest.raises(AuthorityRefusal, match="^not_found$"):
            validate_legacy_row("default", bad, subject=OWNER, rule=RULE)
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        validate_legacy_row("default", {"source": source, "user_id": NOUS_LABEL}, subject=OWNER, rule=None)
