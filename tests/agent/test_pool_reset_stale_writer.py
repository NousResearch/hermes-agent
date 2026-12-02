# Copyright 2025 Nous Research (Licensed under the Apache License, Version 2.0)
"""A `hermes auth reset` run while a long-lived session holds the pool stays reset (#148937).

The session's pool snapshot predates the reset, so its model cooldowns are the ones the user just
cleared: neither its next ordinary save nor a new cooldown it records may write them back. A cooldown
the session records after the reset is a new observation and is saved.
"""

import json
import time

import agent.credential_pool as cp
from hermes_cli.auth import read_credential_pool
from hermes_constants import get_hermes_home

_MODEL = "claude-opus-5"
_OTHER = "claude-sonnet-5"


def _seed(cooldowns):
    row = {"id": "key00000", "label": "primary", "auth_type": "api_key", "priority": 0,
           "access_token": "sk-ant-api03-ONE", "base_url": "https://api.anthropic.com", "source": "manual",
           "model_cooldowns": cooldowns}
    (get_hermes_home() / "auth.json").write_text(json.dumps(
        {"version": 1, "providers": {}, "credential_pool": {"anthropic": [row]}}))


def _disk_cooldowns():
    (row,) = read_credential_pool("anthropic")
    return row.get("model_cooldowns") or {}


def test_reset_survives_a_stale_session_save_and_its_next_cooldown():
    old_bench = time.time() + 6 * 86400
    _seed({_MODEL: old_bench})
    session = cp.load_pool("anthropic")  # long-lived gateway session, loaded before the reset

    assert cp.load_pool("anthropic").reset_statuses() == 1  # `hermes auth reset anthropic` elsewhere
    assert _disk_cooldowns() == {}

    session._persist()  # the session's next ordinary save
    assert _disk_cooldowns() == {}

    new_reset = time.time() + 2861
    session.mark_exhausted_and_rotate(status_code=429, error_context={"reset_at": new_reset}, model=_MODEL,
                                     credential_id="key00000")
    assert _disk_cooldowns() == {_MODEL: new_reset}  # the new 429's reset, not the six-day bench


def test_a_cooldown_the_session_records_after_the_reset_is_saved():
    _seed({_MODEL: time.time() + 6 * 86400})
    session = cp.load_pool("anthropic")
    cp.load_pool("anthropic").reset_statuses()

    other_reset = time.time() + 600
    session.mark_exhausted_and_rotate(status_code=429, error_context={"reset_at": other_reset}, model=_OTHER,
                                     credential_id="key00000")
    assert _disk_cooldowns() == {_OTHER: other_reset}
    assert session.entries()[0].model_cooldowns == {_OTHER: other_reset}
