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


def _row(idx, **health):
    return {"id": f"key0000{idx}", "label": f"key{idx}", "auth_type": "api_key", "priority": idx,
            "access_token": f"sk-ant-api03-K{idx}", "base_url": "https://api.anthropic.com", "source": "manual",
            **health}


def _seed(cooldowns, **health):
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {
        "anthropic": [_row(0, model_cooldowns=cooldowns, **health)]}}))


def _disk_cooldowns():
    row = next(r for r in read_credential_pool("anthropic") if r["id"] == "key00000")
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


def test_a_reset_elsewhere_lifts_a_credential_wide_bench_and_its_model_cooldowns_together():
    now = time.time()
    _seed({_MODEL: now + 6 * 86400}, last_status="exhausted", last_status_at=now - 60, last_error_code=429,
          last_error_reset_at=now + 3600)
    session = cp.load_pool("anthropic")  # live session: benched everywhere, and on _MODEL for six days
    assert session.reclaim("key00000", model=_MODEL) is None

    assert cp.load_pool("anthropic").reset_statuses() == 1  # `hermes auth reset anthropic` in another terminal

    back = session.reclaim("key00000", model=_MODEL)
    assert back is not None and not back.model_cooldowns
    session._persist()
    assert _disk_cooldowns() == {}


def test_a_model_only_cooldown_another_pool_records_steers_this_pools_next_pick():
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {
        "anthropic": [_row(0), _row(1)]}}))
    session, other = cp.load_pool("anthropic"), cp.load_pool("anthropic")
    reset_at = time.time() + 600

    other.mark_exhausted_and_rotate(status_code=429, error_context={"reset_at": reset_at}, model=_MODEL,
                                   credential_id="key00000")
    assert _disk_cooldowns() == {_MODEL: reset_at}

    assert session.select(model=_MODEL).id == "key00001"
    assert session.reclaim("key00000", model=_MODEL) is None
    assert session.select(model=_OTHER) is not None  # the bench is per model: siblings stay available
