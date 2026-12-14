"""Behaviour contracts for the telephony skill's reviewed errand-call flow.

An errand call is only dialed after the user approves the exact plan, and a call
the provider reports as voicemail can never be recorded as a confirmed booking.
The provider HTTP seam is replaced in-process; nothing reaches the network.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "optional-skills" / "productivity" / "telephony" / "scripts"
NUMBER = "+1 202 555 0143"  # reserved fictional range


@pytest.fixture
def errand(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for name in ("telephony", "errand"):
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("errand", SCRIPTS / "errand.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["errand"] = mod
    spec.loader.exec_module(mod)
    requests: list[tuple[str, str, dict]] = []
    answered = {"by": "human"}

    def provider(method, url, *, headers=None, params=None, form=None, json_body=None, **_):
        requests.append((method, url, json_body or {}))
        if method == "POST":
            return {"call_id": "c1"}
        return {"status": "completed", "answered_by": answered["by"], "concatenated_transcript": ""}

    monkeypatch.setattr(mod.telephony, "_json_request", provider)
    mod.requests, mod.answered = requests, answered
    yield mod
    for name in ("telephony", "errand"):
        sys.modules.pop(name, None)


def _plan(mod, **extra):
    return mod.plan_errand(
        to_number=NUMBER,
        purpose="Book a dental cleaning next Tuesday afternoon",
        on_behalf_of="Sam Rivera",
        permitted_info=["Sam's name", "Weekday afternoons work"],
        **extra,
    )


def test_unapproved_or_declined_errand_never_dials(errand, monkeypatch):
    monkeypatch.setenv("BLAND_API_KEY", "standin")
    plan = _plan(errand)
    assert plan["status"] == "awaiting_confirmation" and plan["call_possible"] is True

    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], NUMBER, confirm="")
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], "+1 202 555 0199", confirm=plan["confirmation_code"])
    errand.decline_errand(plan["plan_id"])
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], NUMBER, confirm=plan["confirmation_code"])
    assert errand.requests == []

    # No provider configured: a script is prepared, and nothing claims or places a call.
    monkeypatch.delenv("BLAND_API_KEY")
    script_only = _plan(errand)
    assert script_only["status"] == "script_only" and script_only["call_possible"] is False
    assert "No call has been placed" in script_only["review"]
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(script_only["plan_id"], NUMBER, confirm=script_only["confirmation_code"])
    assert errand.requests == []


def test_voicemail_cannot_be_recorded_as_confirmed(errand, monkeypatch):
    monkeypatch.setenv("BLAND_API_KEY", "standin")
    plan = _plan(errand)
    placed = errand.call_errand(plan["plan_id"], NUMBER, confirm=plan["confirmation_code"])
    assert placed["status"] == "dialed"
    body = errand.requests[0][2]
    assert body["first_sentence"].startswith("Hi, this is an AI assistant calling on behalf of Sam Rivera")
    assert body["answered_by_enabled"] is True

    errand.answered["by"] = "voicemail"
    with pytest.raises(errand.telephony.TelephonyError, match="voicemail"):
        errand.record_outcome(plan["plan_id"], claim="confirmed", details="Tue 3pm")
    assert errand.show_errand(plan["plan_id"])["outcome"] == "voicemail"

    errand.answered["by"] = "human"
    with pytest.raises(errand.telephony.TelephonyError):
        errand.record_outcome(plan["plan_id"], claim="confirmed", details="")
    done = errand.record_outcome(plan["plan_id"], claim="confirmed", details="Tue 3pm, ref 42")
    assert done["outcome"] == "confirmed"
    assert errand.record_outcome(plan["plan_id"], claim="tentative")["outcome"] == "tentative"
