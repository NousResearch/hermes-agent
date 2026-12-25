"""Behaviour contracts for the telephony skill's reviewed errand-call flow.

An errand call is only dialed after the user approves the exact plan, one approval
dials at most once, and a call without positive evidence that a person answered can
never be recorded as a confirmed booking. The provider HTTP seam is replaced
in-process; nothing reaches the network.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "optional-skills" / "productivity" / "telephony" / "scripts"
NUMBER = "+1 202 555 0143"  # reserved fictional range
CALLBACK = "+1 202 555 0177"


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
    record = {"status": "completed", "answered_by": "human", "concatenated_transcript": ""}
    on_post: list = []

    def provider(method, url, *, headers=None, params=None, form=None, json_body=None, **_):
        requests.append((method, url, json_body or {}))
        if method == "POST":
            for hook in on_post:
                hook()
            return {"call_id": "c1", "id": "c1"}
        return dict(record)

    monkeypatch.setattr(mod.telephony, "_json_request", provider)
    mod.requests, mod.record, mod.on_post = requests, record, on_post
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


def _posts(mod):
    return [r for r in mod.requests if r[0] == "POST"]


def test_unapproved_declined_or_reused_errand_never_dials(errand, monkeypatch):
    monkeypatch.setenv("BLAND_API_KEY", "standin")
    plan = _plan(errand, callback=CALLBACK)
    assert plan["status"] == "awaiting_confirmation" and plan["call_possible"] is True
    # Everything the assistant is told to disclose is in what the user approves.
    assert CALLBACK in plan["review"] and CALLBACK in plan["script"]

    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], NUMBER, confirm="")
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], "+1 202 555 0199", confirm=plan["confirmation_code"])
    errand.decline_errand(plan["plan_id"])
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(plan["plan_id"], NUMBER, confirm=plan["confirmation_code"])
    assert _posts(errand) == []

    # A second use of the same approval while the first is talking to the provider,
    # or a decline arriving then, cannot dial again or rewrite the plan.
    approved = _plan(errand)
    refused: list[Exception] = []

    def second_use():
        for attempt in (
            lambda: errand.call_errand(approved["plan_id"], NUMBER, confirm=approved["confirmation_code"]),
            lambda: errand.decline_errand(approved["plan_id"]),
        ):
            with pytest.raises(errand.telephony.TelephonyError) as exc:
                attempt()
            refused.append(exc.value)

    errand.on_post.append(second_use)
    errand.call_errand(approved["plan_id"], NUMBER, confirm=approved["confirmation_code"])
    assert len(refused) == 2 and len(_posts(errand)) == 1
    assert errand.show_errand(approved["plan_id"])["status"] == "dialed"

    # The provider may have accepted a call whose response was lost: no blind retry.
    errand.on_post[:] = [lambda: (_ for _ in ()).throw(errand.telephony.TelephonyError("timed out"))]
    uncertain = _plan(errand)
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(uncertain["plan_id"], NUMBER, confirm=uncertain["confirmation_code"])
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(uncertain["plan_id"], NUMBER, confirm=uncertain["confirmation_code"])
    assert len(_posts(errand)) == 2

    # No provider configured: a script a person reads, and nothing claims or places a call.
    monkeypatch.delenv("BLAND_API_KEY")
    script_only = _plan(errand, callback=CALLBACK)
    assert script_only["status"] == "script_only" and script_only["call_possible"] is False
    assert "No call has been placed" in script_only["review"]
    assert "AI assistant" not in script_only["script"] and CALLBACK in script_only["script"]
    with pytest.raises(errand.telephony.TelephonyError):
        errand.call_errand(script_only["plan_id"], NUMBER, confirm=script_only["confirmation_code"])
    assert len(_posts(errand)) == 2


@pytest.mark.parametrize(
    ("provider", "unreached", "unverified", "person"),
    [
        (
            "bland",
            {"status": "completed", "answered_by": "voicemail"},
            {"status": "completed", "answered_by": "unknown"},
            {"status": "completed", "answered_by": "human"},
        ),
        (
            "vapi",
            {"status": "ended", "endedReason": "voicemail"},
            {"status": "ended", "endedReason": "silence-timed-out",
             "artifact": {"messages": [{"role": "user", "message": "Hello?"}]}},
            {"status": "ended", "endedReason": "customer-ended-call",
             "artifact": {"messages": [{"role": "user", "message": "Tuesday at three works."}]}},
        ),
    ],
)
def test_only_a_person_reached_can_confirm_a_booking(errand, monkeypatch, provider, unreached, unverified, person):
    monkeypatch.setenv("BLAND_API_KEY", "standin")
    monkeypatch.setenv("VAPI_API_KEY", "standin")
    monkeypatch.setenv("VAPI_PHONE_NUMBER_ID", "standin")
    plan = _plan(errand, provider=provider)
    assert errand.call_errand(plan["plan_id"], NUMBER, confirm=plan["confirmation_code"])["status"] == "dialed"
    assert _posts(errand)[0][2]["first_sentence" if provider == "bland" else "assistant"]

    def claim(record, details="Tue 3pm, ref 42"):
        errand.record.clear()
        errand.record.update(record)
        return errand.record_outcome(plan["plan_id"], claim="confirmed", details=details)

    with pytest.raises(errand.telephony.TelephonyError, match="voicemail"):
        claim(unreached)
    assert errand.show_errand(plan["plan_id"])["outcome"] == "voicemail"
    with pytest.raises(errand.telephony.TelephonyError, match="Not recorded as confirmed"):
        claim(unverified)
    assert errand.show_errand(plan["plan_id"])["outcome"] == "tentative"
    with pytest.raises(errand.telephony.TelephonyError):
        claim(person, details="")
    assert claim(person)["outcome"] == "confirmed"
