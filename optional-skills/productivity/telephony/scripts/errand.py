#!/usr/bin/env python3
"""Reviewed errand calls for the Hermes telephony skill.

An errand call (book an appointment, ask about an order, reschedule) runs in four
steps, each a subcommand:

- ``errand-plan``    build the call plan: availability, provider charge, the spoken
                     AI disclosure, purpose, what may be shared, and a confirmation
                     code bound to this exact plan. Nothing is dialed. With no
                     provider configured the plan is a script the user reads
                     themselves, and it says no call was placed.
- ``errand-decline`` the user said no: the plan can never be dialed.
- ``errand-call``    dial, only with the plan's confirmation code and the same
                     destination the user reviewed. The plan is reserved before
                     the provider is contacted, so one approval dials at most
                     once; if the provider's answer is lost the plan stays blocked.
- ``errand-outcome`` read the provider's call record and record what happened.
                     Only a call with positive evidence that a person answered
                     can be recorded as a confirmed booking, and ``confirmed``
                     also needs the agreed details (date/time, reference).

The confirmation code binds the user's yes to the plan text; it is a review step,
not an authentication factor. Plans live under ``$HERMES_HOME/telephony_errands``
and keep only a masked destination plus a hash, never the full number.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import telephony
from telephony import TelephonyError


@dataclass(frozen=True)
class CallProvider:
    label: str
    pricing: str
    ready: Callable[[], bool]
    missing: str


PROVIDERS = {
    "bland": CallProvider(
        "Bland.ai",
        "https://www.bland.ai/pricing",
        lambda: bool(telephony._bland_api_key()),
        "Bland.ai is not configured (no BLAND_API_KEY)",
    ),
    "vapi": CallProvider(
        "Vapi",
        "https://vapi.ai/pricing",
        lambda: bool(telephony._vapi_api_key() and telephony._vapi_phone_number_id()),
        "Vapi is not configured (needs VAPI_API_KEY and an imported VAPI_PHONE_NUMBER_ID)",
    ),
}

OUTCOMES = {
    "confirmed": "A person agreed to the booking and gave the details.",
    "tentative": "A time or option was suggested or pencilled in, but not confirmed.",
    "spoke_no_agreement": "A person answered; nothing was agreed.",
    "voicemail": "Reached voicemail or an answering machine. Nothing is booked.",
    "no_answer": "Nobody answered or the line was busy. Nothing is booked.",
    "failed": "The provider could not complete the call. Nothing is booked.",
    "in_progress": "The call has not finished yet.",
}
_NOT_REACHED = {"voicemail", "no_answer", "failed", "in_progress"}
# Vapi endedReason values for a call that connected and ended normally. Vapi has no
# human/machine verdict, so a person counts as reached only when one of these ends a
# call in which the callee spoke; silence and time-limit endings never count.
_VAPI_CONVERSATION_ENDS = {
    "customer-ended-call",
    "assistant-ended-call",
    "assistant-said-end-call-phrase",
    "assistant-ended-call-after-message-spoken",
    "assistant-ended-call-with-hangup-task",
    "assistant-forwarded-call",
}
_VAPI_UNVERIFIED_ENDS = {"silence-timed-out", "exceeded-max-duration"}
_LOCK_STALE_SECONDS = 30.0
_REACH_TEXT = {
    "unverified_person": "the provider's record does not show that a person answered",
    "voicemail": "the provider reports voicemail",
    "no_answer": "the provider reports no answer",
    "failed": "the provider reports the call failed",
    "in_progress": "the call has not finished",
}
_PERSON_CLAIMS = {"confirmed": "confirmed", "tentative": "tentative", "none": "spoke_no_agreement"}


def _errands_dir() -> Path:
    return telephony._hermes_home() / "telephony_errands"


def _plan_path(plan_id: str) -> Path:
    if not plan_id.isalnum():
        raise TelephonyError(f"Invalid errand plan id: {plan_id}")
    return _errands_dir() / f"{plan_id}.json"


def _load(plan_id: str) -> dict[str, Any]:
    path = _plan_path(plan_id)
    if not path.exists():
        raise TelephonyError(f"No errand plan {plan_id}. Create one with errand-plan first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(plan: dict[str, Any]) -> dict[str, Any]:
    path = _plan_path(plan["plan_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(staging, path)
    return plan


@contextlib.contextmanager
def _locked(plan_id: str) -> Iterator[None]:
    """Serialize state changes on one plan across processes.

    Held only while a plan is read, checked and saved, never across provider I/O,
    so a lock left by a killed process is treated as stale after a short wait.
    """
    lock = _plan_path(plan_id).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 5.0
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS:
                    lock.unlink()
                    continue
            if time.monotonic() > deadline:
                raise TelephonyError(f"Errand {plan_id} is busy in another command; try again.") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


def _number_hash(number: str) -> str:
    return hashlib.sha256(telephony._normalize_phone(number).encode()).hexdigest()


def _disclosure(on_behalf_of: str) -> str:
    return f"Hi, this is an AI assistant calling on behalf of {on_behalf_of}."


@dataclass(frozen=True)
class Disclosures:
    """What the call may reveal. The review and every script are built from this one value."""

    on_behalf_of: str
    purpose: str
    permitted: tuple[str, ...]
    callback: str

    @property
    def shared(self) -> list[str]:
        return [*self.permitted, *([f"Callback number {self.callback}"] if self.callback else [])]

    @property
    def voicemail(self) -> str:
        if self.callback:
            return f"leave only a request to call back at {self.callback}, nothing else"
        return "leave no message and no personal details"


def _ai_script(d: Disclosures) -> str:
    shared = "\n".join(f"- {item}" for item in d.shared) or "- (nothing beyond their name)"
    return (
        f"You are an AI assistant phoning a business on behalf of {d.on_behalf_of}. Your first "
        f"sentence said you are an AI assistant; if anyone asks, say so again.\n"
        f"Purpose: {d.purpose}\n"
        f"You may share only:\n{shared}\n"
        f"Share nothing else. If asked for anything not listed (payment card, date of birth, "
        f"account numbers, address), say {d.on_behalf_of} will follow up. Do not agree to payments, "
        f"deposits or cancellation fees.\n"
        f"Before ending, repeat back any date, time and reference number they agree to, and say "
        f"whether it is confirmed or only pencilled in. Never say something is booked unless the "
        f"person clearly confirms it.\n"
        f"If you reach voicemail or an automated system you cannot get past, do not claim any "
        f"booking: {d.voicemail}."
    )


def _person_script(d: Disclosures, business: str) -> str:
    """Wording for the user to read on a call they place themselves."""
    shared = "\n".join(f"  - {item}" for item in d.shared) or "  - (nothing beyond the name)"
    voicemail = (
        f'"Hi, this is a message for {business or "you"} on behalf of {d.on_behalf_of}. '
        f'Please call back at {d.callback}. Thank you."'
        if d.callback else "Hang up without leaving personal details, and try again later."
    )
    return (
        f'1. Say: "Hi, I\'m calling for {d.on_behalf_of}. I\'d like to {d.purpose[:1].lower()}{d.purpose[1:]}."\n'
        f"2. You can share:\n{shared}\n"
        f"3. If they ask for anything else (payment card, date of birth, account numbers, address), "
        f'say: "{d.on_behalf_of} will follow up on that." Do not agree to payments, deposits or '
        f"cancellation fees.\n"
        f'4. Before hanging up, repeat back the date, time and any reference number, and ask: '
        f'"Is that confirmed, or just pencilled in?"\n'
        f"5. If you reach voicemail: {voicemail}"
    )


def _availability(provider: str) -> tuple[bool, str]:
    spec = PROVIDERS.get(provider)
    if spec is None:
        return False, f"unsupported call provider '{provider}' (use bland or vapi)"
    if not spec.ready():
        return False, spec.missing
    return True, ""


def _review(plan: dict[str, Any], d: Disclosures) -> str:
    who = plan["to_masked"] + (f" ({plan['business']})" if plan["business"] else "")
    if not plan["call_possible"]:
        return "\n".join(
            [f"No call has been placed, and none can be from here: {plan['unavailable_reason']}.",
             f"If you want to make it yourself, call {who}.",
             "Script to read yourself:", plan["script"]]
        )
    lines = [
        f"Calling: {who}",
        f"On behalf of: {d.on_behalf_of}",
        f"Purpose: {d.purpose}",
        f'Opening line, always spoken first: "{plan["disclosure"]}"',
        "The assistant may share only: " + ("; ".join(d.shared) or "their name"),
        f"If it reaches voicemail it will {d.voicemail}.",
        "It will not share anything else or agree to payments.",
    ]
    spec = PROVIDERS[plan["provider"]]
    return "\n".join(
        ["Errand call review. Nothing has been dialed yet.", *lines,
         f"Charge: your {spec.label} account is billed for this call, capped at "
         f"{plan['max_duration_minutes']} minutes ({spec.pricing}).",
         f"To place it, approve this exact plan (confirmation code {plan['confirmation_code']}). "
         f"To cancel: errand-decline {plan['plan_id']}."]
    )


def plan_errand(
    *,
    to_number: str,
    purpose: str,
    on_behalf_of: str,
    permitted_info: list[str] | None = None,
    business: str = "",
    callback: str = "",
    provider: str = "",
    max_duration: int = 3,
) -> dict[str, Any]:
    if not purpose.strip() or not on_behalf_of.strip():
        raise TelephonyError("An errand call needs a purpose and the name it is made on behalf of.")
    provider = (provider or telephony._ai_provider()).lower().strip()
    possible, reason = _availability(provider)
    permitted = [item.strip() for item in permitted_info or [] if item.strip()]
    d = Disclosures(on_behalf_of.strip(), purpose.strip(), tuple(permitted), callback.strip())
    plan: dict[str, Any] = {
        "plan_id": secrets.token_hex(4),
        "to_masked": telephony._mask_phone(telephony._normalize_phone(to_number)),
        "to_hash": _number_hash(to_number),
        "business": business.strip(),
        "on_behalf_of": on_behalf_of.strip(),
        "purpose": purpose.strip(),
        "permitted_info": permitted,
        "disclosure": _disclosure(on_behalf_of.strip()),
        "callback": d.callback,
        "script": _ai_script(d) if possible else _person_script(d, business.strip()),
        "provider": provider,
        "max_duration_minutes": max_duration,
        "call_possible": possible,
        "unavailable_reason": reason,
    }
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    plan["confirmation_code"] = digest[:6].upper()
    plan["status"] = "awaiting_confirmation" if possible else "script_only"
    plan["outcome"] = ""
    plan["review"] = _review(plan, d)
    return _save(plan)


def decline_errand(plan_id: str) -> dict[str, Any]:
    with _locked(plan_id):
        plan = _load(plan_id)
        if plan["status"] not in {"awaiting_confirmation", "script_only"}:
            raise TelephonyError(f"Errand {plan_id} is already {plan['status']}.")
        plan["status"] = "declined"
        _save(plan)
    return {"success": True, "plan_id": plan_id, "status": "declined", "message": "Declined. No call was placed."}


def _reserve(plan_id: str, to_number: str, confirm: str) -> dict[str, Any]:
    """Check the approval and mark the plan ``dialing`` before any provider request."""
    with _locked(plan_id):
        plan = _load(plan_id)
        if plan["status"] == "script_only":
            raise TelephonyError(f"No call can be placed: {plan['unavailable_reason']}. Use the script instead.")
        if plan["status"] != "awaiting_confirmation":
            raise TelephonyError(f"Errand {plan_id} is {plan['status']}; it will not be dialed.")
        if confirm.strip().upper() != plan["confirmation_code"]:
            raise TelephonyError("Not dialed: the user has not approved this plan (confirmation code missing or wrong).")
        if _number_hash(to_number) != plan["to_hash"]:
            raise TelephonyError("Not dialed: this number is not the one the user reviewed.")
        possible, reason = _availability(plan["provider"])
        if not possible:
            raise TelephonyError(f"Not dialed: {reason}.")
        plan["status"] = "dialing"
        return _save(plan)


def _settle(plan_id: str, **changes: Any) -> None:
    with _locked(plan_id):
        _save({**_load(plan_id), **changes})


def call_errand(plan_id: str, to_number: str, *, confirm: str) -> dict[str, Any]:
    plan = _reserve(plan_id, to_number, confirm)
    common = {"first_sentence": plan["disclosure"], "max_duration": plan["max_duration_minutes"]}
    try:
        if plan["provider"] == "vapi":
            placed = telephony._vapi_call(
                to_number, plan["script"], **common, assistant_extra={"voicemailDetection": {"provider": "vapi"}}
            )
        else:
            placed = telephony._bland_call(
                to_number, plan["script"], **common, extra_body={"answered_by_enabled": True}
            )
    except Exception as exc:
        _settle(plan_id, status="dial_uncertain", dial_error=str(exc))
        raise TelephonyError(
            f"The provider did not confirm the call ({exc}). It may still have been placed: check the "
            f"{PROVIDERS[plan['provider']].label} call log before doing anything else. This plan will not "
            f"be dialed again; make and approve a new plan to retry."
        ) from exc
    _settle(plan_id, status="dialed", call_id=placed["call_id"])
    return {**placed, "plan_id": plan_id, "status": "dialed",
            "next": f"When the call ends, run errand-outcome {plan_id}."}


def _provider_reach(plan: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Classify the provider's call record: a not-reached outcome, or 'person'."""
    if plan["provider"] == "vapi":
        record = telephony._vapi_status(plan["call_id"])
        reason = str(record.get("ended_reason") or "")
        if record.get("status") != "ended":
            return "in_progress", record
        if reason == "voicemail":
            return "voicemail", record
        if reason in {"customer-did-not-answer", "customer-busy"}:
            return "no_answer", record
        if reason in _VAPI_CONVERSATION_ENDS and record.get("callee_spoke"):
            return "person", record
        if reason in _VAPI_CONVERSATION_ENDS | _VAPI_UNVERIFIED_ENDS:
            return "unverified_person", record
        return "failed", record
    record = telephony._bland_status(plan["call_id"])
    status, answered = record.get("status"), record.get("answered_by")
    if status in {"no-answer", "busy"} or answered == "no-answer":
        return "no_answer", record
    if status in {"failed", "canceled"}:
        return "failed", record
    if status != "completed":
        return "in_progress", record
    if answered == "voicemail":
        return "voicemail", record
    return ("person" if answered == "human" else "unverified_person"), record


def record_outcome(plan_id: str, *, claim: str = "none", details: str = "") -> dict[str, Any]:
    plan = _load(plan_id)
    if not plan.get("call_id"):
        raise TelephonyError(f"Errand {plan_id} was never dialed; there is no outcome to record.")
    if claim not in _PERSON_CLAIMS:
        raise TelephonyError(f"Unknown claim '{claim}'. Use confirmed, tentative or none.")
    reach, record = _provider_reach(plan)
    if reach in _NOT_REACHED:
        outcome = reach
    elif claim == "confirmed" and reach == "unverified_person":
        outcome = "tentative"
    else:
        outcome = _PERSON_CLAIMS[claim]
    if outcome == "confirmed" and not details.strip():
        raise TelephonyError("A confirmed booking needs the agreed details (date/time and any reference).")
    _settle(plan_id, status="done" if reach != "in_progress" else "dialed", outcome=outcome, details=details.strip())
    plan["details"] = details.strip()
    if claim == "confirmed" and outcome != "confirmed":
        raise TelephonyError(
            f"Not recorded as confirmed: {_REACH_TEXT.get(reach, reach.replace('_', ' '))}. "
            f"Recorded outcome: {outcome} ({OUTCOMES[outcome]})"
        )
    return {"success": True, "plan_id": plan_id, "outcome": outcome, "meaning": OUTCOMES[outcome],
            "details": plan["details"], "transcript": record.get("transcript", "")}


def show_errand(plan_id: str) -> dict[str, Any]:
    return {"success": True, **{k: v for k, v in _load(plan_id).items() if k != "to_hash"}}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reviewed errand calls for the Hermes telephony skill")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("errand-plan", help="Prepare a call plan for the user to review; never dials")
    p.add_argument("to_number")
    p.add_argument("--purpose", required=True)
    p.add_argument("--on-behalf-of", required=True)
    p.add_argument("--permitted-info", action="append", default=[], help="Something the assistant may share")
    p.add_argument("--business", default="")
    p.add_argument("--callback", default="", help="Callback number the assistant may leave on voicemail")
    p.add_argument("--provider", choices=sorted(PROVIDERS), default="")
    p.add_argument("--max-duration", type=int, default=3)
    p = sub.add_parser("errand-decline", help="The user declined: this plan can never be dialed")
    p.add_argument("plan_id")
    p = sub.add_parser("errand-call", help="Dial an approved plan")
    p.add_argument("plan_id")
    p.add_argument("to_number")
    p.add_argument("--confirm", default="", help="The plan's confirmation code, after the user approved it")
    p = sub.add_parser("errand-outcome", help="Record what the call achieved, checked against the provider")
    p.add_argument("plan_id")
    p.add_argument("--claim", choices=sorted(_PERSON_CLAIMS), default="none")
    p.add_argument("--details", default="")
    p = sub.add_parser("errand-show", help="Show a stored errand plan and its outcome")
    p.add_argument("plan_id")
    return parser


_COMMANDS = {
    "errand-plan": lambda a: plan_errand(
        to_number=a.to_number, purpose=a.purpose, on_behalf_of=a.on_behalf_of, permitted_info=a.permitted_info,
        business=a.business, callback=a.callback, provider=a.provider, max_duration=a.max_duration,
    ),
    "errand-decline": lambda a: decline_errand(a.plan_id),
    "errand-call": lambda a: call_errand(a.plan_id, a.to_number, confirm=a.confirm),
    "errand-outcome": lambda a: record_outcome(a.plan_id, claim=a.claim, details=a.details),
    "errand-show": lambda a: show_errand(a.plan_id),
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        print(json.dumps(_COMMANDS[args.command](args), indent=2, ensure_ascii=False))
        return 0
    except TelephonyError as exc:
        print(json.dumps({"success": False, "error": str(exc)}, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
