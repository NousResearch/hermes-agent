"""A person's Deny holds for the background subagent that got it.

A background subagent's approval cards reach the chat after the turn that started it has ended
(``approval.notify_lease``). The refusal tells it not to retry or rephrase, but nothing enforced
that: it could ask again, one card per variant, until somebody tapped Allow. After an explicit Deny
its later requests in the same run are refused without a card, and the run's result says ``blocked``.

Silence is not an answer: a timeout, a withdrawn card, a card that could not be delivered, an
automatic refusal and a turn Stop that sweeps the chat's open cards away leave the hold empty, so the
subagent may ask again. A foreground subagent asks while its user's turn is live and gets no hold.
``delegate_task(action='continue')`` is a new run.
"""
from contextlib import contextmanager
from contextvars import ContextVar

from approval import notify_lease

_current = ContextVar("approval_deny_hold", default=None)
# How often each chat's open cards were swept away unanswered (``swept``), and the count a request saw
# before its card went up: a "deny" that arrives with a sweep is nobody's answer.
_sweeps: dict[str, int] = {}
_seen = ContextVar("approval_deny_hold_sweeps_seen", default=0)

HELD = ("the user already denied an approval request from this subagent ({denied}), so it was refused "
        "without asking again and did not run.")


class DenyHold:
    """One background subagent run: ``denied`` describes the first request a person refused."""

    def __init__(self):
        self.denied = None


def new():
    """The hold for a subagent run that starts in this Context: None for a foreground run."""
    return DenyHold() if notify_lease._current.get() is not None else None


@contextmanager
def bound(hold):
    """Run a subagent's turn under its own hold. A foreground run binds None, which also keeps the
    hold of the subagent that started it out of this one."""
    token = _current.set(hold if isinstance(hold, DenyHold) else None)
    try:
        yield
    finally:
        _current.reset(token)


def denied_earlier(session_key):
    """What a person denied earlier in this background subagent run. None: a card may go up now."""
    hold = _current.get()
    if hold is None:
        return None
    card_goes_up(session_key)
    return hold.denied


def card_goes_up(session_key):
    """Remember the chat's sweep count for the card this request is about to put in the chat's queue."""
    _seen.set(_sweeps.get(session_key, 0))


def note(description, session_key, choice):
    """Record the answer to a card for ``description`` when it is a person's Deny; the first one is
    the reason every later refusal names."""
    hold = _current.get()
    if hold is not None and hold.denied is None and choice == "deny" and _sweeps.get(session_key, 0) == _seen.get():
        hold.denied = description


def noted(result, session_key, choice="deny"):
    """``note`` for the gate result an answered card produced; returns the result."""
    note(result["description"], session_key, choice)
    return result


def swept(session_key):
    """Call before every open card of a chat is refused in one go by something that is not an answer
    (a turn Stop, a client that went away)."""
    _sweeps[session_key] = _sweeps.get(session_key, 0) + 1


def held(noun, pattern_key, description, session_key):
    """The gate's refusal for a request made after a Deny, else None (ask as usual)."""
    denied = denied_earlier(session_key)
    if denied is None:
        return None
    from approval.gate import _denied  # health: allow PLC0415 -- the gate imports this module at its top
    return _denied(f"BLOCKED: this {noun} needs approval ({description}), but " + HELD.format(denied=denied)
                   + " Do NOT retry or rephrase it. Finish what you can without it and say what was not done.",
                   pattern_key=pattern_key, description=description, outcome="denied", noun=noun)
