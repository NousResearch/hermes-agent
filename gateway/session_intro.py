"""The Bot Chat's self-introduction turn: the server submits it when it mints a Bot Chat for a
delivery (``session_cron._canonical_bot_chat_tip``), under its own admission request id. It reads
and is stored like any prompt (its display and serialization are the user turn's), but no person
sent it: awareness's per-person notes (the come-back summary, the alerted items, a recorded choice)
must skip it and leave them for the user's first real message, whatever that message says.

The fact rides the admission, never the agent: bound per turn here (in process) and in the managed
worker's per-turn request (``turn_v1.bot_chat_intro``), reset when the turn ends."""
from contextlib import contextmanager
from contextvars import ContextVar, Token

BOT_CHAT_INTRO_REQUEST = 'bot-chat-intro:'
# ``model_config`` key on a Bot Chat minted with an intro, written before its title and removed once the
# intro is admitted: a refusal or restart in between leaves the intro owed, never silently skipped.
BOT_CHAT_INTRO_PENDING = 'bot_chat_intro_pending'

_intro_turn: ContextVar[bool] = ContextVar('bot_chat_intro_turn', default=False)


def intro_request_id(session_id: str) -> str:
    return f'{BOT_CHAT_INTRO_REQUEST}{session_id}'


def is_intro_admission(row) -> bool:
    """Whether an admission row is the server's Bot Chat introduction (by its request id)."""
    return str((row or {}).get('request_id') or '').startswith(BOT_CHAT_INTRO_REQUEST)


def bot_chat_intro_turn() -> bool:
    """Whether the running turn is the Bot Chat's self-introduction."""
    return _intro_turn.get()


def bind_intro_turn(intro: bool) -> Token:
    return _intro_turn.set(bool(intro))


def reset_intro_turn(token: Token) -> None:
    _intro_turn.reset(token)


@contextmanager
def intro_turn_scope(intro: bool):
    token = bind_intro_turn(intro)
    try:
        yield
    finally:
        reset_intro_turn(token)
