"""Per-chat "no-learn" switch: a chat that reads what Hermes already knows but never adds to it.

While it is on (``/nolearn``), the chat still sees saved memory and skills, but:

- ``memory`` and ``skill_manage`` calls are refused before they run;
- the background memory/skill review and the external memory provider's per-turn sync and
  end-of-session extraction are skipped;
- ``session_search`` from any other chat never returns it.

The flag lives in the session row's ``model_config`` (:data:`NO_LEARN_KEY`), so it survives
``--resume`` and rides compression continuations. The live agent keeps a copy in its init config,
which is what a compression child row is created from.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent.agent_init_session import agent_interface

logger = logging.getLogger(__name__)

NO_LEARN_KEY = "no_learn"

# Tools whose every action writes learned state. Reading memory needs no tool (it is in the prompt);
# skills are read through skills_list / skill_view, which stay available.
LEARNING_WRITE_TOOLS = frozenset({"memory", "skill_manage"})

REFUSAL = (
    "Learning is off for this chat (/nolearn), so nothing is saved to memory or skills. "
    "Tell the user it was not saved; they can turn learning back on with /nolearn."
)


def _init_config(agent) -> Optional[dict]:
    cfg = getattr(agent, "_session_init_model_config", None)
    return cfg if isinstance(cfg, dict) else None


def _read_flag(agent, session_id: str) -> bool:
    """The stored flag through the agent's own store: its writer handle, else its session store (a
    client of the owner in a managed worker or the classic CLI), else a reader."""
    if (store := agent_interface(agent)) is not None:
        return bool(store.sessions.get_model_config_value(session_id, NO_LEARN_KEY))
    if (db := getattr(agent, "_session_db", None)) is not None:
        return bool(db.get_session_model_config_value(session_id, NO_LEARN_KEY))
    if (reader := getattr(agent, "persistence", None)) is not None:
        return bool(reader.sessions.get_model_config_value(session_id, NO_LEARN_KEY))
    return False


def _write_flag(agent, session_id: str, enabled: bool) -> None:
    value = True if enabled else None  # None removes the key
    if (store := agent_interface(agent)) is not None:
        store.sessions.patch_model_config_at_tip(session_id, {NO_LEARN_KEY: value})
    elif (db := getattr(agent, "_session_db", None)) is not None:
        db.patch_session_model_config(session_id, {NO_LEARN_KEY: value})


def is_no_learn(agent) -> bool:
    """Whether learning is off for *agent*'s chat. The live copy wins; the stored row seeds it once."""
    cfg = _init_config(agent)
    if cfg is not None and NO_LEARN_KEY in cfg:
        return bool(cfg[NO_LEARN_KEY])
    stored = False
    if session_id := getattr(agent, "session_id", None):
        try:
            stored = _read_flag(agent, session_id)
        except Exception:
            logger.debug("no-learn flag read failed for %s", session_id, exc_info=True)
            return False  # a failed read is not cached: the next check reads again
    if cfg is not None:
        cfg[NO_LEARN_KEY] = stored
    return stored


def set_no_learn(agent, enabled: bool) -> bool:
    """Turn learning off (``enabled=True``) or back on for *agent*'s chat; returns the new state."""
    cfg = _init_config(agent)
    if cfg is not None:
        cfg[NO_LEARN_KEY] = bool(enabled)
    if session_id := getattr(agent, "session_id", None):
        try:  # no row yet: a no-op, and the lazy create writes the init config
            _write_flag(agent, session_id, enabled)
        except Exception:
            logger.warning("failed to persist no-learn=%s for %s", enabled, session_id, exc_info=True)
    return bool(enabled)


def continuation_model_config(agent, old_session_id: str) -> Optional[dict]:
    """``model_config`` for a compression continuation row: the init config with this chat's /nolearn
    (read back from the row first, so a resumed chat keeps it) and a live /yolo."""
    from approval.yolo import with_session_yolo  # health: allow PLC0415 -- same lazy import compression used
    is_no_learn(agent)
    return with_session_yolo(agent._session_init_model_config, old_session_id)


def tool_refusal(agent, tool_name: str) -> Optional[str]:
    """The refusal for a learning write in a no-learn chat, else None."""
    if tool_name in LEARNING_WRITE_TOOLS and is_no_learn(agent):
        return REFUSAL
    return None


def protected_session_ids(persistence: Any) -> frozenset[str]:
    """Ids of every no-learn chat row (compression segments included), for recall to skip."""
    try:
        ids = persistence.sessions.session_ids_with_model_config_key(NO_LEARN_KEY)
        return frozenset(str(sid) for sid in ids
                         if persistence.sessions.get_model_config_value(sid, NO_LEARN_KEY))
    except Exception:
        logger.debug("no-learn session listing failed", exc_info=True)
        return frozenset()
