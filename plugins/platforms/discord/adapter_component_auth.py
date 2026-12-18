"""Shared user-or-role authorization for Discord component (button) clicks."""
from __future__ import annotations

from typing import Any, Callable, Optional

from gateway.platforms._shared import platform_gate_env as _scoped_gate_env


def component_chat_context(interaction, thread_cls) -> tuple[str, Optional[str], Optional[str]]:
    """``(chat_type, chat_id, thread_id)`` of a click, labelled like message intake labels the
    same channel: a click in a thread gets the thread's verdict, not a channel's."""
    channel_id = getattr(interaction, "channel_id", None)
    chat_id = str(channel_id) if channel_id is not None else None
    if getattr(interaction, "guild", None) is None:
        return "dm", chat_id, None
    if isinstance(getattr(interaction, "channel", None), thread_cls):
        return "thread", chat_id, chat_id
    return "group", chat_id, None


def _component_check_auth(
    interaction, allowed_user_ids: Optional[set], allowed_role_ids: Optional[set],
    live_auth: Optional[Callable[[Any], Optional[bool]]] = None,
    access: Optional[Callable[[Any], Optional[bool]]] = None,
) -> bool:
    """Shared user-or-role OR authorization for component button clicks.
    Allow on: DISCORD/GATEWAY_ALLOW_ALL_USERS, user in DISCORD/GATEWAY_ALLOWED_USERS, a role in the
    role allowlist, or pairing-store approval. Role allowlist with no ``roles`` (DM) rejects (fail closed).
    ``allowed_user_ids`` is the adapter's connect-time snapshot: a user (or ``*``) admitted only there is confirmed
    with ``live_auth`` (the gateway's per-call check), and an explicit False falls through to the role
    and pairing grants. ``access`` is the adapter's access-group verdict for the click: in a governed
    server (not ``None``) it alone decides, and allow-all, the allowlists and pairing admit nobody.
    """
    user = getattr(interaction, "user", None)
    if user is None or getattr(user, "id", None) is None:
        return False
    if access is not None and (verdict := access(interaction)) is not None:
        return verdict is True
    # Scope-aware reads: interaction tasks inherit the owning profile's secret-scope contextvar;
    # under multiplex a raw os.getenv could return ANOTHER profile's allow-all flag.
    # Scope-aware reads (issue #72348): component interactions are dispatched from discord.py tasks
    # descended from the task created inside the owning profile's runtime scope, so the profile's
    # secret-scope contextvar is inherited here.
    if _scoped_gate_env("DISCORD_ALLOW_ALL_USERS").strip().lower() in {"true", "1", "yes"}:
        return True
    if _scoped_gate_env("GATEWAY_ALLOW_ALL_USERS").strip().lower() in {"true", "1", "yes"}:
        return True
    user_set = {str(uid).strip() for uid in (allowed_user_ids or set()) if str(uid).strip()}
    global_allowed = {
        uid.strip()
        for uid in _scoped_gate_env("GATEWAY_ALLOWED_USERS").split(",")
        if uid.strip()
    }
    user_set.update(global_allowed)
    role_set = set(allowed_role_ids or set())
    has_users = bool(user_set)
    has_roles = bool(role_set)
    try:
        uid = str(user.id)
    except AttributeError:
        uid = ""
    if has_users:
        if ("*" in user_set or (uid and uid in user_set)) and (
                live_auth is None or live_auth(interaction) is not False):
            return True
    if has_roles:
        roles_attr = getattr(user, "roles", None)
        if roles_attr is None:
            # Role policy configured but no role data (DM Member, raw User): fail closed.
            return False
        try:
            user_role_ids = {getattr(r, "id", None) for r in roles_attr}
        except TypeError:
            return False
        if user_role_ids & role_set:
            return True
    # Pairing store (mirrors ``authz_mixin._check_authorization``): paired users click without allowlist.
    if uid:
        try:
            from gateway.pairing import PairingStore
            store = PairingStore()
            if store.is_approved("discord", uid):
                return True
        except Exception:
            pass
    return False


def opener_refusal(view, interaction) -> Optional[str]:
    """The localized "only X can answer" note when *interaction*'s clicker may not answer *view*: a
    picker card (its opener or an admin) or the ``/update`` prompt (its ``/update`` sender or an
    admin), per ``gateway.approval_actor``; ``None`` for every other view or an allowed clicker."""
    from gateway.approval_actor import picker_refusal, refusal_text, update_prompt_refusal

    actor = getattr(getattr(interaction, "user", None), "id", "")
    extra = getattr(view, "answer_extra", None) or {}
    on_selected = getattr(view, "on_model_selected", None) or getattr(view, "on_choice_selected", None)
    if on_selected is not None:
        requester = picker_refusal(on_selected, actor, extra=extra)
    elif getattr(view, "is_update_prompt", False):
        requester = update_prompt_refusal(actor, extra=extra)
    else:
        return None
    return refusal_text(requester) if requester else None
