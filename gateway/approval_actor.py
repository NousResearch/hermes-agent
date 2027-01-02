"""Who may answer a pending exec approval from a messaging chat.

An approval belongs to the user whose message started the turn that raised it.
``approval.gateway_wait`` records ``requester_id`` / ``requester_name`` and the
profile's ``approvals.approvers`` on the pending entry (in the turn's profile scope).
In a shared chat any admitted member sees the Allow/Deny buttons, so every surface
that resolves an approval from a chat event (button callbacks, reactions, relay prompt
responses) asks :func:`approval_refusal` first; ``/approve`` and ``/deny`` use
:func:`answerable_request_ids` and resolve exactly the ids it checked.

``approvals.approvers`` defaults to ``["*"]``: any admitted member answers, as before.
Narrowing it (``[]``, or a list of chat user ids) is the opt-in: then only the requester,
the listed ids and the platform's admins of the approval's chat scope (``allow_admin_from`` in a
DM, ``group_allow_admin_from`` in a group, as for slash commands) answer.

Under the default the chat's slash policy fills in: answering an approval IS ``/approve`` /
``/deny`` and answering a slash-command confirmation runs that command, so where the scope sets an
admin list (``allow_admin_from``) only someone allowed to run that command there (an admin, or
``user_allowed_commands``) answers, whichever way they answer. For a bot that holds without an admin
list too. A narrowed ``approvers`` is the
explicit approval setting and takes precedence. Clarify answers run no command. Host surfaces (CLI,
TUI, Desktop, the API server and the session authority's ``session:approve`` principals) answer as
the host and never come through here.

The other prompts a chat member can answer for someone else follow the same rule through the same
:func:`may_answer`: a slash-command confirmation (:func:`slash_confirm_refusal`) and the agent's
clarify question (:func:`clarify_refusal`), each recording its authority when raised.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional


# Refusal "name" of an entry with no requester recorded; ``refusal_text`` words it as admins-only.
_NO_REQUESTER = "\0no-requester"
# Refusal "name" prefix when the chat's slash policy refused the answer's command (``+ command``).
_ADMIN_ONLY = "\0admin-only:"


def may_answer(authority: dict, actor_id: Any, admin_ids: Any = (), extra: Any = None,
               commands: tuple[str, ...] = (), *, admitted: bool = True) -> bool:
    """Whether *actor_id* may answer the prompt whose recorded ``authority`` this is.

    ``approvers`` narrowed (``[]`` or ids): the requester, a listed approver or an admin; that explicit
    approval setting decides. ``approvers: ["*"]`` (the default): anyone the chat's slash policy lets
    run one of *commands*, the answer's own command (``approve`` / ``deny``, or a slash confirm's
    command): everyone admitted where the scope sets no admin list, else admins and
    ``user_allowed_commands``, exactly as if they had typed it. Clarify passes no *commands*.

    The policy comes from ONE source, never a union: a native surface's platform ``extra`` gives the
    policy of the prompt's own chat scope (DM or group, ``slash_access.policy_for_chat_type``); a text or
    relay answer passes the policy of the chat it arrived in (:func:`runner_answer_policy`) as
    *admin_ids*. A bare id list in *admin_ids* names admins with no slash floor. With ``approvers``
    narrowed, an entry with no requester recorded (a turn merged from two senders) is answered by
    approvers and admins only, never by anyone.

    ``admitted=False`` marks an answer whose sender no allowlist admitted (a relayed Discord sender the
    connector never delivered a message from, ``gateway.relay.admitted_authors``): under ``"*"`` the
    sender must then pass the slash floor AND be the requester or an admin, as with ``approvers`` narrowed."""
    return _refusal(authority, actor_id, admin_ids, extra, commands, admitted) is None


def _refusal(authority: dict, actor_id: Any, admin_ids: Any, extra: Any, commands: tuple[str, ...],
             admitted: bool) -> Optional[str]:
    """:func:`may_answer`'s decision: ``None`` when allowed, else what the refusal names, taken from
    the check that failed: the answer's admin-only command when the slash policy refused it, else the
    requester."""
    from gateway.bot_loop_guard import configured_bot_user
    from gateway.config import PlatformConfig
    from gateway.slash_access import SlashAccessPolicy, _coerce_id_list, policy_for_chat_type

    actor = str(actor_id or "").strip()
    # A configured approval-delegation admin recorded on this request when its
    # prompt was routed to them answers like an admin of the chat: allowed under
    # every policy branch below (approvers_only, the "*" slash floor, narrowed
    # approvers). Deny stays allowed for them too.
    delegated = authority.get("delegated_admins")
    if actor and isinstance(delegated, (list, tuple, set)) and actor in {str(a).strip() for a in delegated}:
        return None
    if extra is not None:
        # A click or reaction carries no bot flag, so a peer bot is known by the ``bot_users`` list.
        policy = policy_for_chat_type(extra, authority.get("chat_type"),
                                      is_bot=configured_bot_user(PlatformConfig(extra=extra), actor))
    elif isinstance(admin_ids, SlashAccessPolicy):
        policy = admin_ids
    else:
        policy = SlashAccessPolicy(False, frozenset(str(a) for a in admin_ids), frozenset())
    approvers = _coerce_id_list(authority.get("approvers"))
    if authority.get("approvers_only") is True and commands:
        # A requester (including a peer bot) is not implicitly an approver.
        # A wildcard is not an explicit approver list. Any admitted sender may
        # deny; a sender no allowlist admitted (``admitted=False``) needs to be
        # a listed approver or admin even to deny, as without this mode.
        # ``_refusal`` returns a refusal name, not a bool: None means allowed.
        if commands == ("deny",) and admitted:
            return None if actor else _NO_REQUESTER
        # Explicit admins still qualify under a wildcard (the documented contract).
        if actor and (actor in policy.admin_user_ids or ("*" not in approvers and actor in approvers)):
            return None
        return _NO_REQUESTER
    if "*" in approvers:
        if commands and policy.enabled and not any(policy.can_run(actor or None, c) for c in commands):
            return _ADMIN_ONLY + commands[0]
        if admitted:
            return None
    requester = str(authority.get("requester_id") or "")
    if actor and (actor == requester or actor in approvers or actor in policy.admin_user_ids):
        return None
    return str(authority.get("requester_name") or requester or _NO_REQUESTER)


def is_request_scoped(authority: Any) -> bool:
    """True for an approval raised in a chat several people share (not a DM) under a narrowed
    ``approvals.approvers`` (or ``approvers_only``): its card names who may answer, and with
    ``approvals.shared_chat_always: false`` it offers no permanent grant. A blank chat type (relay
    frames, host surfaces) is not treated as shared."""
    from gateway.slash_access import _DM_CHAT_TYPES, _coerce_id_list

    if not isinstance(authority, dict):
        return False
    if str(authority.get("chat_type") or "").strip().lower() in _DM_CHAT_TYPES:
        return False
    return authority.get("approvers_only") is True or "*" not in _coerce_id_list(authority.get("approvers"))


def audience_line(authority: Any) -> str:
    """The card line naming who may answer a request-scoped approval (:func:`is_request_scoped`), in
    the words :func:`may_answer` enforces; empty otherwise, so default cards stay unchanged."""
    from agent.i18n import t

    if not is_request_scoped(authority):
        return ""
    if authority.get("approvers_only") is True:
        return t("gateway.exec_approval.audience_reviewer")
    requester = str(authority.get("requester_name") or authority.get("requester_id") or "")
    if requester:
        return t("gateway.exec_approval.audience_requester", requester=requester)
    return t("gateway.exec_approval.audience_listed")


def request_audience_line(session_key: str, request_id: Optional[str]) -> str:
    """:func:`audience_line` for the pending approval *request_id* (its pinned authority)."""
    from approval.gate import list_gateway_approval_authority

    entry = next((e for e in list_gateway_approval_authority(session_key) if request_id and e.get("request_id") == request_id), None)
    return audience_line(entry)


def approval_commands(choice: Optional[str] = None) -> tuple[str, ...]:
    """The slash command an exec-approval answer is: ``deny`` for a deny, else ``approve``; either
    when the choice is not known yet (a pre-check before the settle rechecks the exact one).
    ``SlashAccessPolicy.can_run`` lets an ``approve`` holder run ``deny`` too."""
    if choice is None:
        return ("approve", "deny")
    return ("deny",) if choice == "deny" else ("approve",)


def _refusal_name(authority: dict, commands: tuple[str, ...]) -> str:
    """What a refusal names: the answer's admin-only command under ``approvers: ["*"]`` (the slash
    policy refused it), else the requester."""
    from gateway.slash_access import _coerce_id_list

    if authority.get("approvers_only") is True and commands:
        return _NO_REQUESTER  # existing translated "admin or listed approver" message
    if commands and "*" in _coerce_id_list(authority.get("approvers")):
        return _ADMIN_ONLY + commands[0]
    return str(authority.get("requester_name") or authority.get("requester_id") or _NO_REQUESTER)


def runner_answer_policy(source: Any):
    """Slash policy of the profile whose bot received *source*: the one the text ``/approve`` uses."""
    from gateway.run import _gateway_runner_ref
    from gateway.slash_access import policy_for_runner_source

    return policy_for_runner_source(_gateway_runner_ref(), source)


def answerable_request_ids(session_key: str, actor_id: Any, *, admin_ids: Any = (),
                           request_id: Optional[str] = None, resolve_all: bool = False,
                           extra: Any = None, choice: Optional[str] = None,
                           admitted: bool = True) -> tuple[list[str], Optional[str]]:
    """The pending approvals ``resolve_gateway_approval`` would select (the one matching
    *request_id*, every one with *resolve_all*, else the oldest) and whether *actor_id* may
    answer them: ``(request_ids, None)``, or ``([], requester_name)`` for the first selected one
    they may not. Only the selected entries are checked, so another requester's queued approval
    never blocks this one. Resolving the returned ids (not "the oldest" again) keeps a refused
    entry that became the oldest in between from being answered unchecked."""
    from approval.gate import list_gateway_approval_authority

    pending = list_gateway_approval_authority(session_key)
    if request_id:
        pending = [p for p in pending if p.get("request_id") == request_id]
    elif not resolve_all:
        pending = pending[:1]
    commands = approval_commands(choice)
    for entry in pending:
        refused = _refusal(entry, actor_id, admin_ids, extra, commands, admitted)
        if refused is not None:
            return [], refused
    return [str(p.get("request_id")) for p in pending], None


def approval_refusal(session_key: str, actor_id: Any, *, admin_ids: Any = (),
                     request_id: Optional[str] = None, extra: Any = None,
                     choice: Optional[str] = None, admitted: bool = True) -> Optional[str]:
    """``None`` when *actor_id* may answer the approval a click resolves (the one matching
    *request_id*, else the oldest); otherwise the requester's display name for an "only X can
    answer this" reply. Nothing pending is never refused: the resolver then reports "nothing
    pending" exactly as before. Adapters pass their platform ``extra`` block instead of *admin_ids*,
    and the clicked *choice* so the slash floor checks that answer's own command."""
    return answerable_request_ids(session_key, actor_id, admin_ids=admin_ids,
                                  request_id=request_id, extra=extra, choice=choice, admitted=admitted)[1]


def approval_is_list_only(session_key: str, request_id: Optional[str]) -> bool:
    """True when the pending approval *request_id* was raised under ``approvals.approvers_only``,
    read from the policy pinned to that approval rather than today's config. Adapters use it to
    refuse silently: in peer-bot rooms a visible refusal can itself become another bot's input."""
    from approval.gate import list_gateway_approval_authority

    return bool(request_id) and any(
        entry.get("request_id") == request_id and entry.get("approvers_only") is True
        for entry in list_gateway_approval_authority(session_key)
    )


def _authority_refusal(authority: Any, actor_id: Any, admin_ids: Any, extra: Any,
                       commands: tuple[str, ...] = (), admitted: bool = True) -> Optional[str]:
    # An empty authority ({}) records no restriction: anyone admitted answers, as on main. An
    # unadmitted sender (``may_answer``'s ``admitted``) needs a recorded requester to match.
    if not authority or not isinstance(authority, dict):
        return None if admitted else _NO_REQUESTER
    return _refusal(authority, actor_id, admin_ids, extra, commands, admitted)


def slash_confirm_refusal(session_key: str, confirm_id: str, actor_id: Any, *, admin_ids: Any = (),
                          extra: Any = None, admitted: bool = True) -> Optional[str]:
    """:func:`approval_refusal` for the slash-command confirmation (``/reload mcp``) a click or typed
    reply would resolve: the same rule, read from the pending confirm, with the confirmed invocation's
    permission keys (``invocation_keys``) as the slash floor (answering runs it). Nothing pending (or
    another confirm id) is never refused: the resolver reports it as before."""
    from hermes_cli.commands import resolve_command
    from approval.slash_confirm import get_pending
    from gateway.slash_access import invocation_keys

    pending = get_pending(session_key) or {}
    if pending.get("confirm_id") != confirm_id:
        return None
    name, _, args = str(pending.get("command") or "").partition(" ")
    cmd_def = resolve_command(name)
    return _authority_refusal(pending.get("authority"), actor_id, admin_ids, extra,
                              invocation_keys(cmd_def.name, args) if cmd_def else (name.lstrip("/"),), admitted)


def clarify_refusal(clarify_id: str, actor_id: Any, *, admin_ids: Any = (),
                    extra: Any = None, admitted: bool = True) -> Optional[str]:
    """:func:`approval_refusal` for the agent's clarify question a tap (choice or "Other") answers."""
    from approval.clarify_gateway import get_pending

    pending = get_pending(clarify_id)
    if pending is None:
        return None
    return _authority_refusal(getattr(pending, "authority", None), actor_id, admin_ids, extra, (), admitted)


def refusal_text(requester: str) -> str:
    from agent.i18n import t

    if requester == _NO_REQUESTER:
        return t("gateway.exec_approval.not_requester_admins_only")
    if requester.startswith(_ADMIN_ONLY):
        return t("gateway.unauthorized.admin_only", command=requester[len(_ADMIN_ONLY):], suffix="").strip()
    return t("gateway.exec_approval.not_requester", requester=requester)


def opener_authority(event: Any) -> Optional[dict]:
    """Who may answer a picker card (``/model``, ``/reasoning``...) or the ``/update`` prompt *event*'s
    sender opened: the opener, or an admin of the chat scope (``allow_admin_from`` /
    ``group_allow_admin_from``), so a member refused an admin-gated command cannot apply an admin's
    open card instead, and nobody else's tap or typed text answers the opener's prompt.
    ``None`` (anyone admitted answers, as before) when the sender is unknown, e.g. a shared observed
    group whose route carries no user, so a card is never left with nobody able to answer it."""
    source = getattr(event, "source", None)
    actor = getattr(event, "user_id", None) or getattr(source, "user_id", None)
    if not actor:
        return None
    return {"requester_id": str(actor),
            "requester_name": str(getattr(event, "user_name", None) or getattr(source, "user_name", None) or actor),
            "chat_type": str(getattr(source, "chat_type", "") or ""), "approvers": []}


def picker_refusal(on_selected: Any, actor_id: Any, *, extra: Any = None) -> Optional[str]:
    """``None`` when *actor_id* may use the picker card whose selection callback is *on_selected*;
    otherwise the opener's name for :func:`refusal_text`. The gateway sets the opener's
    :func:`opener_authority` on the callback as ``prompt_authority``, so every adapter's picker
    state already carries it; a callback without one is never refused. Adapters pass their
    platform ``extra`` block (its admins answer any card of that chat scope)."""
    return _authority_refusal(getattr(on_selected, "prompt_authority", None), actor_id, (), extra)


def update_prompt_refusal(actor_id: Any, *, admin_ids: Iterable[str] = (), extra: Any = None) -> Optional[str]:
    """:func:`picker_refusal` for the pending ``/update`` Yes/No prompt: the authority ``/update``
    recorded in its pending marker. No marker or no authority in it is never refused."""
    import json

    from hermes_constants import get_process_hermes_home  # where /update wrote it (gateway.run._hermes_home)

    for name in (".update_pending.claimed.json", ".update_pending.json"):
        try:
            marker = json.loads((get_process_hermes_home() / name).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        return _authority_refusal(marker.get("authority") if isinstance(marker, dict) else None, actor_id, admin_ids, extra)
    return None
