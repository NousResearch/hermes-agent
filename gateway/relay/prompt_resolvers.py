"""Relay prompt-response resolvers: one per prompt kind (exec approval, slash confirm, clarify).

Each runs on the transport read loop with the adapter, the popped prompt state, the chosen option,
the chat id and the ack metadata; acks go through ``adapter._send_lifecycle_ack`` (fire-and-forget).
"""

from __future__ import annotations

from typing import Optional


def prompt_actor(adapter, event) -> dict:
    """Who answers *event*'s prompt press: the clicker, the bot-owning profile's answer policy, and
    whether the connector admitted the clicker (``admitted_authors``)."""
    from gateway.approval_actor import runner_answer_policy
    from gateway.relay.admitted_authors import answer_admitted

    # Identity first: this answer is consumed before handle_message, and without the transport
    # identity the admin lookup read the routed runtime profile instead of the bot-owning one.
    adapter._canonicalize(event.source)
    return {"actor_id": getattr(event.source, "user_id", ""), "admin_ids": runner_answer_policy(event.source),
            "admitted": answer_admitted(event)}


def prompt_refusal(state: dict, actor: dict, option_id: Optional[str] = None) -> Optional[str]:
    """The localized refusal when *actor* (``actor_id`` + ``admin_ids`` + ``admitted``) may not answer
    the pending prompt *state*, else None: the requester / approvers / admins rule of
    ``gateway.approval_actor``."""
    from gateway import approval_actor

    admitted = actor.get("admitted", True)
    session_key = str(state.get("session_key") or "")
    kind = state.get("kind")
    if kind == "exec_approval":
        requester = approval_actor.approval_refusal(session_key, actor["actor_id"], admin_ids=actor["admin_ids"],
                                                    request_id=state.get("request_id"), choice=option_id,
                                                    admitted=admitted)
    elif kind == "slash_confirm":
        requester = approval_actor.slash_confirm_refusal(session_key, str(state.get("confirm_id") or ""),
                                                         actor["actor_id"], admin_ids=actor["admin_ids"],
                                                         admitted=admitted)
    else:
        requester = approval_actor.clarify_refusal(str(state.get("clarify_id") or ""), actor["actor_id"],
                                                   admin_ids=actor["admin_ids"], admitted=admitted)
    return approval_actor.refusal_text(requester) if requester else None


async def resolve_exec_approval(adapter, state, option_id, chat_id, ack_meta) -> None:
    from gateway.relay import adapter as _relay
    from approval.gate import resolve_gateway_approval_card

    choice = option_id if option_id in _relay._EXEC_APPROVAL_LABELS else "deny"
    # The answerer's authority is rechecked against the entry this settles, in the same critical section.
    count = resolve_gateway_approval_card(str(state.get("session_key") or ""), choice, state.get("request_id"),
                                          **(state.get("actor") or {}))
    label = _relay._EXEC_APPROVAL_LABELS[choice] if count else "⌛ Approval expired — no command was waiting."
    # In-channel ack preserves the audit trail the native edit gives (the
    # connector's prompt message can't be edited cross-platform yet).
    adapter._send_lifecycle_ack(chat_id, label, ack_meta)
    if count:
        adapter.resume_typing_for_chat(chat_id)


async def resolve_slash_confirm(adapter, state, option_id, chat_id, ack_meta) -> None:
    from gateway.relay import adapter as _relay
    from approval import slash_confirm as slash_confirm_mod

    choice = option_id if option_id in _relay._SLASH_CONFIRM_LABELS else "cancel"
    result_text = await slash_confirm_mod.resolve(
        str(state.get("session_key") or ""), str(state.get("confirm_id") or ""), choice
    )
    adapter._send_lifecycle_ack(chat_id, _relay._SLASH_CONFIRM_LABELS[choice], ack_meta)
    if result_text:
        adapter._send_lifecycle_ack(chat_id, str(result_text), ack_meta)


async def resolve_clarify(adapter, state, option_id, chat_id, ack_meta) -> None:
    from approval.clarify_gateway import mark_awaiting_text, resolve_gateway_clarify

    clarify_id = str(state.get("clarify_id") or "")
    if option_id == "other":
        mark_awaiting_text(clarify_id)
        adapter._send_lifecycle_ack(chat_id, "✏️ Type your answer:", ack_meta)
        return
    choices = state.get("choices") or []
    try:
        idx = int(option_id[1:]) if option_id.startswith("c") else -1
    except ValueError:
        idx = -1
    if 0 <= idx < len(choices):
        # Bind to the owning session: a cross-session tap must not settle the prompt,
        # and the ✅ ack is written only when this session actually resolved it.
        if resolve_gateway_clarify(
            clarify_id, str(choices[idx]), session_key=str(state.get("session_key") or "")
        ):
            adapter._send_lifecycle_ack(chat_id, f"✅ {choices[idx]}", ack_meta)
    else:
        # Unmappable option: flip to text capture (never dead-end a clarify).
        mark_awaiting_text(clarify_id)


# prompt kind -> resolver (order-independent: kinds are distinct keys).
PROMPT_RESOLVERS = {
    "exec_approval": resolve_exec_approval,
    "slash_confirm": resolve_slash_confirm,
    "clarify": resolve_clarify,
}
