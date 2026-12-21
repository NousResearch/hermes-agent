"""The answer side of an ``approval`` server request on the tui_gateway wire (TUI, hosted rooms).

``redacted`` is the request as it goes out; ``approval_answer`` turns a client's answer into the
optional fields ``resolve_gateway_approval`` takes."""


def deny_reason(answer: dict) -> dict:
    """``{"reason": ...}`` when the answer carries the user's typed deny reason (a Desktop folder/site
    card), else nothing: ``resolve_gateway_approval`` relays it to the agent in the BLOCKED message."""
    reason = answer.get("reason")
    return {"reason": reason} if isinstance(reason, str) and reason.strip() else {}


def approval_answer(answer: dict) -> dict:
    """The deny ``reason`` and, on a batched schedule card, ``include``: the 1-based jobs to keep. An
    absent ``include`` keeps every job on this wire; an empty list keeps none. Anything else raises
    ``ValueError`` before any approval is settled."""
    if "include" not in answer or answer["include"] is None:
        return deny_reason(answer)
    include = answer["include"]
    # A malformed selection is refused, never read as "every job" (a string) or "none" (string items).
    if not isinstance(include, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in include):
        raise ValueError("include must be a list of 1-based job numbers")
    return {**deny_reason(answer), "include": include}


def resolve_checked(gate, session_key: str, choice: str, *, resolve_all: bool = False, request_id=None, **answer) -> int:
    """*gate*'s ``resolve_gateway_approval`` for a client's answer, refusing first (``ValueError``, nothing
    settled) an approval whose ``include`` names a job the pending card does not list: never "the jobs the
    client never saw". *gate* is the caller's ``approval.gate`` module."""
    include = answer.get("include")
    if include is not None and choice != "deny":
        with gate._lock:
            queue = gate._gateway_queues.get(session_key) or []
            entry = gate._entry_for_request(session_key, request_id) if request_id else (queue[0] if queue else None)
        jobs = ((entry.data or {}).get("jobs") if entry is not None else None) or ()
        if entry is not None and any(not 1 <= i <= len(jobs) for i in include):  # no entry: nothing settles
            raise ValueError(f"this card lists jobs 1-{len(jobs)}; the answer named {sorted(include)}")
    return gate.resolve_gateway_approval(session_key, choice, resolve_all=resolve_all, request_id=request_id, **answer)


def redacted(payload: dict) -> dict:
    """``payload`` with every text a client renders redacted like the command: the description too
    (consent prompts carry MCP/vault text) and a batched schedule card's job rows (they quote the job's
    prompt, which can carry a credential)."""
    from gateway.run import _redact_approval_command
    payload.update({k: _redact_approval_command(payload[k])
                    for k in ("command", "description", "path", "host", "label", "risk", "why") if k in payload})
    if "effect" in payload:
        from tools.connectors.effects import redact_effect
        payload["effect"] = redact_effect(payload["effect"])
    if isinstance(payload.get("jobs"), list):
        payload["jobs"] = [{**job, **{k: _redact_approval_command(str(job.get(k) or "")) for k in ("name", "summary")}}
                           for job in payload["jobs"] if isinstance(job, dict)]
    return payload
