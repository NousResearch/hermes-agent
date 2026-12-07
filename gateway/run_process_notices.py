"""Gateway batching of background process completions."""

from gateway.stop_processes import process_notice_stopped


async def eligible_process_completions(entries):
    """Drop stopped results before they can become siblings in a normal wake."""
    eligible = []
    for item in entries:
        _text, evt, future = item
        if not await process_notice_stopped(evt.get("session_id")):
            eligible.append(item)
        elif not future.done():
            future.set_result(None)
    return eligible


def format_coalesced_process_completions(entries) -> str:
    """Build one bounded synthetic event from several redacted completions."""
    from gateway.run import _redact_gateway_user_facing_secrets
    lines = [
        f"[IMPORTANT: {len(entries)} background processes completed for this session.",
        "Treat these results as one completion batch and send at most one "
        "consolidated user-facing response.",
    ]
    shown = entries[:10]
    for _text, evt, _future in shown:
        session_id = str(evt.get("session_id") or "unknown")
        exit_code = evt.get("exit_code")
        reason = str(evt.get("completion_reason") or "exited")
        # Unconditional redaction floor. Redact BEFORE slicing to avoid exposing a fragment.
        output = _redact_gateway_user_facing_secrets(str(evt.get("output") or "")).strip()
        if len(output) > 800:
            output = f"[… truncated …]\n{output[-800:]}"
        lines.append(f"\n- {session_id}: exit_code={exit_code}, reason={reason}")
        if output:
            lines.append(output)
    omitted = len(entries) - len(shown)
    if omitted:
        lines.append(
            f"\n- … and {omitted} more completion(s); inspect them with "
            "the process tool if they affect the conclusion."
        )
    lines.append("If a result does not change the current conclusion, absorb it silently.]")
    return "\n".join(lines)