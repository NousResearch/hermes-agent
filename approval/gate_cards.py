"""Payload helpers for the cards :mod:`approval.gate` puts in front of a person."""


def _kind_field(kind: str, jobs: list | None = None) -> dict:
    """The card fields: none for a command (its payload is unchanged), ``jobs`` only on a batched card."""
    return {**({} if kind == "command" else {"kind": kind}), **({"jobs": jobs} if jobs else {})}


def _kept_jobs(result: dict, jobs: list | None, include) -> dict:
    """An approved result, with the 1-based jobs a batched card's answer kept (``include``)."""
    if jobs and include is not None:
        result["include"] = sorted({int(i) for i in include if 1 <= int(i) <= len(jobs)})
    return result


def _gateway_command_prompt(command: str, description: str, pattern_key: str, pattern_keys: list[str],
                            *, one_shot: bool, allow_permanent: bool, runs_on: str | None,
                            smart_denied: bool, why: str | None = None, boundary: dict | None = None,
                            effect: dict | None = None, file_diff: dict | None = None,
                            yolo_waives: bool = False) -> dict:
    """Build display fields from already-redacted command and description."""
    # Smart DENY overrides are one-operation decisions, so the UI must not offer a
    # permanent or session scope.
    data = {
        "command": command, "pattern_key": pattern_key,
        "pattern_keys": pattern_keys, "description": description,
        "allow_permanent": allow_permanent,
        "allow_session": not one_shot,
        "allow_yolo": yolo_waives,
        "why": why, "effect": effect, **({"file_diff": file_diff} if file_diff else {}),
    }
    if runs_on:
        data["runs_on"] = runs_on
        if boundary:
            data["boundary"] = boundary
    if smart_denied:
        data["smart_denied"] = True
    return data
