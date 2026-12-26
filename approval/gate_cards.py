"""Card fields for the approval gate (moved out of approval.gate to stay under its line cap)."""


from typing import Optional

def _gateway_command_prompt(command: str, description: str, pattern_key: str, pattern_keys: list[str],
                            *, one_shot: bool, allow_permanent: bool, runs_on: str | None,
                            smart_denied: bool, why: str | None = None, boundary: dict | None = None,
                            effect: dict | None = None) -> dict:
    """Build display fields from already-redacted command and description."""
    # Smart DENY overrides are one-operation decisions, so the UI must not offer a
    # permanent or session scope.
    data = {
        "command": command, "pattern_key": pattern_key,
        "pattern_keys": pattern_keys, "description": description,
        "allow_permanent": allow_permanent,
        "allow_session": not one_shot,
        "why": why, "effect": effect,  # effect: what a connector call will do (tools/connectors/effects.py)
    }
    if runs_on:
        data["runs_on"] = runs_on
        if boundary:
            data["boundary"] = boundary
    if smart_denied:
        data["smart_denied"] = True
    return data


def _kind_field(kind: str, jobs: Optional[list] = None) -> dict:
    """The card fields: none for a command (its payload is unchanged), ``jobs`` only on a batched card."""
    return {**({} if kind == "command" else {"kind": kind}), **({"jobs": jobs} if jobs else {})}


def _kept_jobs(result: dict, jobs: Optional[list], include) -> dict:
    """An approved result, with the 1-based jobs a batched card's answer kept (``include``)."""
    if jobs and include is not None:
        result["include"] = sorted({int(i) for i in include if 1 <= int(i) <= len(jobs)})
    return result
