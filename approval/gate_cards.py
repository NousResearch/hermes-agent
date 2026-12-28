"""Payload helpers for the cards :mod:`approval.gate` puts in front of a person."""


def _kind_field(kind: str, jobs: list | None = None, card: dict | None = None) -> dict:
    """The card fields: none for a command (its payload is unchanged), ``jobs`` only on a batched card.
    ``card`` is the generic diff card payload (metadata and change fields) when the caller supplies one."""
    return {**({} if kind == "command" else {"kind": kind}), **({"jobs": jobs} if jobs else {}),
            **({"card": card} if card else {})}


def _kept_jobs(result: dict, jobs: list | None, include) -> dict:
    """An approved result, with the 1-based jobs a batched card's answer kept (``include``)."""
    if jobs and include is not None:
        result["include"] = sorted({int(i) for i in include if 1 <= int(i) <= len(jobs)})
    return result
