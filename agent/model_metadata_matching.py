"""Match local model catalog entries without ordering-dependent alias precedence."""

from typing import Any


def _model_id_matches(candidate_id: str, lookup_model: str) -> bool:
    """Exact match, or ``publisher/slug`` (LM Studio native ids) whose slug equals the configured name."""
    return candidate_id == lookup_model or ("/" in candidate_id and candidate_id.rsplit("/", 1)[1] == lookup_model)


def matching_local_model_entries(entries: object, model: str, id_fields: tuple[str, ...] = ("id",)) -> list[dict[str, Any]]:
    """Exact IDs take precedence across the catalog; suffix aliases are only a fallback.

    In particular, an earlier ``publisher/model`` must not replace the context of an exact ``model``
    entry during cache reconciliation (#181695), even if the exact entry has no context metadata.
    """
    exact, aliases = [], []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        ids = [value for field in id_fields if isinstance(value := entry.get(field), str)]
        if model in ids:
            exact.append(entry)
        elif any(_model_id_matches(value, model) for value in ids):
            aliases.append(entry)
    return exact or aliases
