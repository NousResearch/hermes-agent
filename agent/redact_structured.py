"""Structure-aware, fail-closed secret redaction."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from agent.redact_secret_sources import redact_secret_source_values
from agent.redact_vault_values import redact_registered_vault_values

_MASK = "***"
_SENTINEL = "[redaction-unverified]"
_CREDENTIAL_NAMES = frozenset({"jwt", "agent_key"})  # beside the names agent.redact and agent.redact_headers know
_SCHEMA_NAME_LISTS = frozenset({"dependentRequired", "dependencies"})  # JSON Schema: lists of field names, no values
_BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/]{1024,}={0,2}")

__all__ = ["mask_credential_fields", "omit_base64", "redact_structured"]


def _redact(text: str) -> str:
    from agent.redact import redact_sensitive_text

    return redact_sensitive_text(text, force=True)


def omit_base64(payload: Any) -> Any:
    """*payload* with long base64 runs (attached images, audio, video, also when an error echoes them) replaced
    by their length: a file written for debugging must not keep a copy of the user's media."""
    if isinstance(payload, dict):
        return {k: omit_base64(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [omit_base64(v) for v in payload]
    if isinstance(payload, str):
        return _BASE64_RUN_RE.sub(lambda m: f"[{len(m[0])} base64 characters omitted]", payload)
    return payload


def _names_a_credential(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    from agent.redact import is_secret_field_name
    from agent.redact_headers import SECRET_HEADER_NAME_LIST

    name = key.casefold()
    if name.endswith("s") and not name.endswith("tokens"):  # ``api_keys``; ``stop_tokens`` holds no credential
        key, name = key[:-1], name[:-1]
    return (name.endswith(("authorization", "cookie")) or (name.startswith("x-") and name.endswith("-key"))
            or name in _CREDENTIAL_NAMES or name in SECRET_HEADER_NAME_LIST or is_secret_field_name(key))


def mask_credential_fields(payload: Any) -> Any:
    """*payload* with every string under a credential name masked, also in a list. The text rules of
    :func:`redact_structured` see one string at a time, and a key without a known format looks like any other there.
    A dict under such a name keeps its shape: in a tool's schema ``password`` names a parameter."""
    if isinstance(payload, dict):
        return {k: v if k in _SCHEMA_NAME_LISTS else _mask_strings(v) if _names_a_credential(k) else mask_credential_fields(v)
                for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [mask_credential_fields(v) for v in payload]
    return payload


def _mask_strings(value: Any) -> Any:
    if isinstance(value, str):
        return _MASK if value else value
    if isinstance(value, (list, tuple)):
        return [_mask_strings(v) for v in value]
    return mask_credential_fields(value)


def redact_structured(payload: Any) -> Any:
    """Redact string leaves while preserving JSON-shaped structure."""
    walked = _walk(payload, key=None, hard=False)
    if _settled(walked):
        return walked

    masked = _walk(payload, key=None, hard=True)
    if _settled(masked):
        return masked

    if isinstance(payload, dict):
        return {"_redaction": _SENTINEL}
    if isinstance(payload, (list, tuple)):
        return [_SENTINEL]
    return _SENTINEL


def distinct_keys(keys: Iterable[Any], redacted: Iterable[Any]) -> list[Any]:
    """*redacted* with a counter added where two *keys* of one dict redact to the same text, so that
    masking never drops an entry. A key redaction left alone keeps its name; the counter says nothing
    about the original key."""
    pairs = list(zip(keys, redacted, strict=True))
    taken = {safe for key, safe in pairs if safe == key}
    counts: dict[Any, int] = {}
    names = []
    for key, safe in pairs:
        name = safe
        if safe != key:
            while name in taken:
                counts[safe] = counts.get(safe, 1) + 1
                name = f"{safe} ({counts[safe]})"
            taken.add(name)
        names.append(name)
    return names


def _walk(value: Any, key: Any, *, hard: bool, number_key: Any = None) -> Any:
    # number_key: the key a number is checked under. Items of a list/tuple (nested lists too) inherit
    # the key the list sits under, so {"api_keys": [918273645546372819]} is masked; strings stay keyless.
    if isinstance(value, dict):
        # Dictionary keys can themselves contain a credential (e.g. a token-indexed
        # tool argument). Keeping a raw key makes _settled fail even after every
        # value is masked, discarding otherwise safe siblings.
        safe_keys = [_redact_leaf(k, None) if isinstance(k, str) else k for k in value]
        result = {}
        for name, safe_key, item in zip(distinct_keys(value, safe_keys), safe_keys, value.values(), strict=True):
            number_key = _list_item_key(safe_key) if isinstance(item, (list, tuple)) else safe_key
            # The value follows the policy of the key itself, not of its numbered name.
            result[name] = _walk(item, safe_key, hard=hard, number_key=number_key)
        return result
    if isinstance(value, list):
        return [_walk(item, None, hard=hard, number_key=number_key) for item in value]
    if isinstance(value, tuple):
        return tuple(_walk(item, None, hard=hard, number_key=number_key) for item in value)
    if isinstance(value, str):
        return _MASK if hard else _redact_leaf(value, key)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _redact_number(value, number_key)
    return _MASK if hard else _redact_leaf(str(value), key)


def _list_item_key(key: Any) -> Any:
    # A list under a plural credential key holds that credential: {"api_keys": [918273645546372819]}.
    # Plural ``*tokens`` lists are token-id arrays (stop_tokens, input_tokens) and keep their numbers.
    if not isinstance(key, str) or not key.endswith(("s", "S")):
        return key
    from agent.redact import _is_numeric_secret_key

    singular = key[:-1]
    if singular.casefold().endswith("token") or not _is_numeric_secret_key(singular):
        return key
    return singular


def _redact_number(value: float, key: Any) -> Any:
    # YAML loads an all-digit credential (``api_key: 918273645546372819``) as an int. Mask it when the
    # text redactor masks its ``"key": n`` form, so numbers follow the string key policy; every other
    # number keeps its type. Both passes run this, because the hard pass keeps numbers too.
    try:
        literal = json.dumps(value)
    except ValueError:  # an int past sys.get_int_max_str_digits() has no text form to check or to emit
        return _MASK
    from agent.redact import _is_numeric_secret_key

    # Cheap checks first: the full text pass per number made number-heavy payloads ~2.6x slower. A
    # number equal to a registered exact secret takes the full pass too, or _settled rejects the
    # whole payload and its safe siblings with it.
    keyed = isinstance(key, str)
    if not (keyed and _is_numeric_secret_key(key)) and redact_secret_source_values(
            redact_registered_vault_values(literal)) == literal:
        return value
    field = (json.dumps(key, ensure_ascii=False) + ": " if keyed else "") + literal
    return value if _redact(field) == field else _MASK


def _redact_leaf(value: str, key: Any) -> str:
    # Keyless leaves (list/tuple items, a bare top-level string) are still
    # redacted as quoted JSON, the shape _settled sees: an unquoted
    # "DB_PASSWORD=..." leaf redacts to "DB_PASSWORD=***", whose closing
    # quote the env pattern swallows again on re-serialization, so the soft
    # pass never settles and the hard pass masks every sibling field.
    # ensure_ascii=False matches _settled: a \uXXXX escape ending in a letter
    # would hide a token glued to non-ASCII text from the leaf pass.
    prefix = "" if key is None else json.dumps(key, ensure_ascii=False) + ": "
    redacted = prefix + json.dumps(value, ensure_ascii=False)
    # One pass is not always a fixed point: a head/tail mask (sk-abc...wxyz) can be
    # masked again by another rule, and _settled checks with one more pass.
    for _ in range(4):
        leaf, redacted = redacted, _redact(redacted)
        if redacted == leaf:
            break
    if not redacted.startswith(prefix):
        return _MASK

    tail = redacted[len(prefix):]
    try:
        lifted = json.loads(tail)
    except (json.JSONDecodeError, TypeError, ValueError):
        return _MASK
    return lifted if isinstance(lifted, str) else _MASK


def _settled(payload: Any) -> bool:
    try:
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return False
    return _redact(serialized) == serialized
