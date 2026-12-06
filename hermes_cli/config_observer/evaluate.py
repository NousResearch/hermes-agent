"""Pure evaluation: bytes -> parsed layer -> measured -> effective document -> frozen.

The pipeline is the writer's ``_effective`` (user ``${VAR}`` expansion, managed overlay expanded
and model-canonicalized then merged on top, final model canon) through the same value functions
(``expand_env_refs``, ``overlay_managed_layer``, ``normalize_model_section``), fed from captured
env views and reporting notes as diagnostics instead of logs. Parsing is the shared YAML 1.1
policy (``hermes_yaml.safe_load``: duplicate keys refused).

Admitted document domain: str, int, bool, float, None, bytes, date/datetime; dict (incl. the
ordered dict ``!!omap`` builds), list, tuple (``!!pairs`` entries, compound keys), set. Anything
else is a typed refusal. :func:`measure` walks the tree iteratively before any recursion and
refuses cycles and documents over the budget.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

import hermes_yaml
from ruamel.yaml.constructor import DuplicateKeyError
from ruamel.yaml.error import YAMLError

from hermes_cli.config_env_refs import EnvRefNote, expand_env_refs
from hermes_cli.config_model_section import normalize_model_section
from hermes_cli.config_observer.model import (
    Budget, Code, Diagnostic, Layer, Reason, Severity, Unavailable, freeze)
from hermes_cli.managed_scope import overlay_managed_layer

if TYPE_CHECKING:
    from hermes_cli.config_observer.inputs import EnvInputs

_SCALARS = (str, int, float, bytes, datetime.date, type(None))  # bool <: int, datetime <: date
_CONTAINERS = (dict, list, tuple, set, frozenset)
_INVALID = {Layer.USER: Reason.USER_INVALID, Layer.MANAGED: Reason.MANAGED_INVALID}
_BUDGET_CODES = {Code.BYTES_EXCEEDED, Code.NODES_EXCEEDED, Code.DEPTH_EXCEEDED, Code.ALIASES_EXCEEDED}
_NOTE_CODES = {"unset": Code.ENV_REF_UNSET, "unset_bare": Code.ENV_REF_UNSET,
               "non_env_source": Code.ENV_REF_NON_ENV_SOURCE}


@dataclass(frozen=True)
class Parsed:
    root: Any


@dataclass(frozen=True)
class Evaluated:
    document: Any
    diagnostics: tuple


def refusal(code: Code, layer: Layer, *, line: Optional[int] = None, column: Optional[int] = None) -> Unavailable:
    """The ``Unavailable`` for one fatal diagnostic, with the reason its code and layer imply."""
    if code in _BUDGET_CODES:
        reason = Reason.BUDGET_EXCEEDED
    elif code in (Code.CYCLE, Code.UNSUPPORTED_TYPE):
        reason = Reason.UNSUPPORTED_DOCUMENT
    else:
        reason = _INVALID.get(layer, Reason.UNSUPPORTED_DOCUMENT)
    return Unavailable(reason, (Diagnostic(code, layer, Severity.ERROR, line, column),))


def parse_layer(data: bytes, layer: Layer, budget: Budget) -> Parsed | Unavailable:
    """Decode (UTF-8, optional BOM, as the writer opens config files) and parse one layer."""
    if len(data) > budget.max_bytes:
        return refusal(Code.BYTES_EXCEEDED, layer)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return refusal(Code.ENCODING, layer)
    try:
        return Parsed(hermes_yaml.safe_load(text))
    except RecursionError:
        return refusal(Code.DEPTH_EXCEEDED, layer)
    except YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        line = mark.line + 1 if mark is not None else None
        column = mark.column + 1 if mark is not None else None
        code = Code.YAML_DUPLICATE_KEY if isinstance(exc, DuplicateKeyError) else Code.YAML_SYNTAX
        return refusal(code, layer, line=line, column=column)


def _children(obj: Any):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield value
    else:
        yield from obj


def measure(doc: Any, budget: Budget, layer: Layer) -> Optional[Unavailable]:
    """None when *doc* is within *budget* and the domain, else the typed refusal. Iterative: a
    cycle (a container inside itself) is found before anything recurses into it."""
    nodes = aliases = 0
    seen: set[int] = set()
    on_path: set[int] = set()
    stack: list[tuple[Any, int, bool]] = [(doc, 1, False)]
    while stack:
        obj, depth, leaving = stack.pop()
        if leaving:
            on_path.discard(id(obj))
            continue
        nodes += 1
        if nodes > budget.max_nodes:
            return refusal(Code.NODES_EXCEEDED, layer)
        if depth > budget.max_depth:
            return refusal(Code.DEPTH_EXCEEDED, layer)
        if isinstance(obj, _SCALARS):
            continue
        if not isinstance(obj, _CONTAINERS):
            return refusal(Code.UNSUPPORTED_TYPE, layer)
        oid = id(obj)
        if oid in on_path:
            return refusal(Code.CYCLE, layer)
        if oid in seen:
            aliases += 1
            if aliases > budget.max_aliases:
                return refusal(Code.ALIASES_EXCEEDED, layer)
        seen.add(oid)
        on_path.add(oid)
        stack.append((obj, depth, True))
        stack.extend((child, depth + 1, False) for child in _children(obj))
    return None


def _collector(diagnostics: list, layer: Layer) -> tuple[Callable[[EnvRefNote], None], Callable[[str, str], None]]:
    def on_note(note: EnvRefNote) -> None:
        diagnostics.append(Diagnostic(_NOTE_CODES[note.kind], layer, Severity.NOTE))

    def on_discarded(_key: str, _extra: str) -> None:
        diagnostics.append(Diagnostic(Code.MODEL_KEY_DISCARDED, layer, Severity.NOTE))

    return on_note, on_discarded


def evaluate(user: dict, managed: dict, env: EnvInputs, budget: Budget) -> Evaluated | Unavailable:
    """The effective document of a user mapping and a managed mapping (``{}`` = no managed layer),
    frozen, with its notes; or the typed refusal of either layer."""
    for layer, doc in ((Layer.USER, user), (Layer.MANAGED, managed)):
        refused = measure(doc, budget, layer)
        if refused is not None:
            return refused
    diagnostics: list[Diagnostic] = []
    user_note, user_discard = _collector(diagnostics, Layer.USER)
    managed_note, managed_discard = _collector(diagnostics, Layer.MANAGED)
    try:
        merged = expand_env_refs(user, env.user.get, user_note)
        if managed:
            managed_expanded = normalize_model_section(expand_env_refs(managed, env.managed.get, managed_note),
                                                       managed_discard)
            merged = overlay_managed_layer(merged, managed_expanded)
        document = freeze(normalize_model_section(merged, user_discard))
    except RecursionError:  # only reachable with a max_depth deeper than the interpreter allows
        return refusal(Code.DEPTH_EXCEEDED, Layer.USER)
    return Evaluated(document=document, diagnostics=tuple(diagnostics))
