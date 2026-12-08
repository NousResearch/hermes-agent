"""Pure evaluation: bytes -> parsed layer -> measured -> effective document -> frozen.

The pipeline is the writer's ``_effective`` (user ``${VAR}`` expansion, managed overlay expanded
and model-canonicalized then merged on top, final model canon) through the same value functions
(``expand_env_refs``, ``overlay_managed_layer``, ``normalize_model_section``), fed from captured
env views and reporting notes as diagnostics instead of logs. Parsing is the writer's YAML policy
(``hermes_yaml.safe_load_observer``: safe_load's C-then-pure order and version handling, so values
equal the writer's, duplicate keys refused, instance-local warning containment; default writer
parsing unchanged).

Admitted document domain: str, int, bool, float, None, bytes, date/datetime; dict (incl. the
ordered dict ``!!omap`` builds), list, tuple (``!!pairs`` entries, compound keys), set. Anything
else is a typed refusal. :func:`measure` walks the tree iteratively before any recursion and
refuses cycles and documents over the budget, including the scalar text they reach through aliases.

Nothing raises out of :func:`parse_layer` or :func:`evaluate` for any input: a value the loader
cannot build, a value the value functions cannot process, a nesting the interpreter cannot recurse
into and ``${VAR}`` substitution past the byte budget are all typed refusals whose diagnostics
carry only an allowlisted code (exception text can quote the document, so it is dropped).
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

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
_TEXT = (str, bytes)
_CONTAINERS = (dict, list, tuple, set, frozenset)
_INVALID = {Layer.USER: Reason.USER_INVALID, Layer.MANAGED: Reason.MANAGED_INVALID}
_BUDGET_CODES = {Code.BYTES_EXCEEDED, Code.EXPANDED_BYTES_EXCEEDED, Code.NODES_EXCEEDED, Code.DEPTH_EXCEEDED,
                 Code.ALIASES_EXCEEDED}
_UNSUPPORTED_CODES = {Code.CYCLE, Code.UNSUPPORTED_TYPE, Code.UNSUPPORTED_VALUE}
_NOTE_CODES = {"unset": Code.ENV_REF_UNSET, "unset_bare": Code.ENV_REF_UNSET,
               "non_env_source": Code.ENV_REF_NON_ENV_SOURCE}


class _SubstitutionOverBudget(Exception):
    """Raised from inside the expansion once a layer's ``${VAR}`` substitutions pass the budget."""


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
    elif code in _UNSUPPORTED_CODES:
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
        return Parsed(hermes_yaml.safe_load_observer(text))
    except RecursionError:
        return refusal(Code.DEPTH_EXCEEDED, layer)
    except YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        line = mark.line + 1 if mark is not None else None
        column = mark.column + 1 if mark is not None else None
        code = Code.YAML_DUPLICATE_KEY if isinstance(exc, DuplicateKeyError) else Code.YAML_SYNTAX
        return refusal(code, layer, line=line, column=column)
    # A scalar or key the constructor cannot build (impossible date, bad !!int/!!bool, unhashable
    # compound key) raises ValueError/TypeError/KeyError/OverflowError whose text quotes the document.
    except Exception:  # health: allow BLE001 -- every construction failure is one typed refusal
        return refusal(Code.YAML_VALUE, layer)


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
    nodes = aliases = text = 0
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
            if isinstance(obj, _TEXT):  # every reach: a scalar alias is processed at each one
                text += len(obj)
                if text > budget.max_bytes:
                    return refusal(Code.EXPANDED_BYTES_EXCEEDED, layer)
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


def _collector(diagnostics: dict, layer: Layer) -> tuple[Callable[[EnvRefNote], None], Callable[[str, str], None]]:
    """Note callbacks adding to *diagnostics*, an insertion-ordered set: a note carries no position,
    so a repeated (code, layer, severity) adds nothing and the set stays bounded by the vocabulary."""
    def on_note(note: EnvRefNote) -> None:
        diagnostics.setdefault(Diagnostic(_NOTE_CODES[note.kind], layer, Severity.NOTE))

    def on_discarded(_key: str, _extra: str) -> None:
        diagnostics.setdefault(Diagnostic(Code.MODEL_KEY_DISCARDED, layer, Severity.NOTE))

    return on_note, on_discarded


def _metered(view: Mapping[str, str], max_bytes: int) -> Callable[[str], Optional[str]]:
    """``view.get`` that stops the expansion once the values it returned for one layer pass *max_bytes*."""
    inserted = 0

    def lookup(name: str) -> Optional[str]:
        nonlocal inserted
        value = view.get(name)
        if value is not None:
            inserted += len(value)
            if inserted > max_bytes:
                raise _SubstitutionOverBudget
        return value

    return lookup


def evaluate(user: dict, managed: dict, env: EnvInputs, budget: Budget) -> Evaluated | Unavailable:
    """The effective document of a user mapping and a managed mapping (``{}`` = no managed layer),
    frozen, with its notes; or the typed refusal of either layer. Never raises for any document."""
    for layer, doc in ((Layer.USER, user), (Layer.MANAGED, managed)):
        refused = measure(doc, budget, layer)
        if refused is not None:
            return refused
    diagnostics: dict[Diagnostic, None] = {}
    user_note, user_discard = _collector(diagnostics, Layer.USER)
    managed_note, managed_discard = _collector(diagnostics, Layer.MANAGED)
    layer = Layer.USER  # the layer the stage that fails is processing
    try:
        merged = expand_env_refs(user, _metered(env.user, budget.max_bytes), user_note)
        if managed:
            layer = Layer.MANAGED
            managed_expanded = normalize_model_section(
                expand_env_refs(managed, _metered(env.managed, budget.max_bytes), managed_note), managed_discard)
            merged = overlay_managed_layer(merged, managed_expanded)
            layer = Layer.USER
        document = freeze(normalize_model_section(merged, user_discard))
    except _SubstitutionOverBudget:
        return refusal(Code.EXPANDED_BYTES_EXCEEDED, layer)
    except RecursionError:  # only reachable with a max_depth deeper than the interpreter allows
        return refusal(Code.DEPTH_EXCEEDED, layer)
    # A value the canon cannot process (e.g. str() of a hex int past the digit limit); the text can
    # quote the document.
    except Exception:  # health: allow BLE001 -- every value-function failure is one typed refusal
        return refusal(Code.UNSUPPORTED_VALUE, layer)
    return Evaluated(document=document, diagnostics=tuple(diagnostics))
