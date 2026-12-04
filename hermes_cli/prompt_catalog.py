"""Declarative prompt catalog — the ``/prompts`` slash command (ported from AFFiNE's built-in
prompts catalog + slash actions).

Each prompt is a YAML file under ``<hermes_home>/prompts/*.yaml``::

    name: review-pr
    description: Review a PR and propose inline comments
    route: some-model-route        # optional, reserved: shown by `show`, not applied yet
    params:
      - name: repo
        type: string               # string | int | float | bool | enum
        required: true
        description: owner/repo
      - name: pr
        type: int
        required: true
      - name: focus
        type: enum
        enum: [code, tests, docs]
        default: code
    template: |
      Review PR #{{pr}} in {{repo}} ...

``/prompts run <name> k=v ...`` (positional args fill params following the declaration
sequence) renders the template and queues it as the next agent turn via
``_pending_agent_seed``. Builtins available in every template:
``{{date}} {{time}} {{datetime}} {{timezone}} {{language}}``.

Fail-closed by design: a missing required param, a bad type/enum value, or an unknown
``{{var}}`` raises :class:`PromptUsageError` with a usage line — the catalog never produces an
empty or partial prompt. A malformed YAML file is skipped with a recorded error and never
breaks the CLI.
"""

from __future__ import annotations

import locale
import os
import re
import shlex
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from hermes_yaml import safe_load as _yaml_safe_load

from hermes_constants import get_hermes_home

PROMPTS_DIR_NAME = "prompts"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_KV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PARAM_TYPES = {"string", "int", "float", "bool", "enum"}


class PromptUsageError(ValueError):
    """Raised when a prompt cannot be rendered; ``usage`` carries the /prompts usage line."""

    def __init__(self, message: str, usage: str = ""):
        super().__init__(message)
        self.usage = usage


@dataclass
class PromptParam:
    name: str
    type: str = "string"
    required: bool = False
    default: Any = None
    enum: list[str] = field(default_factory=list)
    description: str = ""


@dataclass
class PromptSpec:
    name: str
    description: str
    template: str
    params: list[PromptParam]
    route: str = ""
    source: str = ""


def prompts_dir() -> Path:
    """Directory holding the profile's ``*.yaml`` prompt definitions."""
    return Path(get_hermes_home()) / PROMPTS_DIR_NAME


def builtin_values() -> dict[str, str]:
    """Template builtins resolved fresh on every render."""
    now = datetime.now().astimezone()
    loc = locale.getdefaultlocale() or ("en",)
    lang = (os.environ.get("HERMES_LANG") or loc[0] or "en").split("_")[0].split(".")[0]
    return {
        "date": now.date().isoformat(),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": str(now.tzinfo),
        "language": lang,
    }


def _coerce(param: PromptParam, raw: str) -> Any:
    t = param.type
    if t == "string":
        return raw
    if t == "int":
        try:
            return int(raw)
        except ValueError:
            raise PromptUsageError(f"param '{param.name}' expects an int, got {raw!r}") from None
    if t == "float":
        try:
            return float(raw)
        except ValueError:
            raise PromptUsageError(f"param '{param.name}' expects a float, got {raw!r}") from None
    if t == "bool":
        v = raw.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
        raise PromptUsageError(f"param '{param.name}' expects a bool, got {raw!r}")
    if t == "enum":
        if raw not in param.enum:
            raise PromptUsageError(
                f"param '{param.name}' must be one of {param.enum}, got {raw!r}")
        return raw
    raise PromptUsageError(f"param '{param.name}' has unknown type {t!r}")


def _parse_spec(data: Any, source: str) -> PromptSpec:
    if not isinstance(data, dict):
        raise PromptUsageError(f"{source}: top level must be a mapping")
    name = str(data.get("name") or Path(source).stem).strip().lower()
    if not _NAME_RE.match(name):
        raise PromptUsageError(f"{source}: invalid prompt name {name!r}")
    template = data.get("template")
    if not isinstance(template, str) or not template.strip():
        raise PromptUsageError(f"{source}: 'template' must be a non-empty string")
    raw_params = data.get("params") or []
    if not isinstance(raw_params, list):
        raise PromptUsageError(f"{source}: 'params' must be a list")
    params: list[PromptParam] = []
    seen: set[str] = set()
    for i, rp in enumerate(raw_params):
        if not isinstance(rp, dict) or not rp.get("name"):
            raise PromptUsageError(f"{source}: params[{i}] needs a 'name'")
        pname = str(rp["name"])
        if pname in seen:
            raise PromptUsageError(f"{source}: duplicate param {pname!r}")
        seen.add(pname)
        ptype = str(rp.get("type", "string"))
        if ptype not in _PARAM_TYPES:
            raise PromptUsageError(f"{source}: param {pname!r} has unknown type {ptype!r}")
        enum = [str(e) for e in (rp.get("enum") or [])]
        if ptype == "enum" and not enum:
            raise PromptUsageError(f"{source}: enum param {pname!r} needs a non-empty 'enum'")
        params.append(PromptParam(
            name=pname,
            type=ptype,
            required=bool(rp.get("required", False)),
            default=rp.get("default"),
            enum=enum,
            description=str(rp.get("description", "")),
        ))
    return PromptSpec(
        name=name,
        description=str(data.get("description", "")),
        template=template,
        params=params,
        route=str(data.get("route") or ""),
        source=source,
    )


def load_catalog(directory: Path | None = None) -> tuple[dict[str, PromptSpec], list[str]]:
    """Load every ``*.yaml``/``*.yml`` in the prompts dir. Returns ``(specs, errors)``;
    malformed files land in ``errors`` and are skipped — never raised."""
    d = Path(directory) if directory is not None else prompts_dir()
    specs: dict[str, PromptSpec] = {}
    errors: list[str] = []
    if not d.is_dir():
        return specs, errors
    for fp in sorted(d.glob("*.y*ml")):
        try:
            data = _yaml_safe_load(fp.read_text(encoding="utf-8"))
            spec = _parse_spec(data, str(fp))
        except PromptUsageError as exc:
            errors.append(str(exc))
            continue
        except Exception as exc:  # malformed YAML, unreadable file, ...
            errors.append(f"{fp}: {exc}")
            continue
        specs[spec.name] = spec
    return specs, errors


def usage_line(spec: PromptSpec) -> str:
    parts = [f"/prompts run {spec.name}"]
    for p in spec.params:
        hint = "|".join(p.enum) if p.type == "enum" else p.type
        if p.required and p.default is None:
            parts.append(f"<{p.name}:{hint}>")
        else:
            dflt = "" if p.default is None else str(p.default)
            parts.append(f"[{p.name}:{hint}={dflt}]")
    return " ".join(parts)


def parse_args(spec: PromptSpec, raw: str) -> dict[str, Any]:
    """Parse ``k=v`` pairs (shlex-quoted) plus positional values in declaration sequence."""
    values: dict[str, str] = {}
    positionals: list[str] = []
    for tok in shlex.split(raw or ""):
        if _KV_RE.match(tok):
            k, _, v = tok.partition("=")
            values[k] = v
        else:
            positionals.append(tok)
    known = {p.name for p in spec.params}
    for k in values:
        if k not in known:
            raise PromptUsageError(
                f"unknown param {k!r} for prompt '{spec.name}'", usage_line(spec))
    # Positional fill: declaration sequence, every param without a k=v pair.
    pending = [p for p in spec.params if p.name not in values]
    if len(positionals) > len(pending):
        raise PromptUsageError(
            f"too many positional args for prompt '{spec.name}'", usage_line(spec))
    for p, raw_v in zip(pending, positionals):
        values[p.name] = raw_v
    out: dict[str, Any] = {}
    for p in spec.params:
        if p.name in values:
            out[p.name] = _coerce(p, values[p.name])
        elif p.default is not None:
            out[p.name] = _coerce(p, str(p.default))
        elif p.required:
            raise PromptUsageError(
                f"missing required param '{p.name}' for prompt '{spec.name}'",
                usage_line(spec))
        # optional without default and without a value: simply absent from the template
    return out


def render(spec: PromptSpec, values: dict[str, Any]) -> str:
    """Substitute ``{{var}}`` placeholders; unknown variables fail closed."""
    env = {**builtin_values(), **{k: str(v) for k, v in values.items()}}

    def _sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in env:
            raise PromptUsageError(
                f"unknown template variable {{{{{key}}}}} in prompt '{spec.name}'",
                usage_line(spec))
        return env[key]

    return _VAR_RE.sub(_sub, spec.template)
