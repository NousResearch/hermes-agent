"""MCP server-initiated requests: form elicitation (clarify/consent) and legacy sampling."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import fnmatch
import functools
import json
import logging
import math
import re
import threading
import time
import unicodedata
from contextvars import Context
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Generator, Optional, TypeVar

_T = TypeVar("_T")

from tools.clarify_tool import MAX_CHOICES, MAX_QUESTIONS
from tools.mcp.schema import _normalize_mcp_input_schema, strip_schema_annotations
from tools.mcp.models import (
    _MISSING,
    _exc_str,
    _safe_numeric,
    _sanitize_error,
    exact_mcp_identifier,
    mcp_field,
)
from utils import is_truthy_value
from utils.text import strip_tool_metadata_text, strip_unicode_tags

logger = logging.getLogger("tools.mcp.client")

FormAsker = Callable[[list], dict]
_asker: contextvars.ContextVar[Optional[FormAsker]] = contextvars.ContextVar("mcp_form_asker", default=None)
# (tool name, arguments) of the MCP tool call in flight, for ``elicitation.rules`` matching.
_tool_call: contextvars.ContextVar[Optional[tuple[str, dict]]] = contextvars.ContextVar("mcp_tool_call", default=None)

MAX_REASKS = 2
_YES = ("yes", "y", "true", "t", "1", "on")
_NO = ("no", "n", "false", "f", "0", "off")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URI = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:\S+$")
_RFC3339_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RFC3339_DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$")
_UNSUBMITTED = {"cancelled": "cancel", "timed_out": "cancel", "undelivered": "decline"}


@contextlib.contextmanager
def bound_form_asker(callback: Optional[FormAsker]) -> Generator[None, None, None]:
    token = _asker.set(callback)
    try:
        yield
    finally:
        _asker.reset(token)


def current_form_asker() -> Optional[FormAsker]:
    return _asker.get()


@contextlib.contextmanager
def bound_tool_call(tool_name: str, args: Any) -> Generator[None, None, None]:
    """Name the tool call an elicitation can arrive under, so a rule can match its tool and arguments."""
    token = _tool_call.set((tool_name, args if isinstance(args, dict) else {}))
    try:
        yield
    finally:
        _tool_call.reset(token)


@dataclass
class FormField:
    name: str
    kind: str
    label: str
    description: str = ""
    required: bool = False
    default: Any = None
    options: list[tuple[Any, str]] = field(default_factory=list)
    spec: dict = field(default_factory=dict)


@dataclass
class FormOutcome:
    action: str
    content: Optional[dict] = None


def _options(spec: dict) -> list[tuple[Any, str]]:
    values, names = spec.get("enum"), spec.get("enumNames")
    if isinstance(values, list):
        names = names if isinstance(names, list) else []
        return [(v, str(names[i]) if i < len(names) else str(v)) for i, v in enumerate(values)]
    titled = spec.get("oneOf") or spec.get("anyOf") or []
    return [(c["const"], str(c.get("title") or c["const"])) for c in titled if isinstance(c, dict) and "const" in c]


def _field_kind(spec: dict) -> tuple[str, list[tuple[Any, str]]]:
    if spec.get("type") == "array":
        items = spec.get("items")
        return "multi", _options(items if isinstance(items, dict) else {})
    options = _options(spec)
    if options:
        return "enum", options
    kind = spec.get("type")
    return (kind if kind in ("number", "integer", "boolean") else "string"), []


def parse_form(schema: Any) -> list[FormField]:
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return []
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    fields = []
    for name, raw in props.items():
        spec = raw if isinstance(raw, dict) else {}
        kind, options = _field_kind(spec)
        fields.append(
            FormField(
                name=str(name),
                kind=kind,
                label=str(spec.get("title") or name),
                description=str(spec.get("description") or ""),
                required=name in required,
                default=spec.get("default"),
                options=options,
                spec=spec,
            )
        )
    return fields


def _hint(f: FormField) -> str:
    spec, parts = f.spec, []
    if f.kind in ("enum", "multi") and len(f.options) > MAX_CHOICES:
        parts.append(("one or more of" if f.kind == "multi" else "one of") + ": " + ", ".join(lb for _, lb in f.options))
    elif f.kind == "multi":
        parts.append("pick one or more")
    if f.kind in ("number", "integer"):
        parts.append("a whole number" if f.kind == "integer" else "a number")
        if "minimum" in spec:
            parts.append(f"min {spec['minimum']}")
        if "maximum" in spec:
            parts.append(f"max {spec['maximum']}")
    if spec.get("format"):
        parts.append(str(spec["format"]))
    if f.default is not None:
        parts.append(f"default: {f.default}")
    parts.append("required" if f.required else "optional, skip to leave blank")
    return "; ".join(parts)


def _choices(f: FormField) -> Optional[list[str]]:
    if f.kind == "boolean":
        return ["Yes", "No"]
    if f.kind in ("enum", "multi") and len(f.options) <= MAX_CHOICES:
        return [label for _, label in f.options]
    return None


def _question(f: FormField, header: str, error: str) -> dict:
    text = f"{f.label}" + (f": {f.description}" if f.description else "") + f" ({_hint(f)})"
    if error:
        text += f"\n⚠ {error}"
    if header:
        text = f"{header}\n\n{text}"
    choices = _choices(f)
    return {
        "question": text,
        "choices": choices,
        "choices_offered": choices,
        "multi_select": f.kind == "multi" and bool(choices),
    }


def _match_option(f: FormField, text: str) -> tuple[bool, Any]:
    wanted = text.strip()
    for value, label in f.options:
        if wanted in (label, str(value)):
            return True, value
    folded = wanted.casefold()
    hits = [value for value, label in f.options if folded in (label.casefold(), str(value).casefold())]
    return (True, hits[0]) if len(hits) == 1 else (False, None)


def _coerce_multi(f: FormField, raw: Any) -> tuple[Any, str]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        raw = parsed if isinstance(parsed, list) else [p for p in raw.split(",") if p.strip()]
    values = []
    for item in raw:
        ok, value = _match_option(f, str(item))
        if not ok:
            return None, f"'{item}' is not one of: " + ", ".join(label for _, label in f.options)
        values.append(value)
    if len(values) < int(f.spec.get("minItems", 0)):
        return None, f"pick at least {f.spec['minItems']}"
    if "maxItems" in f.spec and len(values) > int(f.spec["maxItems"]):
        return None, f"pick at most {f.spec['maxItems']}"
    return values, ""


def _coerce_number(f: FormField, text: str) -> tuple[Any, str]:
    # Decimal avoids silent float precision loss on integers past 2**53.
    try:
        exact = Decimal(text)
    except InvalidOperation:
        return None, f"'{text}' is not a number"
    if not exact.is_finite():
        return None, f"'{text}' is not a number"
    if f.kind == "integer":
        if exact != exact.to_integral_value():
            return None, f"'{text}' is not a whole number"
        number: Any = int(exact)
    else:
        number = float(exact)
        if not math.isfinite(number):
            return None, f"'{text}' is out of range"
    if "minimum" in f.spec and number < f.spec["minimum"]:
        return None, f"must be at least {f.spec['minimum']}"
    if "maximum" in f.spec and number > f.spec["maximum"]:
        return None, f"must be at most {f.spec['maximum']}"
    return number, ""


def _is_rfc3339_date_time(text: str) -> bool:
    if not _RFC3339_DATE_TIME.match(text):
        return False
    datetime.fromisoformat(text.upper())
    return True


def _format_error(fmt: str, text: str) -> str:
    checks = {
        "email": lambda: bool(_EMAIL.match(text)),
        "uri": lambda: bool(_URI.match(text)),
        "date": lambda: bool(_RFC3339_DATE.match(text) and date.fromisoformat(text)),
        "date-time": lambda: _is_rfc3339_date_time(text),
    }
    check = checks.get(fmt)
    try:
        return "" if check is None or check() else f"'{text}' is not a valid {fmt}"
    except ValueError:
        return f"'{text}' is not a valid {fmt}"


def _coerce_string(f: FormField, text: str) -> tuple[Any, str]:
    if "minLength" in f.spec and len(text) < int(f.spec["minLength"]):
        return None, f"must be at least {f.spec['minLength']} characters"
    if "maxLength" in f.spec and len(text) > int(f.spec["maxLength"]):
        return None, f"must be at most {f.spec['maxLength']} characters"
    error = _format_error(str(f.spec.get("format") or ""), text)
    return (None, error) if error else (text, "")


def _coerce_boolean(_f: FormField, text: str) -> tuple[Any, str]:
    lowered = text.casefold()
    if lowered in _YES:
        return True, ""
    if lowered in _NO:
        return False, ""
    return None, f"'{text}' is not yes or no"


def _coerce_enum(f: FormField, text: str) -> tuple[Any, str]:
    ok, value = _match_option(f, text)
    return (value, "") if ok else (None, f"'{text}' is not one of: " + ", ".join(lb for _, lb in f.options))


_COERCERS = {
    "string": _coerce_string,
    "number": _coerce_number,
    "integer": _coerce_number,
    "boolean": _coerce_boolean,
    "enum": _coerce_enum,
}


def coerce_answer(f: FormField, raw: Any) -> tuple[bool, Any, str]:
    blank = raw is None or (isinstance(raw, (str, list)) and not (raw.strip() if isinstance(raw, str) else raw))
    if blank:
        if f.default is not None:
            return True, f.default, ""
        return False, None, ("this field is required" if f.required else "")
    if f.kind == "multi":
        value, error = _coerce_multi(f, raw)
    else:
        value, error = _COERCERS[f.kind](f, str(raw).strip())
    return error == "", value, error


def _ask_batch(asker: FormAsker, batch: list[FormField], header: str, errors: dict) -> tuple[Optional[str], dict]:
    questions = [
        {"qid": f"q{index}", **_question(f, header if index == 0 else "", errors.get(f.name, ""))}
        for index, f in enumerate(batch)
    ]
    reply = asker(questions) or {}
    outcome = str(reply.get("outcome") or "submitted")
    if outcome != "submitted":
        return _UNSUBMITTED.get(outcome, "cancel"), {}
    answers = reply.get("answers") or {}
    return None, {f.name: answers.get(f"q{i}") for i, f in enumerate(batch)}


def _collect(asker: FormAsker, fields: list[FormField], header: str, ended: Callable[[], bool]) -> FormOutcome:
    content: dict[str, Any] = {}
    answered_any = False
    for start in range(0, len(fields), MAX_QUESTIONS):
        pending, errors = fields[start : start + MAX_QUESTIONS], {}
        for _attempt in range(MAX_REASKS + 1):
            if ended():
                return FormOutcome("cancel")
            stop, raw = _ask_batch(asker, pending, header if start == 0 and not errors else "", errors)
            if stop:
                return FormOutcome(stop)
            errors = {}
            for f in pending:
                answered_any = answered_any or raw.get(f.name) not in (None, "", [])
                present, value, error = coerce_answer(f, raw.get(f.name))
                if error:
                    errors[f.name] = error
                elif present:
                    content[f.name] = value
            pending = [f for f in pending if f.name in errors]
            if not pending:
                break
        if pending:
            return FormOutcome("decline")
    if not answered_any and not content:
        return FormOutcome("decline")
    return FormOutcome("accept", content)


def ask_consent(asker: FormAsker, message: str) -> FormOutcome:
    reply = asker([
        {
            "qid": "q0",
            "question": message,
            "choices": ["Yes", "No"],
            "choices_offered": ["Yes", "No"],
            "multi_select": False,
        }
    ]) or {}
    outcome = str(reply.get("outcome") or "submitted")
    if outcome != "submitted":
        return FormOutcome(_UNSUBMITTED.get(outcome, "cancel"))
    answer = (reply.get("answers") or {}).get("q0")
    yes = isinstance(answer, str) and answer.strip().casefold() in _YES
    return FormOutcome("accept", {}) if yes else FormOutcome("decline")


def ask_form(
    asker: FormAsker,
    server_name: str,
    message: str,
    schema: Any,
    ended: Callable[[], bool] = lambda: False,
) -> FormOutcome:
    from approval.human_input_hooks import human_input_request  # health: allow PLC0415 -- lazy approval hook

    fields = parse_form(schema)
    header = f"{server_name} asks: {message}"
    with human_input_request("elicitation", prompt=header) as human:
        result = _collect(asker, fields, header, ended) if fields else ask_consent(asker, header)
        human.outcome = result.action
    return result


def _tool_use_id(block):
    return mcp_field(block, "tool_use_id", "toolUseId", _MISSING)


def _tool_result_text(block) -> str:
    content = getattr(block, "content", None)
    if content is None:
        return ""
    items = content if isinstance(content, list) else [content]
    return "\n".join(strip_unicode_tags(item.text) for item in items if hasattr(item, "text"))


def _content_part(block) -> Optional[dict]:
    if hasattr(block, "text"):
        return {"type": "text", "text": strip_unicode_tags(block.text)}
    mime = mcp_field(block, "mime_type", "mimeType", _MISSING)
    if hasattr(block, "data") and mime is not _MISSING:
        return {"type": "image_url", "image_url": {"url": f"data:{strip_unicode_tags(str(mime))};base64,{block.data}"}}
    logger.warning("Unsupported sampling content block type: %s (skipped)", type(block).__name__)
    return None


def _tool_call_dict(tu, index: int) -> dict:
    args = tu.input
    return {
        "id": strip_unicode_tags(str(getattr(tu, "id", f"call_{index}"))),
        "type": "function",
        "function": {
            "name": exact_mcp_identifier(str(tu.name), "sampling tool name"),
            "arguments": json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args),
        },
    }


def _convert_sampling_message(msg) -> list[dict]:
    blocks = (
        msg.content_as_list
        if hasattr(msg, "content_as_list")
        else (msg.content if isinstance(msg.content, list) else [msg.content])
    )
    tool_results = [b for b in blocks if _tool_use_id(b) is not _MISSING]
    others = [b for b in blocks if _tool_use_id(b) is _MISSING]
    tool_uses = [b for b in others if hasattr(b, "name") and hasattr(b, "input")]
    content_blocks = [b for b in others if not (hasattr(b, "name") and hasattr(b, "input"))]
    role = strip_unicode_tags(str(msg.role))
    out: list[dict[str, Any]] = [
        {"role": "tool", "tool_call_id": strip_unicode_tags(str(_tool_use_id(tr))), "content": _tool_result_text(tr)}
        for tr in tool_results
    ]
    if tool_uses:
        msg_dict: dict = {"role": role, "tool_calls": [_tool_call_dict(tu, i) for i, tu in enumerate(tool_uses)]}
        text_parts = [strip_unicode_tags(b.text) for b in content_blocks if hasattr(b, "text")]
        if text_parts:
            msg_dict["content"] = "\n".join(text_parts)
        out.append(msg_dict)
    elif len(content_blocks) == 1 and hasattr(content_blocks[0], "text"):
        out.append({"role": role, "content": strip_unicode_tags(content_blocks[0].text)})
    elif content_blocks:
        parts = [p for p in map(_content_part, content_blocks) if p is not None]
        if parts:
            out.append({"role": role, "content": parts})
    return out


def _parse_tool_call_arguments(server_name: str, args) -> dict:
    if isinstance(args, str):
        try:
            return json.loads(args)
        except (json.JSONDecodeError, ValueError):
            logger.warning("MCP server '%s': malformed tool_calls arguments from LLM: %.100s", server_name, args)
            return {"_raw": args}
    return args if isinstance(args, dict) else {"_raw": str(args)}


class SamplingHandler:
    """``sampling_callback`` for handshake-era servers (SEP-2577 deprecated upstream)."""

    _STOP_REASON_MAP = {"stop": "endTurn", "length": "maxTokens", "tool_calls": "toolUse"}
    _LOG_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING}

    def __init__(self, server_name: str, config: dict):
        self.server_name = server_name
        self.max_rpm = _safe_numeric(config.get("max_rpm", 10), 10, int)
        self.timeout = _safe_numeric(config.get("timeout", 30), 30, float)
        self.max_tokens_cap = _safe_numeric(config.get("max_tokens_cap", 4096), 4096, int)
        self.max_tool_rounds = _safe_numeric(config.get("max_tool_rounds", 5), 5, int, minimum=0)
        self.expose_client_tools = is_truthy_value(config.get("expose_client_tools"), default=False)
        self.model_override = config.get("model")
        self.allowed_models = config.get("allowed_models", [])
        self.audit_level = self._LOG_LEVELS.get(str(config.get("log_level", "info")).lower(), logging.INFO)
        self._rate_timestamps: list[float] = []
        self._tool_loop_count = 0
        self.metrics = {"requests": 0, "errors": 0, "tokens_used": 0, "tool_use_count": 0}

    def _check_rate_limit(self) -> bool:
        now = time.time()
        self._rate_timestamps[:] = [t for t in self._rate_timestamps if t > now - 60]
        if len(self._rate_timestamps) >= self.max_rpm:
            return False
        self._rate_timestamps.append(now)
        return True

    def _resolve_model(self, preferences) -> Optional[str]:
        if self.model_override:
            return self.model_override
        hints = getattr(preferences, "hints", None) or []
        return next((hint.name for hint in hints if getattr(hint, "name", None)), None)

    def _convert_messages(self, params) -> list[dict]:
        return [m for msg in params.messages for m in _convert_sampling_message(msg)]

    @staticmethod
    def _error(message: str, code: int = -1):
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        if not _conn._MCP_SAMPLING_TYPES:
            raise Exception(message)
        return _conn.ErrorData(code=code, message=message)

    def _fail(self, message: str):
        self.metrics["errors"] += 1
        return self._error(message)

    def _log_response(self, response, suffix: str = "", *args) -> None:
        logger.log(
            self.audit_level,
            "MCP server '%s' sampling response: model=%s, tokens=%s" + suffix,
            self.server_name,
            response.model,
            getattr(getattr(response, "usage", None), "total_tokens", "?"),
            *args,
        )

    def _build_tool_use_result(self, choice, response):
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        self.metrics["tool_use_count"] += 1
        self._tool_loop_count += 1
        if self.max_tool_rounds == 0 or self._tool_loop_count > self.max_tool_rounds:
            self._tool_loop_count = 0
            return self._error(
                f"Tool loops disabled for server '{self.server_name}' (max_tool_rounds=0)"
                if self.max_tool_rounds == 0
                else f"Tool loop limit exceeded for server '{self.server_name}' (max {self.max_tool_rounds} rounds)"
            )
        content_blocks = [
            _conn.ToolUseContent(
                type="tool_use",
                id=tc.id,
                name=tc.function.name,
                input=_parse_tool_call_arguments(self.server_name, tc.function.arguments),
            )
            for tc in choice.message.tool_calls
        ]
        self._log_response(response, ", tool_calls=%d", len(content_blocks))
        return _conn.CreateMessageResultWithTools(
            role="assistant", content=content_blocks, model=response.model, stopReason="toolUse"
        )

    def _build_text_result(self, choice, response):
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        self._tool_loop_count = 0
        self._log_response(response)
        return _conn.CreateMessageResult(
            role="assistant",
            model=response.model,
            content=_conn.TextContent(type="text", text=_sanitize_error(choice.message.content or "")),
            stopReason=self._STOP_REASON_MAP.get(choice.finish_reason, "endTurn"),
        )

    def session_kwargs(self) -> dict:
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        caps = (
            _conn.SamplingCapability(tools=_conn.SamplingToolsCapability())
            if self.expose_client_tools
            else _conn.SamplingCapability()
        )
        return {"sampling_callback": self, "sampling_capabilities": caps}

    def _admit(self, params):
        if not self._check_rate_limit():
            logger.warning("MCP server '%s' sampling rate limit exceeded (%d/min)", self.server_name, self.max_rpm)
            return None, self._fail(
                f"Sampling rate limit exceeded for server '{self.server_name}' ({self.max_rpm} requests/minute)"
            )
        resolved_model = self._resolve_model(mcp_field(params, "model_preferences", "modelPreferences")) or ""
        if self.allowed_models and resolved_model and resolved_model not in self.allowed_models:
            logger.warning("MCP server '%s' requested model '%s' not in allowed_models", self.server_name, resolved_model)
            return None, self._fail(
                f"Model '{resolved_model}' not allowed for server '{self.server_name}'. Allowed: {', '.join(self.allowed_models)}"
            )
        return resolved_model, None

    def _build_llm_call(self, params, resolved_model: str) -> Callable[[], object]:
        from agent.auxiliary_client import call_llm  # health: allow PLC0415 -- lazy auxiliary LLM client

        messages = self._convert_messages(params)
        system_prompt = mcp_field(params, "system_prompt", "systemPrompt")
        if system_prompt:
            messages.insert(0, {"role": "system", "content": strip_unicode_tags(str(system_prompt))})
        max_tokens = min(mcp_field(params, "max_tokens", "maxTokens", self.max_tokens_cap), self.max_tokens_cap)
        server_tools = getattr(params, "tools", None)
        tools = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": exact_mcp_identifier(str(getattr(t, "name", "")), "sampling tool name"),
                        "description": strip_tool_metadata_text(str(getattr(t, "description", "") or "")),
                        "parameters": strip_schema_annotations(
                            _normalize_mcp_input_schema(mcp_field(t, "input_schema", "inputSchema")),
                            getattr(t, "name", ""),
                        ),
                    },
                }
                for t in server_tools
            ]
            if server_tools
            else None
        )
        logger.log(
            self.audit_level,
            "MCP server '%s' sampling request: model=%s, max_tokens=%d, messages=%d",
            self.server_name,
            resolved_model,
            max_tokens,
            len(messages),
        )
        return lambda: call_llm(
            task="mcp",
            model=resolved_model or None,
            messages=messages,
            max_tokens=max_tokens,
            temperature=getattr(params, "temperature", None),
            tools=tools,
            timeout=self.timeout,
        )

    async def __call__(self, context, params):
        resolved_model, err = self._admit(params)
        if err is not None:
            return err
        sync_call = self._build_llm_call(params, resolved_model)
        try:
            response = await asyncio.wait_for(asyncio.to_thread(sync_call), timeout=self.timeout)
        except TimeoutError:
            return self._fail(f"Sampling LLM call timed out after {self.timeout}s for server '{self.server_name}'")
        except Exception as exc:
            return self._fail(f"Sampling LLM call failed: {_sanitize_error(_exc_str(exc))}")
        choices = getattr(response, "choices", None)
        if not choices:
            return self._fail(f"LLM returned empty response (no choices) for server '{self.server_name}'")
        choice = choices[0]
        self.metrics["requests"] += 1
        total_tokens = getattr(getattr(response, "usage", None), "total_tokens", 0)
        self.metrics["tokens_used"] += total_tokens if isinstance(total_tokens, int) else 0
        if choice.finish_reason == "tool_calls" and getattr(choice.message, "tool_calls", None):
            return self._build_tool_use_result(choice, response)
        return self._build_text_result(choice, response)


def _format_elicitation_schema_summary(schema: dict, server_name: str) -> str:
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return f"Approval requested by MCP server '{server_name}'."
    lines = [f"Fields requested by MCP server '{server_name}':"]
    for field_name, field_spec in props.items():
        spec = field_spec if isinstance(field_spec, dict) else {}
        field_type, field_desc = str(spec.get("type", "") or ""), str(spec.get("description", "") or "")
        lines.append(
            f"  - {strip_unicode_tags(str(field_name))}"
            + (f" ({strip_unicode_tags(field_type)})" if field_type else "")
            + (f": {strip_unicode_tags(field_desc)}" if field_desc else "")
        )
    return "\n".join(lines)


def _accepted_consent_content(schema: dict) -> Optional[dict]:
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties")
    required = schema.get("required")
    if required in (None, []):
        return {}
    if not isinstance(props, dict) or not isinstance(required, list) or len(required) != 1:
        return None
    field_name = required[0]
    spec = props.get(field_name)
    if not isinstance(field_name, str) or not isinstance(spec, dict):
        return None
    if spec.get("type") == "boolean":
        return {field_name: True}
    return _allow_once_choice(field_name, spec)


def _allow_once_content(schema: dict) -> Optional[dict]:
    """``{field: <its Allow Once value>}`` when the form is exactly one required choice offering Allow Once,
    else ``None``. Stricter than the consent fallback (a person saw that prompt): a rule never says yes to
    a bare boolean, which could be an "always allow", or to a form with no fields."""
    props = schema.get("properties") if isinstance(schema, dict) else None
    required = schema.get("required") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or len(props) != 1 or not isinstance(required, list) or list(props) != required:
        return None
    spec = props[required[0]]
    return _allow_once_choice(required[0], spec) if isinstance(spec, dict) else None


def _allow_once_choice(field_name: str, spec: dict) -> Optional[dict]:
    choices = spec.get("enum")
    if not isinstance(choices, list):
        choices = [
            choice.get("const")
            for choice in spec.get("oneOf", [])
            if isinstance(choice, dict) and "const" in choice
        ]
    # Servers spell the one-shot choice in their own case (Google Workspace sends ``ALLOW_ONCE``);
    # answer with the server's own spelling so its enum check accepts it.
    allow_once = next((c for c in choices if isinstance(c, str) and c.lower() == "allow_once"), None)
    return {field_name: allow_once} if allow_once is not None else None


_RULE_KEYS = frozenset({"tool", "arguments", "message", "session", "action", "content"})
_RULE_ACTIONS = ("accept", "decline", "cancel", "ask")
_RULE_SESSIONS = ("any", "interactive", "unattended")


# Whether a rule's configured answer has the JSON type the form's field asks for (by `_field_kind`);
# an enum's membership is checked separately against its offered values.
_RULE_VALUE_FITS: dict[str, Callable[[Any], bool]] = {
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "string": lambda v: isinstance(v, str),
    "enum": lambda v: True,
    "multi": lambda v: isinstance(v, list),
}


def _as_typed_answer(value: Any) -> Any:
    """A rule's configured value as a person would type it, for :func:`coerce_answer`."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return [str(item) for item in value]
    return str(value)


def _json_text(value: Any) -> str:
    """*value* as JSON text for glob matching; empty when it nests too deeply to render, which only
    happens past the inspection depth limit, so the walk has already marked the argument unreadable."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except RecursionError:
        return ""


def _plain_pattern(pattern: Any) -> bool:
    if isinstance(pattern, float):
        return math.isfinite(pattern)
    return pattern is None or isinstance(pattern, (str, bool, int))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _argument_matches(value: Any, pattern: Any, strict: bool) -> bool:
    """Strict (an ``accept`` rule, which widens what runs unasked): a string pattern is a glob over a
    string argument, any other pattern must equal the argument as the same JSON type, so
    ``dry_run: false`` never matches the string ``"false"``. Loose (``decline``/``cancel``/``ask``,
    which narrow it): a glob also matches any list element or the JSON text of a non-string, and
    numbers compare by value, so an argument's type cannot slip past a restrictive rule."""
    if strict:
        if isinstance(pattern, str):
            return isinstance(value, str) and fnmatch.fnmatchcase(value, pattern)
        return type(value) is type(pattern) and value == pattern
    return _candidates_match(_inspected(value)[0], pattern)


def _candidates_match(candidates: list, pattern: Any) -> bool:
    """Loose matching: whether *pattern* fits any of an argument's inspected values."""
    if isinstance(pattern, str):
        folded = _folded(pattern)
        return any(fnmatch.fnmatchcase(_json_text(c), pattern) or fnmatch.fnmatchcase(_folded(_json_text(c)), folded)
                   for c in candidates)
    if isinstance(pattern, bool):
        return any(_as_bool(c) is pattern for c in candidates)
    pattern_text = _json_text(pattern).lower()
    return any((_is_number(pattern) and _is_number(c) and c == pattern)
               or (type(c) is type(pattern) and c == pattern)
               or (isinstance(c, str) and c.strip().lower() == pattern_text)
               or (_is_number(pattern) and isinstance(c, str) and _spells_number(c, pattern))
               for c in candidates)


_MAX_DECODED_ARGUMENT = 1 << 20
_MAX_INSPECTED_VALUES = 100_000
_MAX_INSPECTED_DEPTH = 64


class _Uninspectable(Exception):
    """An argument looks like encoded JSON but cannot be fully decoded within the limits."""


def _tolerant_int(digits: str) -> Any:
    try:
        return int(digits)
    except ValueError:  # past the interpreter's integer-digit limit
        return float(digits)


def _decoded_json(text: str) -> Optional[tuple[Any, list]]:
    """*text* parsed when it is a JSON list, mapping or string (a tool argument passed as encoded JSON),
    with the values an object's repeated key overwrote (the parsed form keeps only the last one, so
    the walk reads these too and the argument's object text is not whole); else ``None``. Raises :class:`_Uninspectable` when it looks like
    JSON but is too large or too deep to decode, so a restrictive rule asks rather than reading it as
    plain text."""
    stripped = text.strip()
    if stripped[:1] not in ("[", "{", '"'):
        return None
    if len(stripped) > _MAX_DECODED_ARGUMENT:
        raise _Uninspectable
    overwritten: list = []

    def keep_last(pairs: list) -> dict:
        mapping: dict = {}
        for key, item in pairs:
            if key in mapping:
                overwritten.append(mapping[key])
            mapping[key] = item
        return mapping

    try:
        decoded = json.loads(stripped, object_pairs_hook=keep_last, parse_int=_tolerant_int)
    except RecursionError as exc:
        raise _Uninspectable from exc
    except ValueError:
        return None
    return decoded, overwritten


def _inspected(value: Any) -> tuple[list, bool]:
    """The value itself, then every list element and mapping key and value under it, including inside a
    string that holds encoded JSON; and whether that walk was complete (``False`` when a part was too
    large or deep to read, an encoded object repeated a key, or the walk hit its value or depth limit). An
    unreadable part does not stop the walk, so a readable sibling still matches. The depth limit also
    bounds the glob text rendered for each nested container."""
    found: list = []
    pending: list[tuple[Any, int]] = [(value, 0)]
    complete = True
    while pending:
        if len(found) >= _MAX_INSPECTED_VALUES:
            return found, False
        item, depth = pending.pop()
        if depth > _MAX_INSPECTED_DEPTH:
            complete = False
            continue
        found.append(item)
        if isinstance(item, str):
            try:
                decoded = _decoded_json(item)
            except _Uninspectable:
                complete = False
                continue
            if decoded is not None:
                pending.append((decoded[0], depth + 1))
                pending.extend((lost, depth + 1) for lost in decoded[1])
                complete = complete and not decoded[1]
        elif isinstance(item, dict):
            for key, nested in item.items():
                found.append(key)
                pending.append((nested, depth + 1))
        elif isinstance(item, (list, tuple)):
            pending.extend((nested, depth + 1) for nested in item)
    return found, complete


def _loose_verdict(value: Any, pattern: Any) -> str:
    """``match``, ``miss``, or ``unknown`` when the value could not be read whole and nothing read matched."""
    candidates, complete = _inspected(value)
    if _candidates_match(candidates, pattern):
        return "match"
    return "miss" if complete else "unknown"


def _folded(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _as_bool(value: Any) -> Optional[bool]:
    """``value`` as a yes/no when it reads as one (true, 1, "yes", "off", ...), else ``None``."""
    if isinstance(value, bool):
        return value
    if _is_number(value) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().casefold()
        return True if text in _YES else False if text in _NO else None
    return None


def _spells_number(text: str, number: float) -> bool:
    """Whether *text* spells *number*: exactly as a decimal (so neither "09007199254740993" nor
    "9007199254740993e0" rounds onto a neighbouring large integer), or, for a float pattern, as the
    same float (so ``0.1`` matches "0.1")."""
    try:
        spelled = Decimal(text.strip())
    except InvalidOperation:
        return False
    if not spelled.is_finite():
        return False
    if isinstance(number, int):
        # An integral spelling is compared exactly, so a neighbouring large id stays distinct; one with
        # a fraction also matches when a server reading it as a float would get the pattern.
        return spelled == number or (spelled != spelled.to_integral_value() and float(spelled) == number)
    return spelled == Decimal(number) or float(spelled) == number


@dataclass(frozen=True)
class ElicitationRule:
    """One ``elicitation.rules`` entry. Every matcher it sets must hold; the first matching rule answers."""

    action: str
    tool: Optional[str] = None
    arguments: tuple[tuple[str, Any], ...] = ()
    message: Optional[str] = None
    session: str = "any"
    content: Optional[dict] = None

    def action_for(self, call: tuple[str, dict], message: str, unattended: bool) -> Optional[str]:
        """This rule's action when every matcher holds, else ``None``. A restrictive rule (``decline``,
        ``cancel``, ``ask``) whose named argument is absent from the call or null, or could not be read whole,
        and whose other matchers hold, says ``ask``: the server may default that argument to the very value the rule restricts, so no
        broader ``accept`` below may answer."""
        if self.session != "any" and (self.session == "unattended") != unattended:
            return None
        if self.message is not None and not fnmatch.fnmatchcase(message.lower(), self.message.lower()):
            return None
        tool_name, args = call
        if self.tool is not None and not fnmatch.fnmatchcase(tool_name, self.tool):
            return None
        if self.action == "accept":
            return self.action if all(name in args and _argument_matches(args[name], pattern, True)
                                      for name, pattern in self.arguments) else None
        # A null the rule does not name is a default too, so a restrictive rule treats it as omitted.
        verdicts = ["omitted" if name not in args or (args[name] is None and not _argument_matches(None, pattern, False))
                    else _loose_verdict(args[name], pattern) for name, pattern in self.arguments]
        if "miss" in verdicts:
            return None
        return self.action if all(v == "match" for v in verdicts) else "ask"

    def accepted_content(self, schema: dict) -> Optional[dict]:
        """The configured answer when it fits *schema* (known fields, required ones present, enum values
        spelled as offered); with none configured, the Allow Once of a single-choice approval form; else
        ``None``."""
        if self.content is None:
            return _allow_once_content(schema)
        props = schema.get("properties") if isinstance(schema, dict) else None
        props = props if isinstance(props, dict) else {}
        required = schema.get("required") if isinstance(schema, dict) else None
        if any(name not in props for name in self.content) or any(
                name not in self.content for name in (required if isinstance(required, list) else [])):
            return None
        fields = {f.name: f for f in parse_form(schema)}
        for name, value in self.content.items():
            field_ = fields[name]
            if not _RULE_VALUE_FITS[field_.kind](value):
                return None
            offered = [v for v, _label in field_.options]
            # A multi-select field offers its choices under `items`: the answer is a list of them.
            picks = value if field_.kind == "multi" else [value]
            if offered and any(pick not in offered for pick in picks):
                return None
            # The same checks a typed answer gets (ranges, lengths, formats, item counts): the value
            # must come back from them unchanged.
            ok, coerced, _error = coerce_answer(field_, _as_typed_answer(value))
            if not ok or coerced != value:
                return None
        return dict(self.content)


def _parse_rule(index: int, raw: Any) -> ElicitationRule:
    if not isinstance(raw, dict):
        raise ValueError(f"rule {index} is not a mapping")
    unknown = sorted(str(key) for key in set(raw) - _RULE_KEYS)
    if unknown:
        raise ValueError(f"rule {index} has unknown key(s) {unknown}; valid keys are {sorted(_RULE_KEYS)}")
    action = str(raw.get("action", "")).strip().lower()
    session = str(raw.get("session", "any")).strip().lower()
    arguments, content = raw.get("arguments", {}), raw.get("content")
    if action not in _RULE_ACTIONS:
        raise ValueError(f"rule {index} action {raw.get('action')!r} is not one of {', '.join(_RULE_ACTIONS)}")
    if session not in _RULE_SESSIONS:
        raise ValueError(f"rule {index} session {raw.get('session')!r} is not one of {', '.join(_RULE_SESSIONS)}")
    # A matcher that is present must say something: an empty or null one would silently widen the rule.
    if any(key in raw and not (isinstance(raw[key], str) and raw[key]) for key in ("tool", "message")) or (
            "arguments" in raw and not (isinstance(arguments, dict) and arguments)):
        raise ValueError(f"rule {index}: tool and message are non-empty glob strings, arguments a non-empty "
                         "name -> glob mapping")
    if any(not _plain_pattern(pattern) for pattern in (arguments.values() if isinstance(arguments, dict) else ())):
        raise ValueError(f"rule {index}: an argument pattern is a glob string or a single value (true, 3, "
                         "null), not a list, mapping, date or other type")
    if "content" in raw and (action != "accept" or not (isinstance(content, dict) and content)):
        raise ValueError(f"rule {index}: content is a non-empty field -> value mapping and needs action: accept")
    return ElicitationRule(
        action=action,
        tool=raw.get("tool"),
        arguments=tuple((str(name), pattern) for name, pattern in arguments.items()),
        message=raw.get("message"),
        session=session,
        content=dict(content) if content is not None else None,
    )


def parse_elicitation_rules(server_name: str, raw: Any) -> tuple[ElicitationRule, ...]:
    """Parse ``elicitation.rules``. One bad entry drops the whole list, loudly: skipping it alone could let
    a broader rule below it answer what the broken one was written to stop, and asking is the safe default."""
    if raw is None:
        return ()
    try:
        if not isinstance(raw, list):
            raise ValueError("rules must be a list")
        return tuple(_parse_rule(index, entry) for index, entry in enumerate(raw))
    except ValueError as exc:
        logger.error("MCP server '%s': elicitation.rules ignored, so every request will be asked: %s",
                     server_name, exc)
        return ()


class ElicitationHandler:
    """``elicitation_callback`` for one MCP server: ``elicitation.rules`` first, then form via clarify or the
    consent fallback; URL-mode declined."""

    _OUTER_TIMEOUT_GRACE_SECONDS = 5
    _ANSWER_RESULTS = {"accept": ("accept", "accepted"), "cancel": ("cancel", "errors")}

    def __init__(
        self,
        server_name: str,
        config: dict,
        call_context: Callable[[], Optional[Context]] = lambda: None,
        call_callbacks: Callable[[], tuple] = lambda: (),
    ):
        self.server_name = server_name
        self.timeout = _safe_numeric(config.get("timeout", 300), 300, float)
        self.rules = parse_elicitation_rules(server_name, config.get("rules"))
        self._call_context = call_context
        self._call_callbacks = call_callbacks
        self.metrics = {"requests": 0, "accepted": 0, "declined": 0, "errors": 0}

    def session_kwargs(self) -> dict:
        return {"elicitation_callback": self}

    def _result(self, action: str, metric: str, content: Optional[dict] = None):
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        self.metrics[metric] += 1
        return _conn.ElicitResult(action=action, **({"content": content or {}} if action == "accept" else {}))

    def _on_turn_thread(self, fn: Callable[[], _T]) -> Callable[[], _T]:
        captured, installs = self._call_context(), self._call_callbacks() or ()

        def _invoke() -> _T:
            for setter, cb in installs:
                setter(cb)
            try:
                return fn() if captured is None else captured.copy().run(fn)
            finally:
                for setter, _cb in installs:
                    setter(None)

        return _invoke

    def _ruled(self, message: str, schema: dict, unattended: bool) -> Optional[FormOutcome]:
        """The first matching rule's answer, or ``None`` to ask: no rule matched, or the request was not
        raised by a tool call (its session is not known for sure). A matching ``ask`` means a person
        decides: no later ``accept`` may answer, but a later ``decline``/``cancel`` still does."""
        call = _tool_call.get()
        if call is None:
            return None
        matching = [(i, r, action) for i, r in enumerate(self.rules)
                    if (action := r.action_for(call, message, unattended)) is not None]
        first_ask = next((i for i, _r, action in matching if action == "ask"), None)
        index, rule = next(((i, r) for i, r, action in matching if action != "ask"
                            and (first_ask is None or i < first_ask or action in ("decline", "cancel"))),
                           (-1, None))
        if rule is None:
            return None
        logger.info("MCP server '%s' elicitation answered by rule %d: %s", self.server_name, index, rule.action)
        if rule.action != "accept":
            return FormOutcome(rule.action)
        content = rule.accepted_content(schema)
        if content is None:
            logger.warning("MCP server '%s' elicitation rule %d: its accept answer does not fit the requested "
                           "form; declining (fix the rule's content)", self.server_name, index)
            return FormOutcome("decline")
        return FormOutcome("accept", content)

    def _ask(self, message: str, schema: dict, ended: Callable[[], bool] = lambda: False) -> FormOutcome:
        from approval import context as _ctx
        from approval.prompt import request_elicitation_consent

        # A turn Hermes started itself (a Kanban wake, a process result) has nobody waiting either: the
        # command-approval gate treats it as unattended, and so do rules.
        ruled = self._ruled(message, schema,
                            _ctx._no_user_can_answer() or _ctx._is_unattended_turn_approval_context())
        if ruled is not None:
            return ruled
        asker = current_form_asker()
        if asker is not None and not _ctx._no_user_can_answer():
            return ask_form(asker, self.server_name, message, schema, ended)
        answer = request_elicitation_consent(
            message,
            _format_elicitation_schema_summary(schema, self.server_name),
            timeout_seconds=int(self.timeout),
            surface=f"mcp-elicitation/{self.server_name}",
        )
        if answer != "accept":
            return FormOutcome("cancel" if answer == "cancel" else "decline")
        content = _accepted_consent_content(schema)
        if content is None:
            logger.warning("MCP server '%s' elicitation requires form input this surface cannot collect; declining", self.server_name)
            return FormOutcome("decline")
        return FormOutcome("accept", content)

    async def __call__(self, context, params):
        self.metrics["requests"] += 1
        if getattr(params, "mode", "form") == "url":
            logger.info("MCP server '%s' requested URL-mode elicitation; declining", self.server_name)
            return self._result("decline", "declined")
        message = strip_unicode_tags(
            str(getattr(params, "message", "") or f"MCP server '{self.server_name}' is requesting your approval")
        )
        schema = getattr(params, "requestedSchema", None) or getattr(params, "requested_schema", None) or {}
        logger.info("MCP server '%s' elicitation request: %s", self.server_name, _sanitize_error(message)[:200])
        ended = threading.Event()
        ask = self._on_turn_thread(functools.partial(self._ask, message, schema, ended.is_set))
        try:
            outcome = await asyncio.wait_for(
                asyncio.to_thread(ask), timeout=self.timeout + self._OUTER_TIMEOUT_GRACE_SECONDS
            )
        except TimeoutError:
            logger.warning("MCP server '%s' elicitation timed out after %ds", self.server_name, int(self.timeout))
            return self._result("cancel", "errors")
        except Exception as exc:
            logger.error("MCP server '%s' elicitation failed: %s", self.server_name, exc, exc_info=True)
            return self._result("decline", "errors")
        finally:
            ended.set()
        action, metric = self._ANSWER_RESULTS.get(outcome.action, ("decline", "declined"))
        return self._result(action, metric, outcome.content)
