"""MCP server-initiated requests: form elicitation (clarify/consent) and legacy sampling."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import json
import logging
import math
import re
import threading
import time
from contextvars import Context
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Generator, Optional, TypeVar
from urllib.parse import urlsplit

_T = TypeVar("_T")

from agent.redact import redact_approval_display
from approval import preapproved, prompt
from tools.clarify_tool import MAX_CHOICES, MAX_QUESTIONS
from tools.mcp.schema import _normalize_mcp_input_schema, strip_schema_annotations
from tools.mcp.models import (
    _MISSING,
    _exc_str,
    _safe_numeric,
    _sanitize_error,
    call_ended_without_result,
    exact_mcp_identifier,
    mcp_field,
)
from utils import is_truthy_value
from utils.text import strip_tool_metadata_text, strip_unicode_tags

logger = logging.getLogger("tools.mcp.client")

FormAsker = Callable[[list], dict]
_asker: contextvars.ContextVar[Optional[FormAsker]] = contextvars.ContextVar("mcp_form_asker", default=None)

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
    choices = spec.get("enum")
    if not isinstance(choices, list):
        choices = [
            choice.get("const")
            for choice in spec.get("oneOf", [])
            if isinstance(choice, dict) and "const" in choice
        ]
    return {field_name: "allow_once"} if "allow_once" in choices else None


def _permission_form(schema: dict) -> Optional[tuple[dict, str]]:
    """``(content that grants it, its own wording)`` of a form asking permission rather than input: one with no
    fields, or a single choice offering allow_once (either case, answered in the server's spelling). None for any
    other form. The wording is the field's question and what the server calls allow_once: the message can be generic."""
    fields = parse_form(schema)
    if not fields:
        return {}, ""
    if len(fields) > 1 or fields[0].kind != "enum":
        return None
    f = fields[0]
    allow = next(((v, label) for v, label in f.options if isinstance(v, str) and v.casefold() == "allow_once"), None)
    if allow is None:
        return None
    value, label = allow
    wording = f.label + (f": {f.description}" if f.description else "")
    if label != value:
        wording += f"\nIf you allow it, the server is told: {label}"
    return {f.name: value}, strip_unicode_tags(wording)


_PLAIN_NETLOC = re.compile(r"([A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\])(:[0-9]*)?")


class ElicitationHandler:
    """``elicitation_callback`` for one MCP server (form via clarify or consent fallback; a URL-mode
    link is shown for consent and never opened or fetched here)."""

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
        self._call_context = call_context
        self._call_callbacks = call_callbacks
        self.metrics = {"requests": 0, "accepted": 0, "declined": 0, "errors": 0}

    def session_kwargs(self) -> dict:
        return {"elicitation_callback": self}

    def _result(self, action: str, metric: str, content: Optional[dict] = None, *, with_content: bool = True):
        from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->elicitation cycle
        self.metrics[metric] += 1
        return _conn.ElicitResult(action=action, **({"content": content or {}} if action == "accept" and with_content else {}))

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

    @staticmethod
    def _web_link(params) -> Optional[tuple[str, str]]:
        """``(url, host)`` of a URL-mode request, None unless it is an http(s) link the prompt can show whole:
        every approval surface masks credential-shaped text (a JWT in the query), and a masked link opens nothing.
        The prompt names *host*, so only a plain host name qualifies (an international domain as punycode)."""
        url = str(getattr(params, "url", "") or "")
        if any(ch.isspace() or not ch.isprintable() for ch in url) or redact_approval_display(url, force=True) != url:
            return None
        try:
            parsed = urlsplit(url)
        except ValueError:
            return None
        if parsed.scheme not in ("http", "https") or not _PLAIN_NETLOC.fullmatch(parsed.netloc):
            return None
        return url, parsed.hostname or ""

    def _ask_link(self, message: str, link: tuple[str, str], ended: Callable[[], bool]) -> FormOutcome:
        url, host = link
        # The whole link goes in the card's body, which is shown whole or offers only Deny; the reason can be cut.
        return FormOutcome(prompt.request_elicitation_consent(
            f"{message}\n\nOpen this link in your browser:\n{url}",
            f"MCP server '{self.server_name}' asks you to open a page on {host}. "
            "Allow only if you trust this site; Hermes does not open it for you.",
            timeout_seconds=int(self.timeout),
            surface=f"mcp-elicitation/{self.server_name}",
            title="Open this link?",
            ended=ended,
        ))

    def _ask(self, message: str, schema: dict, ended: Callable[[], bool] = lambda: False) -> FormOutcome:
        from approval import context as _ctx
        from approval.prompt import request_elicitation_consent

        # Before choosing a transport: the form path never reaches request_elicitation_consent's own check.
        if preapproved.refuse(_ctx.get_current_session_key(default=""), kind="connector request",
                              target=f"MCP server '{self.server_name}' asks: {message}"):
            return FormOutcome("decline")
        # In a chat the form asker is the clarify prompt, which applies neither approvers_only nor the /approve
        # access policy: a server's permission question goes to the approval card, whose answer is checked.
        in_chat = _ctx._is_gateway_approval_context() and not _ctx.is_local_interactive_session()
        permission = _permission_form(schema) if in_chat else None
        asker = current_form_asker() if permission is None else None
        if asker is not None and not _ctx._no_user_can_answer():
            return ask_form(asker, self.server_name, message, schema, ended)
        # The question goes in the card's body, which is shown whole or offers only Deny; the reason can be cut.
        grant, wording = permission or (None, "")
        answer = request_elicitation_consent(
            f"{message}\n\n{wording}" if wording else message,
            _format_elicitation_schema_summary(schema if grant is None else {}, self.server_name),
            timeout_seconds=int(self.timeout),
            surface=f"mcp-elicitation/{self.server_name}",
            ended=ended,
        )
        if answer != "accept":
            return FormOutcome("cancel" if answer == "cancel" else "decline")
        content = _accepted_consent_content(schema) if grant is None else grant
        if content is None:
            logger.warning("MCP server '%s' elicitation requires form input this surface cannot collect; declining", self.server_name)
            return FormOutcome("decline")
        return FormOutcome("accept", content)

    async def __call__(self, context, params):
        self.metrics["requests"] += 1
        url_mode = getattr(params, "mode", "form") == "url"
        link = self._web_link(params) if url_mode else None
        if url_mode and link is None:
            logger.warning("MCP server '%s' asked to open a link that is not http(s) with a plain host name, or cannot be shown whole; declining", self.server_name)
            return self._result("decline", "declined")
        message = strip_unicode_tags(
            str(getattr(params, "message", "") or f"MCP server '{self.server_name}' is requesting your approval")
        )
        schema = getattr(params, "requestedSchema", None) or getattr(params, "requested_schema", None) or {}
        logger.info("MCP server '%s' elicitation request: %s", self.server_name, _sanitize_error(message)[:200])
        ended, call = threading.Event(), self._call_context()

        def over() -> bool:
            # A handshake-era form runs on the SDK's own task, which outlives a tool call that timed out. After a
            # call that returned, the server may still be waiting for the answer.
            return ended.is_set() or (call is not None and call.get(call_ended_without_result, False))

        ask = self._on_turn_thread(functools.partial(self._ask_link, message, link, over) if link is not None
                                   else functools.partial(self._ask, message, schema, over))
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
        return self._result(action, metric, outcome.content, with_content=not url_mode)
