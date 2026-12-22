"""Project model responses and apply validated reasoning edits on the sending side."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import get_args

from hermes_sdk.middleware import Effort, EffortCarrier


_FIELDS = MappingProxyType({
    "reply": "id model choices output usage content stop_reason",
    "choices": "index finish_reason message logprobs",
    "message": "role content tool_calls refusal name",
    "content": "type text name id token logprob top_logprobs bytes",
    "output": "type id role content name arguments call_id status",
    "tool_calls": "type name id function index",
    "function": "name arguments",
    "logprobs": "content refusal tokens token_logprobs top_logprobs text_offset",
    "top_logprobs": "token logprob bytes",
    "usage": "prompt_tokens completion_tokens total_tokens input_tokens output_tokens cache_read_input_tokens "
             "cache_creation_input_tokens prompt_tokens_details completion_tokens_details input_tokens_details output_tokens_details",
    "prompt_tokens_details": "cached_tokens audio_tokens",
    "completion_tokens_details": "reasoning_tokens audio_tokens accepted_prediction_tokens rejected_prediction_tokens",
    "input_tokens_details": "cached_tokens",
    "output_tokens_details": "reasoning_tokens",
})


@dataclass(slots=True)
class ReplyView:
    remaining: int = 32768
    characters: int = 1048576

    def read(self, value: object, field: str = "reply", depth: int = 0) -> object:
        self.remaining -= 1
        if self.remaining < 0 or depth > 16:
            raise ValueError("Oversize model reply")
        if isinstance(value, str):
            self.characters -= len(value)
            if self.characters < 0:
                raise ValueError("Oversize model reply")
            return str.__str__(value)
        if value is None or type(value) in (float, int, bool):
            return value
        if isinstance(value, (list, tuple)):
            return [self.read(item, field, depth + 1) for item in value]
        if field not in _FIELDS:
            raise TypeError("Unexpected structured value")
        data = value if isinstance(value, Mapping) else vars(value)
        return {key: self.read(data[key], key, depth + 1) for key in _FIELDS[field].split() if key in data}


def _object(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("Expected a reasoning object")
    return value


def reasoning_view(request: Mapping[str, object]) -> dict[str, object]:
    extra = request.get("extra_body")
    body = extra if isinstance(extra, Mapping) else {}
    for path in ("reasoning_effort", "output_config", "extra_body.reasoning_effort", "extra_body.reasoning", "reasoning"):
        root = body if path.startswith("extra_body.") else request
        key = path.split(".")[-1]
        if key not in root:
            continue
        value = root[key]
        if value is None or (isinstance(value, str) and not value):
            continue
        if isinstance(value, Mapping):
            effort = value.get("effort")
            enabled = value.get("enabled")
            if effort is None and enabled is None:
                continue
        elif key == "reasoning_effort":
            effort = value
            enabled = None
        else:
            continue
        return {"effort_carrier": path, "effort": effort if isinstance(effort, str) and effort in get_args(Effort) else None,
                "reasoning_enabled": enabled if type(enabled) is bool else None}
    return {"effort_carrier": None, "effort": None, "reasoning_enabled": None}


def apply_effort(request: dict[str, object], edit: object, original: Mapping[str, object]) -> None:
    data = _object(edit)
    if data.keys() != {"carrier", "effort", "enabled"}:
        raise ValueError("Unexpected reasoning edit")
    path, effort, enabled = data["carrier"], data["effort"], data["enabled"]
    if path is None:
        path = reasoning_view(original)["effort_carrier"] or "reasoning_effort"
    if type(path) is not str or path not in get_args(EffortCarrier):
        raise ValueError("Invalid reasoning carrier")
    if effort is not None and (type(effort) is not str or effort not in get_args(Effort)):
        raise ValueError("Invalid effort")
    parts = path.split(".")
    if enabled is not None and (type(enabled) is not bool or parts[-1] != "reasoning"):
        raise ValueError("Only reasoning.enabled accepts a boolean")
    if parts[-1] != "reasoning_effort":
        parts.append("effort")
    target = request
    for key in parts[:-1]:
        raw = target.get(key)
        if (key not in target or raw is None) and effort is None and enabled is None:
            return
        child = {} if raw is None else dict(_object(raw))
        target[key] = child
        target = child
    if effort is None:
        target.pop(parts[-1], None)
    else:
        target[parts[-1]] = effort
    if enabled is not None:
        target["enabled"] = enabled
