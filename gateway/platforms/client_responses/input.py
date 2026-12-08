"""Normalize a stateless Responses request for client-owned function tools."""

import re
from dataclasses import dataclass
from typing import Any


_FUNCTION_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


@dataclass(frozen=True)
class ClientResponsesRequest:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    tool_choice: str | dict[str, Any]
    parallel_tool_calls: bool | None


def _function_name(value: Any) -> str:
    if not isinstance(value, str) or not _FUNCTION_NAME.fullmatch(value):
        raise ValueError(
            "Function names must be 1–64 letters, digits, underscores, or hyphens."
        )
    return value


def _call_id(item: dict[str, Any]) -> str:
    if item.get("namespace") is not None or item.get("caller") not in (
        None,
        {"type": "direct"},
    ):
        raise ValueError(
            "Client Responses supports only direct tool calls without a namespace."
        )
    value = item.get("call_id")
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 64
        or value.strip() != value
    ):
        raise ValueError("Each tool item must carry a valid call_id.")
    return value


def _text_content(value: Any) -> str | list[dict[str, str]]:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError(
            "Client Responses content must be text or an array of text parts."
        )
    parts = []
    for part in value:
        if (
            not isinstance(part, dict)
            or part.get("type") not in ("input_text", "output_text", "text")
            or not isinstance(part.get("text"), str)
        ):
            raise ValueError("Client Responses supports only text content parts.")
        parts.append({"type": "text", "text": part["text"]})
    return parts


def _message(item: dict[str, Any]) -> dict[str, Any]:
    role = item.get("role")
    if role not in ("user", "assistant", "developer", "system"):
        raise ValueError("Client Responses message has an unsupported role.")
    return {"role": role, "content": _text_content(item.get("content"))}


def _tool_call(item: dict[str, Any]) -> dict[str, Any]:
    arguments = item.get("arguments")
    if not isinstance(arguments, str):
        raise ValueError("Function arguments must be supplied as a string.")
    return {
        "id": _call_id(item),
        "type": "function",
        "function": {
            "name": _function_name(item.get("name")),
            "arguments": arguments,
        },
    }


def _messages(raw_input: Any, instructions: Any) -> list[dict[str, Any]]:
    if isinstance(raw_input, str):
        raw_input = [{"role": "user", "content": raw_input}]
    if not isinstance(raw_input, list) or not raw_input:
        raise ValueError(
            "Client Responses input must be text or a nonempty array of items."
        )
    messages: list[dict[str, Any]] = []
    if instructions is not None:
        if not isinstance(instructions, str):
            raise ValueError("Client Responses instructions must be a string.")
        messages.append({"role": "system", "content": instructions})

    seen: set[str] = set()
    pending: set[str] = set()
    batch: list[dict[str, Any]] | None = None
    for item in raw_input:
        if not isinstance(item, dict):
            raise ValueError("Client Responses input items must be objects.")
        kind = item.get("type", "message")
        if kind == "function_call":
            call = _tool_call(item)
            call_id = call["id"]
            if call_id in seen:
                raise ValueError(
                    "Function call IDs must be unique in the input history."
                )
            if batch is None:
                if pending:
                    raise ValueError(
                        "Complete pending function results before sending new calls."
                    )
                batch = []
                messages.append(
                    {"role": "assistant", "content": None, "tool_calls": batch}
                )
            batch.append(call)
            seen.add(call_id)
            pending.add(call_id)
        elif kind == "function_call_output":
            batch = None
            call_id = _call_id(item)
            if call_id not in pending:
                raise ValueError(
                    "Each function result must match one unanswered function call."
                )
            pending.remove(call_id)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _text_content(item.get("output")),
                }
            )
        elif kind == "message":
            if pending:
                raise ValueError(
                    "Complete pending function results before sending new messages."
                )
            batch = None
            messages.append(_message(item))
        else:
            raise ValueError("Unsupported item type for client Responses input.")
    if pending:
        raise ValueError("Each function call in the input must have a matching result.")
    return messages


def _function_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise ValueError(
            "Client Responses tools must be an array of function definitions."
        )
    tools = []
    names = set()
    for tool in raw_tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError(
                "Only function tools are supported in client Responses mode."
            )
        if (
            tool.get("allowed_callers") not in (None, ["direct"])
            or tool.get("defer_loading", False) is not False
            or tool.get("async", False) is not False
        ):
            raise ValueError(
                "Client Responses supports only directly available synchronous functions."
            )
        name = _function_name(tool.get("name"))
        if name in names:
            raise ValueError("Function tool names must be unique.")
        names.add(name)
        function = {"name": name}
        for key, value_type in (
            ("description", str),
            ("parameters", dict),
            ("strict", bool),
        ):
            value = tool.get(key)
            if value is not None:
                if not isinstance(value, value_type):
                    raise ValueError(
                        "A function tool definition contains an invalid field."
                    )
                function[key] = value
        tools.append({"type": "function", "function": function})
    return tools


def _tool_choice(choice: Any, tools: list[dict[str, Any]]) -> str | dict[str, Any]:
    if choice is None:
        return "auto"
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = _function_name(choice.get("name"))
        if not any(tool["function"]["name"] == name for tool in tools):
            raise ValueError("The selected function must be declared in tools.")
        return {"type": "function", "function": {"name": name}}
    if choice not in ("auto", "none", "required"):
        raise ValueError(
            "Client Responses tool_choice must be auto, none, required, or a named function."
        )
    if choice == "required" and not tools:
        raise ValueError("Required tool_choice needs at least one function definition.")
    return choice


def parse_client_request(body: dict[str, Any]) -> ClientResponsesRequest:
    """Validate tool ownership and preserve the complete client-supplied replay."""
    if body.get("store", False) is not False:
        raise ValueError("Client Responses requires store:false.")
    if any(
        body.get(key) is not None
        for key in ("previous_response_id", "conversation", "conversation_history")
    ):
        raise ValueError("Client Responses requires the conversation history in input.")
    background = body.get("background")
    if background is not None and background is not False:
        raise ValueError("Client Responses does not support background execution.")
    parallel = body.get("parallel_tool_calls")
    if parallel is not None and not isinstance(parallel, bool):
        raise ValueError("parallel_tool_calls must be a boolean.")
    tools = _function_tools(body.get("tools"))
    return ClientResponsesRequest(
        messages=_messages(body.get("input"), body.get("instructions")),
        tools=tools,
        tool_choice=_tool_choice(body.get("tool_choice"), tools),
        parallel_tool_calls=parallel,
    )
