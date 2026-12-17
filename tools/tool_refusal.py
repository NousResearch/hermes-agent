"""Typed pre-dispatch failures that still work with string-valued policy hooks."""


class ToolRefusal(str):
    """A policy message with a stable code and a next step for the caller."""

    code: str
    hint: str


def refusal_fields(message: object) -> dict:
    """Keep plain plugin messages and schema errors in their original shape."""
    if isinstance(message, ToolRefusal):
        return {"code": message.code, "execution_started": False, "hint": message.hint}
    return {}
