"""tool_spec turns type hints and a Google-style docstring into the schema the model reads."""

import enum
from typing import Literal, Optional

import pytest

from hermes_sdk.schema import tool_spec


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


def test_hints_defaults_and_docstring_become_the_schema():
    def paint(walls: list[str], colour: Colour, coats: int = 2, note: Optional[str] = None,
              finish: Literal["matte", "gloss"] = "matte") -> str:
        """Paint some walls.

        Longer text the model does not need.

        Args:
            walls: Wall names, in the order
                to paint them.
            colour: Paint colour.
        """
        return ""

    spec = tool_spec(paint)
    assert spec.description == "Paint some walls."
    assert spec.parameters == {
        "type": "object",
        "properties": {
            "walls": {"type": "array", "items": {"type": "string"},
                      "description": "Wall names, in the order to paint them."},
            "colour": {"type": "string", "enum": ["red", "blue"], "description": "Paint colour."},
            "coats": {"type": "integer", "default": 2},
            "note": {"type": "string"},
            "finish": {"type": "string", "enum": ["matte", "gloss"], "default": "matte"},
        },
        "required": ["walls", "colour"],
    }
    assert spec.is_async is False


def test_async_function_is_marked_async():
    async def fetch(url: str) -> str:
        """Fetch a page."""
        return ""

    assert tool_spec(fetch).is_async is True


def test_parameter_without_a_hint_fails_at_definition():
    def bad(x) -> str:
        return ""

    with pytest.raises(TypeError, match="needs a type hint"):
        tool_spec(bad)
