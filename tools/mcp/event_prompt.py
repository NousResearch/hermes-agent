"""How text an MCP server controls is written into the prompt of an event run.

Its own module: a gateway that keeps running across ``hermes update`` may hold the old ``events`` module.
"""

import json
import re

_DATA_SLOT_RE = re.compile(r"```json\n\{data\}\n```|\{data\}")


def quote_server_text(value: str) -> str:
    """*value* as an ASCII JSON string: it stays on its line, hidden characters show as escapes, and it can
    neither act as a ``{placeholder}`` of the route template nor open or close the untrusted block."""
    return json.dumps(value).replace("{", "\\u007b").replace("<", "\\u003c")


def frame_event_data(template: str) -> str:
    """*template* with its ``{data}`` slot inside the block MCP tool results use. Done when the prompt is
    rendered, so routes stored by earlier versions get it as well."""
    return _DATA_SLOT_RE.sub(
        lambda slot: f'<untrusted_tool_result source="mcp_event">\n{slot[0]}\n</untrusted_tool_result>', template)
