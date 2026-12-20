"""Discover and validate an owner-selected outbound MCP Events subscription."""

from tools.mcp.event_stream import CLIENT_CAPABILITIES, EVENTS_EXTENSION, StreamStopped
from tools.mcp.events import _send

_MAX_LIST_PAGES = 20


async def discover_push_headers(session, name: str, arguments: dict) -> dict[str, str]:
    """Validate the exact configured arguments and derive Streamable HTTP routing headers."""
    cursors: set[str] = set()
    params = {'_meta': {CLIENT_CAPABILITIES: {'extensions': {EVENTS_EXTENSION: {}}}}}
    for _ in range(_MAX_LIST_PAGES):
        result = await _send(session, 'events/list', params)
        events = result.get('events')
        if result.get('resultType', 'complete') != 'complete' or not isinstance(events, list):
            raise StreamStopped('Invalid MCP Events listing')
        for event in events:
            if isinstance(event, dict) and event.get('name') == name:
                return _push_headers(event, arguments)
        cursor = result.get('nextCursor')
        if cursor is None:
            break
        if not isinstance(cursor, str) or cursor in cursors:
            raise StreamStopped('Invalid MCP Events pagination cursor')
        cursors.add(cursor)
        params['cursor'] = cursor
    raise StreamStopped('Approved event was not found in the bounded MCP Events listing')


def _push_headers(event: dict, arguments: dict) -> dict[str, str]:
    # health: allow PLC0415 -- schema and HTTP metadata helpers belong to the optional MCP SDK
    from jsonschema.validators import Draft202012Validator, validator_for
    # health: allow PLC0415 -- optional MCP SDK
    from mcp.shared.inbound import find_invalid_x_mcp_header, mcp_param_headers, x_mcp_header_map
    # health: allow PLC0415 -- optional MCP SDK dependency
    from referencing import Registry

    delivery = event.get('delivery')
    schema = event.get('inputSchema')
    if not isinstance(delivery, list) or 'push' not in delivery:
        raise StreamStopped('Approved event does not advertise push delivery')
    if not isinstance(schema, dict):
        raise StreamStopped('Approved event has no valid input schema')
    dialect = schema.get('$schema', Draft202012Validator.META_SCHEMA['$id'])
    if not isinstance(dialect, str) or find_invalid_x_mcp_header(schema):
        raise StreamStopped('Unsupported MCP Events input schema or HTTP annotations')
    validator = validator_for(schema, default=Draft202012Validator)
    if dialect.rstrip('#') != validator.META_SCHEMA.get('$id', validator.META_SCHEMA.get('id', '')).rstrip('#'):
        raise StreamStopped('Unsupported MCP Events input schema dialect')
    validator.check_schema(schema)
    # A remote catalog must not turn schema validation into arbitrary network I/O.
    if not validator(schema, registry=Registry(), format_checker=validator.FORMAT_CHECKER).is_valid(arguments):
        raise StreamStopped('Approved MCP Events arguments do not match the input schema')
    return mcp_param_headers(x_mcp_header_map(schema), arguments)
