# Tool Search: direct schema cost (#165182)

This offline comparison exercises production `assemble_tool_defs` with two
synthetic MCP tools, changing only `keep_visible`. From the repository root,
run the following in a fresh Python process in the Hermes test environment:

```python
import json
from tools.deferral import ToolSearchConfig, assemble_tool_defs
from tools.registry import registry

lookup = "mcp__demo__lookup"
names = [lookup, "mcp__demo__other"]
schemas = []
for name in names:
    fn = {"name": name, "description": "Read a demo record.",
          "parameters": {"type": "object", "properties": {}}}
    schema = {"type": "function", "function": fn}
    registry.register(name=name, toolset="mcp-demo", schema=schema,
                      handler=lambda *args, **kwargs: "{}")
    schemas.append(schema)

for pins in ([], [lookup]):
    cfg = ToolSearchConfig.from_raw({"enabled": "auto", "keep_visible": pins})
    result = assemble_tool_defs(schemas, context_length=200_000, config=cfg)
    visible = {tool["function"]["name"] for tool in result.tool_defs}
    assert visible.intersection(names) == set(pins)
    assert result.deferred_count == len(names) - len(pins)
    size = len(json.dumps(result.tool_defs, separators=(",", ":")).encode())
    print(pins, result.deferred_count, size)
```

On the example above, the deferred count fell from 2 to 1 and the compact
JSON tool array grew from 2,117 to 2,201 bytes. Exact sizes depend on the
bridge descriptions. A direct schema costs space on every request but lets
the model call that tool without first discovering it. This probe measures
neither model behavior nor token savings or latency.

To check direct dispatch, search and bridge refusal without a provider:

```sh
scripts/run_tests.sh tests/tools/test_tool_search.py -k keep_visible_direct_call
```
