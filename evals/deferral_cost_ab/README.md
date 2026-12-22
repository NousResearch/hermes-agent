# Tool Search deferral cost measurement (#165182)

Method: синтетическая задача, DeepSeek через MTR, три пары.

- **Test profile**: 11 synthetic MCP tools across three servers (`mcp-crm`: 4,
  `mcp-erp`: 4, `mcp-kb`: 3) with verbose JSON schemas; one safe read-only tool,
  `kb_lookup_entry`.
- **Model/provider**: `deepseek-v4.1-flash` via MTR; identical messages, model,
  tools and server for both arms.
- **Tasks**: a simple arithmetic question with no tools, and a lookup task that
  requires finding and calling `kb_lookup_entry` and answering with its value.
- **Arms**: `off` (old all-visible behavior), `auto` (all synthetic MCP tools
  deferred), `auto_keep` (`enabled: auto` plus
  `keep_visible: [kb_lookup_entry]`). The table below covers `auto` vs
  `auto_keep`, three alternating pairs: auto/auto_keep, auto_keep/auto,
  auto/auto_keep, six runs maximum, no automatic retries.
- **Capture**: a loopback capture proxy intercepts the prepared
  chat-completions request before it is sent upstream. Only aggregate metrics
  are recorded: visible schema count, schema bytes, deferred-list size, heaviest
  groups, tool-call names, request count, and API usage. Raw prompts, headers,
  keys and personal data are not stored.
- **Metrics**: TTFT is time to the first non-empty content token; total is time
  to the final answer; input tokens are summed across all model requests;
  cached tokens are those reported by the API.

```yaml
tools:
  tool_search:
    enabled: auto
    keep_visible: [kb_lookup_entry]  # auto_keep arm; omit or [] for plain auto
```

The live capture was collected on predecessor SHA
`b938355219d76359b5a86d3a5622ca0b523dcf6b` using an equivalent stand-only pin
for `auto_keep`. The production `keep_visible` implementation is verified by
unit and mock tests; no new paid runs were made after the opt-in landed.

| run | mode | model requests | TTFT, ms | total, ms | input tokens | cached tokens | answer OK | kb called |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tool-auto-r1 | auto | 3 | 2635.5 | 6795.5 | 40513 | 26624 | yes | yes |
| tool-auto_keep-r1 | auto_keep | 2 | 1835.7 | 3502.8 | 26951 | 14080 | yes | yes |
| tool-auto_keep-r2 | auto_keep | 2 | 1288.7 | 2796.0 | 26926 | 26368 | yes | yes |
| tool-auto-r2 | auto | 3 | 2381.1 | 5752.6 | 41238 | 40192 | yes | yes |
| tool-auto-r3 | auto | 3 | 1684.0 | 4527.1 | 40461 | 39680 | yes | yes |
| tool-auto_keep-r3 | auto_keep | 2 | 1550.4 | 2839.3 | 26926 | 26368 | yes | yes |

Medians: `auto` 3 requests, 2381 ms TTFT, 5753 ms total, 40513 input tokens;
`auto_keep` 2 requests, 1550 ms TTFT, 2839 ms total, 26926 input tokens.
In every pair `auto_keep` eliminates one model request and the extra
search/describe round, saving ~13.5k input tokens.

Synthetic task via MTR, three pairs; results were captured on the predecessor
stand variant.
