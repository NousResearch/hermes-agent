# jMunch MCP Suite: Optional Skill for Hermes Agent

Your agent reads one function, one documentation section, or one column profile, not the whole file. Three MCP servers index **code**, **documentation**, and **tabular data** and answer by symbol, section, or dataset.

On [our benchmark of 15 lookups in three repositories](https://github.com/jgravelle/jcodemunch-mcp/blob/main/benchmarks/results.md), jCodeMunch used 96.3% fewer tokens per lookup on average than grep-and-read.

## What's Included

| Server | PyPI package | Domain |
|--------|--------------|--------|
| jCodeMunch | `jcodemunch-mcp` | Code intelligence (81 languages) |
| jDocMunch | `jdocmunch-mcp` | Documentation retrieval |
| jDataMunch | `jdatamunch-mcp` | Tabular data (CSV, Excel, Parquet, JSONL) |

## Quick Setup

1. **Install the skill.** Optional skills are not active by default:

```bash
hermes skills install official/mcp/jmunch
```

2. **Add the servers** you need to `mcp_servers` in the Hermes `config.yaml`. The block to copy is in the Prerequisites section of [SKILL.md](SKILL.md). `uvx` downloads each server on first use.

3. **Restart Hermes**, then follow the Verification section of [SKILL.md](SKILL.md).

To make a project prefer these tools, merge [the context template](references/hermes-context-template.md) into its existing `AGENTS.md` or other context file.

## Licensing

The skill is MIT licensed. The servers are free for personal and other non-commercial use. Paid work needs a [license](https://github.com/jgravelle/jcodemunch-mcp#licensing-and-commercial-use), bought once.

## Links

- [jCodeMunch](https://github.com/jgravelle/jcodemunch-mcp) | [jDocMunch](https://github.com/jgravelle/jdocmunch-mcp) | [jDataMunch](https://github.com/jgravelle/jdatamunch-mcp)
