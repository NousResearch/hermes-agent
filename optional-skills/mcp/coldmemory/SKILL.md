---
name: coldmemory
description: Query local Markdown notes with live file:line citations.
version: 0.3.6
author: Taylor (@TayHCode)
license: Apache-2.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [memory, markdown, local-first, citations]
    category: mcp
    homepage: https://github.com/coldstack-dev/coldstack/tree/main/memory
prerequisites:
  commands: [python3]
---

# ColdMemory Skill

ColdMemory indexes local Markdown folders on CPU using only the Python 3.11+ standard library and returns verbatim excerpts with live `file:line` citations. It does not upload notes to cloud APIs or call an LLM at ingest time, and it does not automatically extract facts from chat transcripts without an explicit note or decision entry.

## When to Use

- Use this skill when a user wants persistent cross-session recall over local Markdown notes, Obsidian vaults, or repository docs with zero external dependencies or API keys.
- Use it when deleted or edited files on disk must disappear from agent answers on the very next turn.
- Use it when newer project decisions need to override repeated older logs via a Keyed Decision Ledger.

## Prerequisites

Install the Apache-2.0 package (`0.3.6`, Python 3.11+, zero runtime dependencies) in the same Python environment as Hermes so the `hermes_agent.memory_providers` entry point auto-discovers it:

```bash
pip install coldmemory
```

For isolated CLI or MCP-only usage:

```bash
uv tool install coldmemory
```

## How to Run

Choose either the standalone native Hermes `MemoryProvider` (discovered via Python entry points, keeping the plugin out-of-tree) or the local stdio MCP server:

1. **Native Hermes MemoryProvider:** Run `hermes memory setup` in `terminal` and select `coldmemory`.
2. **Local stdio MCP server:** Register the single-tool server (198 wire schema tokens) via `hermes mcp add` or run over stdio:

```bash
uvx coldmemory mcp --local-unsigned --tools memory_ask --store ~/.local/share/coldmemory
```

## Quick Reference

| Action | Command |
|---|---|
| Initialize a local store over Markdown notes | `coldmemory init /path/to/notes --store ~/.local/share/coldmemory --clients none` |
| Ask a question and get live `file:line` citations | `coldmemory ask --store ~/.local/share/coldmemory "What is our deploy window?"` |
| Record a decision that supersedes older logs | `coldmemory decide --store ~/.local/share/coldmemory --key deploy-window "Fridays at 15:00 UTC"` |
| Run the local stdio MCP server (all 5 tools) | `coldmemory mcp --local-unsigned --store ~/.local/share/coldmemory` |

## Procedure

1. Confirm `coldmemory` is installed in `terminal` (`coldmemory --help`).
2. Initialize a local store pointing at the user's Markdown folder with `coldmemory init <notes-dir> --store ~/.local/share/coldmemory --clients none`.
3. For decisions that must override older repeated logs, record them with `coldmemory decide --key <key> "<decision>"` (optionally `--why-not "<rejected option>"`).
4. Inspect referenced source files directly with `read_file` whenever full surrounding context is needed.

## Pitfalls

- **Ephemeral `uvx` vs persistent setup:** Use `pip install coldmemory` (inside Hermes's environment) for native `hermes_agent.memory_providers` auto-discovery, or `uv tool install coldmemory` for persistent CLI installs. Reserve `uvx` for stateless stdio MCP launches.
- **Keyword-only default retrieval:** By default ColdMemory uses BM25 plus wikilink and tag hops with zero external packages. Questions that share no terms with stored notes need optional hybrid embeddings (`pip install "coldmemory[hybrid]"`).
- **No silent chat extraction:** Deleting a file on disk stops it from being cited on the next query, and new facts only enter the store when written to Markdown, recorded via `coldmemory decide`, or submitted through the MCP write queue.

## Verification

Run a single query in `terminal` against an initialized store and verify it returns an exact `file:line` citation:

```bash
coldmemory ask --store ~/.local/share/coldmemory "What is our current deploy window?"
```

Delete or edit the cited Markdown file and re-run the same query to confirm the removed fact no longer appears.
