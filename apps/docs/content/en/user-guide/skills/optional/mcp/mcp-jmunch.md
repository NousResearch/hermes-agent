---
title: "Jmunch — Token-efficient code, docs, and tabular data retrieval"
sidebar_label: "Jmunch"
description: "Token-efficient code, docs, and tabular data retrieval"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Jmunch

Token-efficient code, docs, and tabular data retrieval.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mcp/jmunch` |
| Path | `optional-skills/mcp/jmunch` |
| Version | `1.1.0` |
| Author | J. Gravelle (jgravelle) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `MCP`, `Code Intelligence`, `Documentation`, `Data Analysis`, `Retrieval`, `AST`, `Token Efficiency` |
| Related skills | [`hermes-agent`](../../bundled/autonomous-ai-agents/autonomous-ai-agents-hermes-agent.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# jMunch Skill

Retrieve one function, one documentation section, or one column profile instead of a whole file. Three MCP servers index local sources and answer by symbol, section, or dataset: jCodeMunch (code), jDocMunch (documentation), and jDataMunch (tabular data). They read and index; they do not edit your sources.

## When to Use

- Finding functions, classes, or methods in a large or unfamiliar codebase
- Checking who uses a symbol, or what a change affects, before editing
- Reading one section of long documentation
- Profiling, filtering, or aggregating CSV, Excel, Parquet, or JSONL files

Prefer Hermes' own tools when:

- you are about to edit a file: `read_file` the current contents first, then `patch`
- the index may be stale and you cannot re-index
- the project is only a few files, or you already know the exact file and line

## Prerequisites

`uvx` (part of [uv](https://docs.astral.sh/uv/)) and Python 3.10+. Use only the servers you need.

Add them to `mcp_servers` in the Hermes `config.yaml`:

```yaml
mcp_servers:
  jcodemunch:
    command: "uvx"
    args: ["jcodemunch-mcp"]
    env:
      JCODEMUNCH_TOOL_SURFACE: "full"
    connect_timeout: 180
    tools:
      include:
        - resolve_repo
        - index_folder
        - index_repo
        - search_symbols
        - search_text
        - get_file_outline
        - get_symbol_source
        - get_ranked_context
        - check_references
        - get_call_hierarchy
        - get_blast_radius
        - check_rename_safe
  jdocmunch:
    command: "uvx"
    args: ["jdocmunch-mcp"]
    connect_timeout: 180
    tools:
      include: [index_local, doc_index_repo, search_sections, get_document_outline, get_section]
  jdatamunch:
    command: "uvx"
    args: ["--from", "jdatamunch-mcp[excel,parquet]", "jdatamunch-mcp"]
    connect_timeout: 180
    tools:
      include: [index_local, search_data, describe_dataset, describe_column, get_rows, aggregate, run_sql]
```

Keep `JCODEMUNCH_TOOL_SURFACE: "full"`: on a new machine jCodeMunch otherwise lists only a few gateway tools instead of the names used below. The `include` lists keep the tool schemas small; each server offers more tools you can add. The longer `connect_timeout` covers the first start, when `uvx` downloads the package.

Then restart Hermes. For connection options, see the `hermes-agent` skill, `references/native-mcp.md`.

This skill is MIT licensed. The three servers have their own license: free for personal and other non-commercial use, while commercial use needs a paid license.

## How to Run

Hermes registers each tool as `mcp__<server>__<tool>`. Always call the full name, for example `mcp__jcodemunch__search_symbols`.

Index a source once, then search it, then retrieve only what you need:

| Step | Code | Documentation | Tabular data |
|------|------|---------------|--------------|
| Index | `mcp__jcodemunch__index_folder` | `mcp__jdocmunch__index_local` | `mcp__jdatamunch__index_local` |
| Search | `mcp__jcodemunch__search_symbols` | `mcp__jdocmunch__search_sections` | `mcp__jdatamunch__search_data` |
| Retrieve | `mcp__jcodemunch__get_symbol_source` | `mcp__jdocmunch__get_section` | `mcp__jdatamunch__get_rows` |

## Quick Reference

Code. `repo` is the identifier that `resolve_repo` or `index_folder` returns:

```
mcp__jcodemunch__resolve_repo(path="/path/to/project")
mcp__jcodemunch__index_folder(path="/path/to/project")
mcp__jcodemunch__index_repo(url="owner/repo")
mcp__jcodemunch__search_symbols(repo="<repo>", query="authentication middleware")
mcp__jcodemunch__search_text(repo="<repo>", query="SESSION_TIMEOUT")
mcp__jcodemunch__get_file_outline(repo="<repo>", file_path="src/auth.py")
mcp__jcodemunch__get_symbol_source(repo="<repo>", symbol_id="<id from search_symbols>")
mcp__jcodemunch__get_ranked_context(repo="<repo>", query="how does login work", token_budget=4000)
mcp__jcodemunch__check_references(repo="<repo>", identifier="AuthMiddleware")
mcp__jcodemunch__get_call_hierarchy(repo="<repo>", symbol_id="<id>", direction="callers")
mcp__jcodemunch__get_blast_radius(repo="<repo>", symbol="AuthMiddleware")
mcp__jcodemunch__check_rename_safe(repo="<repo>", symbol_id="<id>", new_name="AuthHandler")
```

Documentation:

```
mcp__jdocmunch__index_local(path="/path/to/docs")
mcp__jdocmunch__doc_index_repo(url="owner/repo")
mcp__jdocmunch__search_sections(repo="<repo>", query="authentication setup")
mcp__jdocmunch__get_document_outline(repo="<repo>", doc_path="docs/auth.md")
mcp__jdocmunch__get_section(repo="<repo>", section_id="<id from search_sections>")
```

Tabular data. The dataset name defaults to the file name without its extension:

```
mcp__jdatamunch__index_local(path="/path/to/orders.csv")
mcp__jdatamunch__describe_dataset(dataset="orders")
mcp__jdatamunch__describe_column(dataset="orders", column="status")
mcp__jdatamunch__get_rows(dataset="orders", filters=[{"column": "status", "op": "eq", "value": "open"}], limit=20)
mcp__jdatamunch__aggregate(dataset="orders", group_by=["status"], aggregations=[{"column": "*", "function": "count"}])
mcp__jdatamunch__run_sql(datasets=["orders"], sql="SELECT status, COUNT(*) FROM rows GROUP BY status")
```

## Procedure

1. Call `mcp__jcodemunch__resolve_repo` with the project path. If it is not indexed, call `mcp__jcodemunch__index_folder`.
2. Find the symbol with `mcp__jcodemunch__search_symbols`. For strings, comments, and configuration values, use `mcp__jcodemunch__search_text`.
3. Read it with `mcp__jcodemunch__get_symbol_source`, passing the ID exactly as the search returned it.
4. Before changing it, check `mcp__jcodemunch__check_references` and `mcp__jcodemunch__get_blast_radius`.
5. Edit with Hermes' own tools: `read_file` the current contents, then `patch`.
6. Call `mcp__jcodemunch__index_folder` again. Only changed files are re-indexed.

For documentation and data, use the same index, search, retrieve order. To keep these preferences in a project, merge `references/hermes-context-template.md` into its existing context file.

## Pitfalls

- **Tools missing after a config change:** restart Hermes; MCP servers connect at startup. If none of the jCodeMunch tools appear, check `JCODEMUNCH_TOOL_SURFACE` above.
- **Repository not found:** index it first, or call `mcp__jcodemunch__resolve_repo` to get the right identifier.
- **Stale answers:** searches read the index, not the working tree. Re-index after edits, or use `read_file`.
- **No results is not proof of absence:** a file can be skipped by ignore rules or size limits. Read the warnings in the reply, and confirm with `search_files` before deleting code.
- **AI summaries:** with a provider key configured for the server, indexing can send content to that provider to write summaries. Pass `use_ai_summaries=false` to `mcp__jcodemunch__index_folder` and `mcp__jdocmunch__index_local` to use docstrings, signatures, and headings instead.

## Verification

1. Call `mcp__jcodemunch__index_folder` on a small project and check that the reply reports indexed files.
2. Search for a function you know with `mcp__jcodemunch__search_symbols`.
3. Fetch it with `mcp__jcodemunch__get_symbol_source` and `verify=true`, and compare it with the same lines from `read_file`.
4. If you use the other servers, search one known heading with `mcp__jdocmunch__search_sections`, and compare the row count in `mcp__jdatamunch__describe_dataset` with the source file.
