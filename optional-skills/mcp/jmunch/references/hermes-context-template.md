# jMunch Context Template for Hermes Agent

Merge the sections below into the context file your project already uses, such as `AGENTS.md`.
Do not create a new `.hermes.md` just for this: Hermes loads only the first type of context file
it finds, and `.hermes.md` comes first, so it would hide your existing `AGENTS.md` instructions.
Remove the rows for servers you have not configured.

---

## Retrieval Preference

Prefer jMunch MCP tools to find and read code, documentation, and data that are indexed. Read files
directly with `read_file` when you are about to edit them, when the index may be stale, when a file
is not indexed, or when you already know the exact lines.

## Tool Routing

| Intent | Tool | Follow-up |
|--------|------|-----------|
| Find a function or class | `mcp__jcodemunch__search_symbols` | `mcp__jcodemunch__get_symbol_source` |
| Find a string or config value | `mcp__jcodemunch__search_text` | `read_file` |
| Understand a file's structure | `mcp__jcodemunch__get_file_outline` | `mcp__jcodemunch__get_symbol_source` |
| See who uses a symbol | `mcp__jcodemunch__check_references` | `mcp__jcodemunch__get_call_hierarchy` |
| Check impact before editing | `mcp__jcodemunch__get_blast_radius` | `read_file`, then `patch` |
| Find documentation | `mcp__jdocmunch__search_sections` | `mcp__jdocmunch__get_section` |
| Profile a data file | `mcp__jdatamunch__describe_dataset` | `mcp__jdatamunch__describe_column` |
| Query data | `mcp__jdatamunch__get_rows` | `mcp__jdatamunch__aggregate` |

## Indexed Sources

<!-- Replace these paths with your own, and re-run the calls after changes. -->
- Code: `mcp__jcodemunch__index_folder(path="/path/to/project")`
- Docs: `mcp__jdocmunch__index_local(path="/path/to/project/docs")`
- Data: `mcp__jdatamunch__index_local(path="/path/to/project/data/records.csv")`
