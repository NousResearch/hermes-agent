---
title: "Api Connector Draft — Draft a read-only connector from a service's API docs"
sidebar_label: "Api Connector Draft"
description: "Draft a read-only connector from a service's API docs"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Api Connector Draft

Draft a read-only connector from a service's API docs.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mcp/api-connector-draft` |
| Path | `optional-skills/mcp/api-connector-draft` |
| Version | `1.0.0` |
| Author | Teknium and Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `MCP`, `API`, `Connectors`, `Drafts`, `Read-only` |
| Related skills | [`fastmcp`](../../optional/mcp/mcp-fastmcp.md), [`har-derived-api-client`](../../optional/web-development/web-development-har-derived-api-client.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# API Connector Draft Skill

For a service Hermes has no connector for, this skill turns its public API documentation into a reviewable,
uninstalled MCP server that can only make the documented read calls the user picked. It never installs
anything, stores a secret, or starts a process: installing is a separate `manage_connections` call that
shows the user Hermes's own approval card. It does not write endpoints, scrape private APIs, or handle OAuth.

## When to Use

- The user wants Hermes to read from a service ("check my orders on X", "pull tickets from Y") and no hosted
  app, catalog plugin or MCP server covers it.
- The service publishes HTTP API documentation with read endpoints (GET/HEAD) and simple key auth (bearer,
  header or query key) or none.

Use `fastmcp` for a full server project, and `har-derived-api-client` when there are no docs but the user can
record browser traffic.

## Prerequisites

- Python 3.9+ (the draft and the generated server use only the standard library).
- Public documentation the agent can read with `web_extract` or `browser_exec`.
- The user's API key, if the service needs one, entered only in the install card, never in chat.

## How to Run

```bash
python3 "${HERMES_SKILL_DIR}/scripts/draft_connector.py" --spec <spec.json> --out <new empty folder>
```

Keep only the temporary spec in scratch. Use a new durable folder under the active profile's
`mcp-drafts/` for `--out`, never `cache/scratch`: the install references `server.py` there.
Run with a durable Python interpreter. Keep the printed `review_digest` separate from the draft.
A refused spec exits 2 with the reason.

## Quick Reference

Spec (JSON):

```json
{
  "name": "acme-status",
  "service": "Acme Status",
  "docs_url": "https://docs.acme.example/api",
  "base_url": "https://api.acme.example/v1",
  "auth": {"type": "header", "header": "X-Api-Key", "env": "ACME_API_KEY"},
  "operations": [
    {"name": "list_incidents", "method": "GET", "path": "/incidents",
     "description": "Open incidents, newest first.",
     "params": [{"name": "limit", "in": "query", "type": "integer"}]},
    {"name": "get_incident", "method": "GET", "path": "/incidents/{id}",
     "params": [{"name": "id", "in": "path", "required": true}]}
  ]
}
```

- `auth.type`: `none`, `bearer` (`env`), `header` (`env`, `header`), `query` (`env`, `param`). `env` is a
  variable NAME; any other auth field is refused so a pasted key never lands in a file.
- Refused: any method but GET/HEAD, a non-https base URL (plain http only for this machine), a path with a
  host or query, placeholders that do not match the path params.
- Output: `server.py`, `REVIEW.md`, `install.json` (the exact `manage_connections` arguments).

## Procedure

1. **Catalog first.** Look for something that already exists before drafting:
   - hosted apps: `manage_connections` with `action: "status"` and a `query` naming the service, and
     `tool_search` for its tools;
   - catalog plugins and skills: `manage_catalog` with `action: "search"` where available, else
     `terminal` with `hermes plugins search <service>`;
   - MCP servers already configured: `manage_connections` status with `kind: "mcp"`.
   If one matches, offer it (its own connect or install card) and stop.
2. **Read the docs.** `web_extract` the documentation page(s) the user names or you find. Note the base URL,
   the auth scheme and the read endpoints. Do not guess endpoints the docs do not show.
3. **Let the user choose.** List the documented reads in plain words and ask which to include. Draft only
   those. Never add write, delete or admin endpoints, even if documented.
4. **Write the spec** with `write_file`, then run the script with `terminal`.
5. **Show the review.** `read_file` the draft's `REVIEW.md` and summarize: which host it reaches, which
   key it needs (by variable name), and each tool. Ask whether to install it.
6. **Install only on a clear yes.** Check for a name collision again: the same name updates an existing
   server, so explain the replacement and require explicit agreement. Run the same script with
   `--out <draft folder> --verify <original review_digest>` immediately before installation. On a mismatch,
   stop and review a new draft. Use only the verified output as `manage_connections` arguments.
   Keyless installs can use interactive approval. Keys require a masked card; without it, stop.
   On decline, offer to discard the uninstalled draft. Keep installed drafts until uninstalled.
7. **After an approved install**, run one of the new read tools to confirm it answers.

## Pitfalls

- Never ask for, echo or write the API key. It goes only into the install card's masked field.
- A docs page that shows `POST /search` for reading is still a write method here: refuse it and say why.
- Keep the draft folder until the user decides; `REVIEW.md` is what they approve.
- The draft does not refresh tokens. Services needing OAuth need a real MCP server (see `fastmcp`).

## Verification

- `python3 "${HERMES_SKILL_DIR}/scripts/draft_connector.py" --spec <spec> --out <dir>` exits 0 and `REVIEW.md` lists only
  the chosen reads.
- After a decline, check `manage_connections` status with `kind: "mcp"`. A new server should be absent;
  a declined replacement should leave the original server in place. No new key should be saved.
- Authenticated responses over 100,000 bytes are withheld. Narrow the request and try again.
