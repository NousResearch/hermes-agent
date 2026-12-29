---
title: "Mcporter — List, auth, and call MCP servers/tools from the terminal"
sidebar_label: "Mcporter"
description: "List, auth, and call MCP servers/tools from the terminal"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Mcporter

List, auth, and call MCP servers/tools from the terminal.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/mcp/mcporter` |
| Path | `optional-skills/mcp/mcporter` |
| Version | `1.0.0` |
| Author | community |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `MCP`, `Tools`, `API`, `Integrations`, `Interop` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# mcporter

Use `mcporter` to discover, call, and manage [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) servers and tools directly from the terminal.

## Prerequisites

Requires Node.js:
```bash
# No install needed (runs via npx)
npx mcporter list

# Or install globally
npm install -g mcporter
```

## Quick Start

```bash
# List MCP servers already configured on this machine
mcporter list

# List tools for a specific server with schema details
mcporter list <server> --schema

# Call a tool
mcporter call <server.tool> key=value
```

## Discovering MCP Servers

mcporter auto-discovers servers configured by other MCP clients (Claude Desktop, Cursor, etc.) on the machine. To find new servers to use, browse registries like [mcpfinder.dev](https://mcpfinder.dev) or [mcp.so](https://mcp.so), then connect ad-hoc:

```bash
# Connect to any MCP server by URL (no config needed)
mcporter list --http-url https://some-mcp-server.com --name my_server

# Or run a stdio server on the fly
mcporter list --stdio "npx -y @modelcontextprotocol/server-filesystem" --name fs
```

## Calling Tools

```bash
# Key=value syntax
mcporter call linear.list_issues team=ENG limit:5

# Function syntax
mcporter call "linear.create_issue(title: \"Bug fix needed\")"

# Ad-hoc HTTP server (no config needed)
mcporter call https://api.example.com/mcp.fetch url=https://example.com

# Ad-hoc stdio server
mcporter call --stdio "bun run ./server.ts" scrape url=https://example.com

# JSON payload
mcporter call <server.tool> --args '{"limit": 5}'

# Machine-readable output (recommended for Hermes)
mcporter call <server.tool> key=value --output json
```

## Auth and Config

```bash
# OAuth login for a server
mcporter auth <server | url> [--reset]

# Manage config
mcporter config list
mcporter config get <key>
mcporter config add <server>
mcporter config remove <server>
mcporter config import <path>
```

Config file location: `./config/mcporter.json` (override with `--config`).

## Daemon

For persistent server connections:
```bash
mcporter daemon start
mcporter daemon status
mcporter daemon stop
mcporter daemon restart
```

## Code Generation

```bash
# Generate a CLI wrapper for an MCP server
mcporter generate-cli --server <name>
mcporter generate-cli --command <url>

# Inspect a generated CLI
mcporter inspect-cli <path> [--json]

# Generate TypeScript types/client
mcporter emit-ts <server> --mode client
mcporter emit-ts <server> --mode types
```

## Notes

- Use `--output json` for structured output that's easier to parse
- Ad-hoc servers (HTTP URL or `--stdio` command) work without any config — useful for one-off calls
- OAuth auth may require interactive browser flow — use `terminal(command="mcporter auth <server>", pty=true)` if needed

## Pitfalls

### MCP server configured but tools missing in this agent session

**Symptom:** An MCP server is registered in `~/.hermes/config.yaml` (or Claude Desktop's `~/.claude.json`, Codex's `~/.codex/config.toml`) but its tools aren't in the current session's toolset. Don't fall back to web search or manual API calls yet — the server may just have failed to load.

**Common cause (Hermes):** `mcp_discovery_timeout` is set very low (default 1.5s). npx-based MCP servers (`@apify/actors-mcp-server`, `brave-search-mcp`, etc.) take several seconds to cold-start — install dependencies, spawn node, initialize client, then respond to `tools/list`. The gateway times out before the server is ready, and the server silently fails to register tools. Check `~/.hermes/logs/mcp-stderr.log` for a `starting MCP server '<name>'` entry with no tools-registered line after it.

**Workaround (mcporter CLI bridge):** Run the same MCP server ad-hoc and call its tools directly. The server command is the same one from your host's config:

```bash
# 1. Reproduce the server's launch command from the host config
#    Hermes config.yaml: mcp_servers.apify.command=npx, args=[-y, @apify/actors-mcp-server, ...]
#    For servers requiring env vars (API tokens etc.), make sure they're set in the shell.

# 2. List tools to confirm the server is reachable
npx -y mcporter list --stdio "npx -y @apify/actors-mcp-server --tools actors,docs,apify/rag-web-browser --telemetry-enabled=false" --name apify

# 3. Call a tool (NOTE: server is re-spawned per call — ad-hoc servers are NOT persisted across `mcporter call` invocations)
npx -y mcporter call --stdio "npx -y @apify/actors-mcp-server --tools actors,docs,apify/rag-web-browser --telemetry-enabled=false" search-actors keywords="captcha solver" limit=10 --output json
```

**Important:** Ad-hoc servers (passed via `--stdio` or `--http-url`) are NOT registered into mcporter's config. You must repeat the full `--stdio "..."` invocation on every `mcporter call`. For repeated use in one session, either:
- prefix the same long command on every call, OR
- `mcporter config add <name>` with the same command to persist it (requires writing the server spec into `config/mcporter.json`).

**Permanent fix:** For the gateway MCP-loader timeout issue, raise `mcp_discovery_timeout` in `~/.hermes/config.yaml` (1.5 → 30+) and restart the gateway. See the Hermes skill for restart procedure.

**Other auto-discovery caveats:** `mcporter list` reads Claude Desktop (`~/.claude.json`, `~/.claude/mcp.json`) and Codex (`~/.codex/config.toml`) configs automatically, but it does NOT read Hermes' `~/.hermes/config.yaml`. If you only see servers from those other clients, the Hermes one is genuinely missing from mcporter's view — use `--stdio` to bridge it ad-hoc.
