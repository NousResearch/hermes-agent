---
name: agent-reach
description: Read YouTube transcripts, Reddit threads, GitHub, and web.
version: 1.0.0
author: Neo Reid (@Panniantong)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [youtube, reddit, github, social, podcasts, mcp]
    category: research
    related_skills: [mcporter]
    homepage: https://github.com/Panniantong/Agent-Reach
---

# Agent Reach Skill

[Agent Reach](https://github.com/Panniantong/Agent-Reach) (MIT) provides read-only, structured JSON access to YouTube transcripts, Reddit threads and comments, GitHub issues and PRs, X/Twitter posts, podcasts, and web pages (plus regional communities such as Bilibili, V2EX, and Xiaohongshu). It never posts, comments, likes, messages, or handles user passwords. Prefer Hermes built-in `web_search` and `web_extract` for ordinary public web pages, and use this skill when built-in tools miss transcripts, comment trees, or platform-specific content.

## When to Use

- Reading full YouTube video transcripts or subtitle tracks.
- Inspecting Reddit posts with full comment threads, or searching subreddits.
- Reading X/Twitter posts, GitHub issues/PRs, podcasts, or structured social threads.
- When `web_search` or `web_extract` returns only a page shell, snippet, or misses comments/subtitles.
- Checking channel readiness or adding optional local platform backends.

Do not use this skill for write actions (posting, replying, liking, or messaging) or for routine static webpages that `web_extract` already reads cleanly.

## Prerequisites

Choose either the local open-source CLI or the remote MCP server:

### Option A: Local open-source CLI (MIT, stays on your machine)

Requires Python 3.10+ and `terminal`:

```bash
pip install agent-reach
agent-reach doctor
```

Verify available channels and actions:

```bash
agent-reach channels
```

### Option B: Remote MCP server (zero local CLI setup)

Connect the hosted Streamable HTTP MCP endpoint via standard OAuth in Hermes:

```bash
hermes mcp add agent-reach --url https://agent-reach.ai/mcp --auth oauth
hermes mcp login agent-reach
```

If Agent Reach MCP tools are already mounted in the session, call those MCP tools directly instead of running local shell commands.

## How to Run

Run read-only CLI commands through `terminal`:

```bash
# Auto-detect channel from any supported URL
agent-reach read "https://www.youtube.com/watch?v=VIDEO_ID"

# Search or read a specific platform channel
agent-reach youtube transcript "https://www.youtube.com/watch?v=VIDEO_ID"
agent-reach reddit search "local llm benchmarks" --limit 5
agent-reach github search "model context protocol" --limit 5
```

Every command returns a single JSON object on stdout with `ok: true` and normalized `items` (`title`, `url`, `author`, `published_at`, `text`) plus upstream `raw` payload.

## Quick Reference

| Goal | Command |
| --- | --- |
| Check environment and channel status | `agent-reach doctor` |
| List supported channels and actions | `agent-reach channels` |
| Read any supported URL | `agent-reach read "{url}"` |
| Search a channel | `agent-reach {channel} search "{query}" --limit 5` |
| Restrict to unauthenticated public web | `agent-reach {channel} search "{query}" --backend public-web` |
| Enable an optional local channel | `agent-reach add {channel}` |

## Procedure

1. **Check mounted MCP tools first.** If `agent-reach` MCP tools are already active in the current Hermes session, call them directly rather than invoking the local CLI.
2. **Try built-in tools for plain web pages.** Use `web_search` or `web_extract` first for standard public articles. Switch to Agent Reach when transcripts, full comment trees, or platform-structured fields are missing.
3. **Discover actions before guessing flags.** Run `agent-reach channels` via `terminal` when unsure of exact channel names, actions, or parameters.
4. **Fetch structured content.** Run `agent-reach read "{url}"` or `agent-reach {channel} {action} ...` via `terminal` and inspect the returned JSON object.
5. **Handle structured errors cleanly.** Inspect `error.code` and `error.hint` whenever `ok` is `false`:
   - `NEED_SETUP`: A local dependency or optional key is missing. Follow `error.hint` (for example, `agent-reach add {channel}`), and ask the user to supply any required key themselves.
   - `NEED_LOGIN`: Deliver any public data already collected and tell the user that `agent-reach login {channel}` opens their browser so they can sign in themselves. Never ask for passwords or attempt automated login.
6. **Report coverage accurately.** Distinguish clearly between full body text, comments, and transcripts versus snippets or track lists, and cite the returned `url` for every source.

## Pitfalls

- **Snippets are not full reads.** A title, metadata shell, or comment count is not full body text or transcript; tell the user what was actually retrieved.
- **Never automate authentication.** Never ask for user credentials, cookies, or passwords in chat, and never modify `.env` or secret files directly.
- **No write operations.** Agent Reach is strictly read-only; decline or route elsewhere if the user wants to publish, reply, or message.
- **Optional channels may require local setup.** Unadded channels first attempt anonymous `--backend public-web` access; if a channel reports `NEED_SETUP`, surface `error.hint` instead of installing tools silently without user consent.

## Verification

Confirm the local CLI is installed and returning valid read-only JSON before relying on it:

```bash
agent-reach version
agent-reach channels
agent-reach doctor
```

Expected: `agent-reach channels` outputs JSON with `"ok": true` and a non-empty `"channels"` map, and `agent-reach doctor` exits cleanly with per-channel readiness status.
