# hermes-slash-bridge - Mattermost Plugin

A Mattermost server plugin that bridges native slash commands to bots listening on the WebSocket event stream.

When a user invokes a registered slash command, the plugin posts the command as a regular message in the channel attributed to the invoking user. Any bot watching that channel picks it up and handles it normally. The plugin is bot-agnostic: it does not care which bot is listening.

---

## Installation

### Option A: Upload pre-built bundle (recommended)

1. Download `hermes-slash-bridge-<version>.tar.gz` from [Releases](../../../releases)
2. In Mattermost: **System Console → Plugins → Plugin Management → Upload Plugin**
3. Enable the plugin

> Plugin uploads must be enabled. Add `MM_PLUGINSETTINGS_ENABLEUPLOADS=true` to your Mattermost environment variables and restart.

### Option B: Build from source

Requires the Go version declared in `go.mod` (1.26+).

```bash
cd slash-bridge
go mod tidy
make package
```

Output: `dist/hermes-slash-bridge-<version>.tar.gz`

Upload as above.

---

## API reference

The plugin exposes an HTTP API under `/plugins/com.hermes-agent.slash-bridge/`. All requests must be authenticated with a valid Mattermost token:

```
Authorization: Bearer <bot-t...n
Mattermost validates the token against its session store and injects a server-side
`Mattermost-User-Id` header — the plugin always takes the caller's identity from that header,
never from the request body.

**Command-management authorization:**

- By default the caller must be a **member of the target team** — Mattermost's own rule for
  custom slash commands. An account cannot register, overwrite, or hijack commands (or
  autocomplete entries) in teams it does not belong to.
- The plugin setting **Allowed bot user IDs** (`AllowedBotUserIDs`), when set, replaces that
  rule with a strict allowlist: only those user IDs may register or deregister at all.
- Deregistration is further **ownership-scoped**: a bot can only remove commands it registered
  itself.

---

### Register commands

```
POST /plugins/com.hermes-agent.slash-bridge/register
```

**Request body:**
```json
{
  "commands": [
    {
      "trigger": "help",
      "team_id": "<team-id>",
      "display_name": "My Bot: /help",
      "description": "Show available commands",
      "auto_complete": true,
      "hint": ""
    }
  ]
}
```

| Field | Required | Notes |
|---|---|---|
| `trigger` | Yes | Lowercase, no leading `/` |
| `team_id` | Yes | Team the command is registered for |
| `display_name` | No | Shown in autocomplete |
| `description` | No | Max 128 chars |
| `auto_complete` | No | Show in `/` autocomplete dropdown (default: false) |
| `hint` | No | Argument hint shown in autocomplete, max 64 chars |

**Response:**
```json
{
  "registered": ["help", "model"],
  "skipped": []
}
```

`skipped` contains triggers that could not be registered (e.g. conflicts with [Mattermost built-in commands](https://docs.mattermost.com/integrations-guide/built-in-slash-commands.html)) or missing required fields.

---

### Deregister commands

```
POST /plugins/com.hermes-agent.slash-bridge/deregister
```

**Request body:**
```json
{
  "team_id": "<team-id>",
  "triggers": ["help", "model"]
}
```

**Response:**
```json
{
  "removed": ["help", "model"],
  "denied": []
}
```

`denied` contains triggers owned by a different bot.

---

## Notes

- Commands persist in Mattermost's KV store and are automatically restored if the plugin restarts. Bots should still re-register at connect time to pick up any new commands.
- Trigger words are unique per team. A trigger may only be re-registered by the account
  that registered it; another user cannot overwrite or hijack it. If a bot needs to reclaim
  a trigger that was registered first, set `AllowedBotUserIDs` to that bot — listed bots
  may reassert ownership.
- Triggers that conflict with Mattermost built-in commands (`help`, `status`, `msg`, etc.) are rejected and returned in `skipped`.
- To register for multiple teams, include one entry per team in the `commands` array.

---

## License

Apache 2.0