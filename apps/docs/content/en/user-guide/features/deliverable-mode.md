---
title: Deliverable Mode (Artifacts in Chat)
sidebar_label: Deliverable Mode
description: How the agent ships generated charts, PDFs, spreadsheets, and other files as native attachments in messaging platforms.
---

# Deliverable Mode

When Hermes Agent runs inside a messaging gateway (Slack, Discord, Telegram,
WhatsApp, Signal, etc.), it can deliver generated files directly into the
chat — not as paths the user has to copy, but as native attachments.

A chart shows up as an inline image. A PDF report shows up as a file
download. A spreadsheet uploads as `.xlsx`. The agent does not need to
write a `MEDIA:` tag or do anything special — it just generates the file
and mentions its absolute path in the response. The gateway picks the path
out of the text, removes it from the visible message, and uploads the
file natively.

## How it works

Three pieces fit together:

1. **The agent has tools that produce files.** `execute_code` for charts via
   matplotlib, the `microsoft-office` skill for Word documents, spreadsheets
   and decks, the `pdf` and `latex-pdf-report` skills for PDFs, `image_generate` for images,
   `text_to_speech` for audio, and so on.

2. **The gateway scans agent responses for file paths.** Any absolute path
   (`~/.hermes/cache/scratch/...`) or home-relative path (`~/...`) ending in a supported
   extension gets extracted. Paths inside code blocks and inline code are
   ignored so code samples are never mutilated.

3. **The gateway dispatches by file type.** Images embed inline where the
   platform supports it; videos embed inline; audio routes to voice/audio
   attachments; everything else uploads as a file attachment.

## Supported file extensions

| Category | Extensions | Delivery |
|---|---|---|
| Images | `.png .jpg .jpeg .gif .webp .bmp .tiff .svg` | Inline embed |
| Video | `.mp4 .mov .avi .mkv .webm .3gp` | Inline embed (where supported) |
| Audio | `.mp3 .m2a .wav .ogg .opus .m4a .flac` | Voice / audio attachment |
| Documents | `.pdf .docx .doc .odt .rtf .txt .md .epub` | File upload |
| Data | `.xlsx .xls .ods .csv .tsv .json .xml .yaml .yml` | File upload |
| Geospatial | `.kmz .kml .geojson .gpx` | File upload |
| Presentations | `.pptx .ppt .odp .key` | File upload |
| Archives | `.zip .tar .gz .tgz .bz2 .xz .7z .rar .apk .ipa` | File upload |
| Web | `.html .htm` | File upload |

`.py`, `.log`, and other source-file extensions are intentionally excluded so
the agent doesn't auto-ship arbitrary source files; if you want to send code
to the user, use a code block.

## Which files can be attached

With the `local` terminal backend, a reply can attach any file the agent can
read, except credential and system paths (`~/.ssh`, `~/.hermes/.env`, `/etc`,
and so on). Set `gateway.strict: true` to limit that further.

With any other `terminal.backend` (Docker, SSH, Modal, ...) the agent works in a
sandbox, so a reply can attach a file on the Hermes computer only from:

- the Hermes media caches (`~/.hermes/cache/images`, `audio`, `videos`,
  `documents`, `screenshots`, `generated`) and kanban attachments
- the `browser_exec` workspace, because the browser tool runs on the Hermes
  computer
- a folder mounted into the Docker sandbox: `terminal.docker_volumes`, your skill
  folders, and the workspace (for a kanban card, the card's own workspace) when
  `terminal.docker_mount_cwd_to_workspace` is on. A chat with
  `terminal.container_persistent: false` mounts no workspace, and a cron job's
  `workdir` is never mounted, so those folders do not count
- a folder listed in `gateway.media_delivery_allow_dirs`

Any other path is looked up in the sandbox. A file that is refused is named in a
warning in the chat, except that a `MEDIA:` tag with an unusual file extension
stays in the text instead. `text_to_speech` follows the same rule when the agent
chooses where to save audio. `hermes send` can still attach any file you name,
except credential and system paths.

If an MCP server, plugin or cron script on the Hermes computer saves files
somewhere else and you want the agent to attach them, allow that folder:

```yaml title="~/.hermes/config.yaml"
gateway:
  media_delivery_allow_dirs:
    - ~/reports
```

:::note[Existing sandbox setups]
Earlier versions attached any file on the Hermes computer outside the credential
and system paths, even with a sandboxed terminal. If attachments stop arriving
after an update, add their folder as shown above and restart the gateway.
:::

## Encouraging the agent to produce artifacts

The agent doesn't reach for artifacts by default — it has to know to.
Two ways to nudge it:

**Per-session:** ask explicitly ("send me the comparison as a chart",
"return the data as a CSV") or write your own custom-instructions /
personality entry that biases toward artifact-style replies on
messaging platforms.

**Project-level:** add the bias to `AGENTS.md` / `CLAUDE.md` /
`.cursorrules` in a project the agent works from, to your global
persona in `~/.hermes/SOUL.md`, or as a named preset under
`agent.personalities` in `~/.hermes/config.yaml` (switchable per session
via `/personality`).

The mechanic the agent has to use is simple: render the file to an
absolute path (e.g. `~/.hermes/cache/scratch/q3-revenue.png`) and mention that path as
plain text in the reply. The gateway does the rest. Paths inside
fenced code blocks or backticks are ignored so code samples are never
mutilated.

## Kanban: artifacts ride completion notifications

If you use Hermes' kanban multi-agent workflow, workers can attach
deliverable files to their `kanban_complete` call:

```python
kanban_complete(
    summary="rendered Q3 revenue chart and report",
    artifacts=[
        "~/.hermes/cache/scratch/q3-revenue.png",
        "~/.hermes/cache/scratch/q3-report.pdf",
    ],
)
```

When the gateway notifier delivers the "task completed" message to whoever
subscribed to the task in Slack/Telegram/etc., it also uploads each artifact
as a native attachment to that chat. The human gets the deliverable and the
summary in one place.

Files that don't exist on disk when the notifier runs are silently skipped.

## Connecting more services with MCP

Beyond the artifact-delivery pipeline, the agent can reach into other
services via MCP (Model Context Protocol). The MCP ecosystem ships
community servers for most popular tools — install whichever you need:

| Service | What it unlocks |
|---|---|
| **Notion** | Read/write Notion pages, databases, query workspace |
| **GitHub** | Issues, PRs, comments, repo search beyond the gh CLI |
| **Linear** | Tickets, projects, cycles |
| **Slack** | Workspace-wide search, read other channels |
| **Gmail** | Inbox triage, send mail, label management |
| **Salesforce** | Leads, opportunities, account data |
| **Snowflake / BigQuery** | SQL against data warehouses |
| **Google Drive** | File search, contents, share management |

Install MCP servers via `~/.hermes/config.yaml` under the `mcp_servers`
section. See [MCP integration](./mcp.md) for the full setup guide.

## Comparison to Perplexity Computer in Slack

Perplexity Computer's Slack integration is built around the same idea:
the agent generates a deliverable (chart, PDF, slide deck) and posts it
back into the thread as a native attachment. Hermes Agent's deliverable
mode provides the same user-facing pattern locally:

- Generation happens in the user's own venv / sandbox (no remote tenant).
- Files land in the chat via the same Slack `files.uploadV2` API.
- Connector breadth comes via MCP rather than a curated catalog of 400
  hosted integrations — install the ones you actually use.

OAuth tokens stay on the user's machine in `auth.json` / `.env`. No hosted
token storage. No multi-tenant microVM. Same end result.
