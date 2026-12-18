---
sidebar_position: 9
sidebar_label: "Context References"
title: "Context References"
description: "Inline @-syntax for attaching files, folders, git diffs, and URLs directly into your messages"
---

# Context References

Type `@` followed by a reference to inject content directly into your message. Hermes expands the reference inline and appends the content under an `--- Attached Context ---` section.

## Supported References

| Syntax | Description |
|--------|-------------|
| `@file:path/to/file.py` | Inject file contents |
| `@file:path/to/file.py:10-25` | Inject specific line range (1-indexed, inclusive) |
| `@folder:path/to/dir` | Inject directory tree listing with file metadata |
| `@diff` | Inject `git diff` (unstaged working tree changes) |
| `@staged` | Inject `git diff --staged` (staged changes) |
| `@git:5` | Inject last N commits with patches (max 10) |
| `@url:https://example.com` | Fetch and inject web page content |
| `@app:googledrive/work` | Use only this connected app account for the rest of the conversation |
| `@app:googledrive/*` | Drop that choice; the app may use any connected account again |

## Usage Examples

```text
Review @file:src/main.py and suggest improvements

What changed? @diff

Compare @file:old_config.yaml and @file:new_config.yaml

What's in @folder:src/components?

Summarize this article @url:https://arxiv.org/abs/2301.00001
```

Multiple references work in a single message:

```text
Check @file:main.py, and also @file:test.py.
```

Trailing punctuation (`,`, `.`, `;`, `!`, `?`) is automatically stripped from reference values.

## CLI Tab Completion

In the interactive CLI, typing `@` triggers autocomplete:

- `@` shows all reference types (`@diff`, `@staged`, `@file:`, `@folder:`, `@git:`, `@url:`)
- `@file:` and `@folder:` trigger filesystem path completion with file size metadata
- Bare `@` followed by partial text shows matching files and folders from the current directory

## Choosing an App Account

Account choices require a hosted connector service that supports pinned calls. If it does not, Hermes refuses the call rather than trying another account. A messaging gateway forwarding chat text through `GATEWAY_PROXY_URL` cannot enforce the choice on the remote agent. It refuses both new account selections and follow-ups in an already pinned conversation before forwarding the message. Use the agent directly for those conversations.

When you have connected more than one account for the same hosted app, `@app:<app>/<account>` names the one to use. Hermes checks the name against your connected accounts (accounts the current profile has turned off are not offered), then holds every call to that app to that account: a call naming a different account is refused, and nothing falls back to your newest account. If the account is reconnected, renamed or removed after you chose it, the next call is refused and Hermes asks you to choose it again. In Desktop, typing `@app:` lists your named accounts; a pick made before a reconnect is refused when you send.

The choice lasts for the whole conversation, including after Hermes compresses it or restarts, and ends only when you write `@app:<app>/*` or start a new conversation. Subagents the conversation delegates to are held to the same account, even when they run as another profile. It belongs to the profile you made it in: another profile's conversations never see or change it. A call to that app that is not tied to a conversation (so Hermes cannot tell which account you chose) is refused rather than sent under a default account while a conversation in that profile used the choice within the last day.

## Line Ranges

The `@file:` reference supports line ranges for precise content injection:

```text
@file:src/main.py:42        # Single line 42
@file:src/main.py:10-25     # Lines 10 through 25 (inclusive)
```

Lines are 1-indexed. Invalid ranges are silently ignored (full file is returned).

## Size Limits

Context references are bounded to prevent overwhelming the model's context window:

| Threshold | Value | Behavior |
|-----------|-------|----------|
| Soft limit | 25% of context length | Warning appended, expansion proceeds |
| Hard limit | 50% of context length | Expansion refused, original message returned unchanged |
| Folder entries | 200 files max | Excess entries replaced with `- ...` |
| Git commits | 10 max | `@git:N` clamped to range [1, 10] |

## Security

### Sensitive Path Blocking

These paths are always blocked from `@file:` references to prevent credential exposure:

- SSH keys and config: `~/.ssh/id_rsa`, `~/.ssh/id_ed25519`, `~/.ssh/authorized_keys`, `~/.ssh/config`
- Shell profiles: `~/.bashrc`, `~/.zshrc`, `~/.profile`, `~/.bash_profile`, `~/.zprofile`
- Credential files: `~/.netrc`, `~/.pgpass`, `~/.npmrc`, `~/.pypirc`
- Hermes env: `$HERMES_HOME/.env`

These directories are fully blocked (any file inside):
- `~/.ssh/`, `~/.aws/`, `~/.gnupg/`, `~/.kube/`, `$HERMES_HOME/skills/.hub/`

### Path Traversal Protection

All paths are resolved relative to the working directory. References that resolve outside the allowed workspace root are rejected.

### Binary File Detection

Binary files are detected via MIME type and null-byte scanning. Known text extensions (`.py`, `.md`, `.json`, `.yaml`, `.toml`, `.js`, `.ts`, etc.) bypass MIME-based detection. Binary files are rejected with a warning.

## Platform Availability

Context references are primarily a **CLI feature**. They work in the interactive CLI where `@` triggers tab completion and references are expanded before the message is sent to the agent.

In **messaging platforms** (Telegram, Discord, etc.) there is no tab completion, but the gateway expands references in the message you send, resolved against the gateway's working directory (`terminal.cwd`). Only your own message, including text files you attach to it, is read for references. Text that surrounds your message in the turn stays literal: quoted replies, recent channel history, sender names, image descriptions, voice transcripts and attachment notes. So does text a platform adds to your message that you did not write: Slack link previews, the display names of people and user groups you mention on Slack, shared contacts (Telegram, WhatsApp), the name and address of a shared place (Telegram, WhatsApp, LINE) and LINE sticker keywords. A text file attached to someone else's message that you reply to, to a message you forward on Discord or Slack, or another member's file you share on Slack, is handed to the agent as a saved file rather than pasted into your message. Some platforms still put other people's text into your message itself, and references in it are read: forwarded messages (Discord, Slack, Telegram and WhatsApp; on Telegram and WhatsApp a forwarded text file's content is included), Slack message links you paste, and the earlier mail quoted in an email reply. The agent itself can still reference files via the `read_file`, `search_files`, and `web_extract` tools.

## Interaction with Context Compression

When conversation context is compressed, the expanded reference content is included in the compression summary. This means:

- Large file contents injected via `@file:` contribute to context usage
- If the conversation is later compressed, the file content is summarized (not preserved verbatim)
- For very large files, consider using line ranges (`@file:main.py:100-200`) to inject only relevant sections

## Common Patterns

```text
# Code review workflow
Review @diff and check for security issues

# Debug with context
This test is failing. Here's the test @file:tests/test_auth.py
and the implementation @file:src/auth.py:50-80

# Project exploration
What does this project do? @folder:src @file:README.md

# Research
Compare the approaches in @url:https://arxiv.org/abs/2301.00001
and @url:https://arxiv.org/abs/2301.00002
```

## Error Handling

Invalid references produce inline warnings rather than failures:

| Condition | Behavior |
|-----------|----------|
| File not found | Warning: "file not found" |
| Binary file | Warning: "binary files are not supported" |
| Folder not found | Warning: "folder not found" |
| Git command fails | Warning with git stderr |
| URL returns no content | Warning: "no content extracted" |
| Sensitive path | Warning: "path is a sensitive credential file" |
| Path outside workspace | Warning: "path is outside the allowed workspace" |
