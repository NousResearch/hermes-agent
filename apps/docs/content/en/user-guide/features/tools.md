---
sidebar_position: 1
title: "Tools & Toolsets"
description: "Overview of Hermes Agent's tools — what's available, how toolsets work, and terminal backends"
---

# Tools & Toolsets

Python dependency commands on this page use a
[PM-prepared source checkout](../../reference/package-management.md#developer-workflow).
After a dependency change, reactivate the checkout and restart Hermes.

Tools are functions that extend the agent's capabilities. They're organized into logical **toolsets** that can be enabled or disabled per platform.

## Available Tools

Hermes ships with a broad built-in tool registry covering web search, browser automation, terminal execution, file editing, memory, delegation, scheduled tasks, and more. Plugins add more tools — for example Home Assistant device control comes from the `homeassistant` catalog plugin.

:::note
**Honcho cross-session memory** is available as a memory provider plugin from the plugin catalog (`hermes plugins install honcho`), not as a built-in toolset. See [Memory Providers](./memory-providers.md#honcho).
:::

High-level categories:

| Category | Examples | Description |
|----------|----------|-------------|
| **Web** | `web_search`, `web_extract` | Search the web and extract page content. |
| **X Search** | `x_search` | Search X (Twitter) posts and threads via xAI's built-in `x_search` Responses tool — gated on xAI credentials (SuperGrok OAuth or `XAI_API_KEY`); off by default, opt in via `hermes tools` → 🐦 X (Twitter) Search. |
| **Terminal & Files** | `terminal`, `process_manage`, `read_file`, `patch` | Execute commands and manipulate files. |
| **Browser** | `browser_exec`, `browser_cdp`, `browser_dialog`, `browser_vault` | Browser automation: `browser_exec` drives Chromium with Python over CDP (screenshots included). The Camofox browser is a separate catalog plugin (`hermes plugins install camofox`). |
| **Media** | `vision_analyze`, `image_generate`, `text_to_speech` | Multimodal analysis and generation. |
| **Agent orchestration** | `todo_list`, `clarify`, `execute_code`, `delegate_task` | Planning, clarification, code execution, and subagent delegation. |
| **Memory & recall** | `memory`, `session_search` | Persistent memory and session search. |
| **Automation** | `cronjob_manage` | Scheduled tasks with create/list/update/pause/resume/run/remove actions. Outbound delivery is handled by cron's own delivery, the `hermes send` CLI, and the gateway notifier — not by an agent-callable tool. |
| **Connections** | `manage_connections` | Connect hosted app accounts through the Nous Portal, and add, enable, disable, remove or authorize plain MCP servers from chat. Every change asks you first. |
| **Phone** | `mobile_location`, `mobile_calendar_events`, … | Calendar, Reminders, Health, Contacts, location, alarms and timers on a phone paired with the Hermes mobile app. See [Phone access through Hermes Mobile](#phone-access-through-hermes-mobile). |
| **Integrations** | MCP server tools, plugin tools | MCP and plugin integrations, e.g. Home Assistant (`ha_*`, from the [`homeassistant` catalog plugin](../messaging/homeassistant.md)). |

For the authoritative code-derived registry, see [Built-in Tools Reference](../../reference/tools-reference.md) and [Toolsets Reference](../../reference/toolsets-reference.md).

:::tip[Nous Tool Gateway]
Paid [Nous Portal](https://portal.nousresearch.com) subscribers can use web search, image generation, TTS, and browser automation through the **[Tool Gateway](tool-gateway.mdx)** — no separate API keys needed. Run `hermes model` to enable it, or configure individual tools with `hermes tools`.
:::

## Phone access through Hermes Mobile [#phone-access-through-hermes-mobile]

The official **Hermes Mobile** plugin (`hermes-mobile-app-connector`) is installed by default on Hermes 0.23.6 and newer. It sends push notifications to the Hermes Agent mobile apps and adds the `mobile_device` toolset, 16 tools that reach a paired phone: `mobile_devices`, `mobile_request_result`, `mobile_calendar_events`, `mobile_calendar_create`, `mobile_reminders_list`, `mobile_reminder_create`, `mobile_reminder_complete`, `mobile_reminder_update`, `mobile_health_summary`, `mobile_health_log`, `mobile_location`, `mobile_contacts_search`, `mobile_alarms_list`, `mobile_alarm_create`, `mobile_timer_start` and `mobile_alarm_cancel`. The [tools reference](../../reference/tools-reference.md#mobile_device-toolset-hermes-mobile-plugin) lists what each one returns.

- **Pairing.** Pair from the mobile app's notification and Device Access settings. The app pairs over its existing signed-in dashboard connection, so there is nothing to type on the computer. With no phone paired the plugin loads quietly and the tools have nothing to reach.
- **Permissions.** Every agent starts with no device access. On the phone you grant each capability per agent (Calendar read or write, Reminders, Health read or log, Contacts, location, alarms) and choose which calendars and Health categories to share. The phone's settings are authoritative: revoking a grant or narrowing a scope cancels queued requests and clears cached results at once.
- **Asynchronous results.** The phone runs each request, not the agent. A tool waits up to 20 seconds for the phone, then returns a pending status that the agent can check later with `mobile_request_result`. Requests expire after five minutes. When push is set up, Hermes wakes the phone, and by default a request still pending schedules one follow-up reply in the same profile when its result arrives or it expires.
- **Privacy.** Device results such as calendar entries, health data, contacts and location enter the conversation and are sent to your model provider like any other tool result. Request arguments and results are deleted from the Hermes host after 24 hours. Notification previews are end-to-end encrypted, and Live Activity snapshots carry only counts, times and keyed ids, never names or text.
- **Turning it off.** Revoke grants or unpair in the app, or disable the plugin on the computer with `hermes plugins disable hermes-mobile-app-connector`.

## Using Toolsets

```bash
# Use specific toolsets
hermes chat --toolsets "web,terminal"

# See all available tools
hermes tools

# Configure tools per platform (interactive)
hermes tools
```

Common toolsets include `web`, `search`, `terminal`, `file`, `browser`, `vision`, `image_gen`, `skills`, `tts`, `todo`, `memory`, `session_search`, `cronjob`, `code_execution`, `delegation`, `clarify`, `connections`, `debugging`, and `safe`. The `discord` and `discord_admin` toolsets are not switches you set: they are added automatically to Discord sessions.

See [Toolsets Reference](../../reference/toolsets-reference.md) for the full set, including platform presets such as `hermes-cli`, `hermes-telegram`, and dynamic MCP toolsets like `mcp-<server>`.

## Tool result annotations

A few tool behaviors are worth knowing when you read agent transcripts:

- **Signal deaths are explained.** When a terminal command is killed by a signal, the result carries a human-readable note instead of a bare numeric code — e.g. exit `-9`/`137` becomes "terminated by signal 9: SIGKILL — often the kernel OOM killer on memory exhaustion, or an explicit kill -9", and segfaults, aborts, SIGTERM, broken pipes, and CPU/file-size limits are labeled the same way. Negative codes (subprocess semantics) are stated definitively; the shell's `128+signum` convention is hedged with "usually" since an application can legitimately exit with those codes.
- **Patching numbered records.** If a line in `old_string` starts with a numeric field followed by a tab, comma, or pipe, `patch` skips similarity-based guesses. Exact matches, formatting normalization, and recovery of copied `read_file` line numbers still work. On a miss, read the current rows before retrying. Matching is still text-based, not a table lookup; include surrounding lines to disambiguate repeated text.
- **UTF-16 text files are transcoded, not refused.** `read_file` detects UTF-16 (BOM or byte-pattern heuristic, either endianness — common for Windows Notepad files and PowerShell `>` redirects) and transcodes it to UTF-8 for display instead of flagging the file as binary. The result includes a hint disclosing the conversion. A file that starts with a UTF-16 byte-order mark stays UTF-16 (same mark and line endings) when edited with `patch` or `write_file`; BOM-less UTF-16 is only a guess, so edits to it are written as UTF-8. On your own computer reached through the Desktop app, and on Nous-managed Modal, `patch` cannot edit a UTF-16 file and `write_file` converts it to UTF-8. Files over 10 MB and genuinely binary files still get the binary-file refusal.

## Terminal Backends

The terminal tool can execute commands in different environments:

| Backend | Description | Use Case |
|---------|-------------|----------|
| `local` | Run on your machine (default) | Development, trusted tasks |
| `docker` | Isolated containers | Security, reproducibility |
| `ssh` | Remote server | Sandboxing, keep agent away from its own code |
| `singularity` (plugin) | HPC containers | Cluster computing, rootless |
| `sprites` (plugin) | Stateful Fly.io cloud sandbox | Persistent cloud environments with checkpoint & restore |
| `modal` | Cloud execution | Serverless, scale |
| `daytona` | Cloud sandbox workspace | Persistent remote dev environments |
| `vercel_sandbox` | Vercel Sandbox cloud microVM | Cloud execution with snapshot-backed filesystem persistence |

### Configuration

```yaml
# In ~/.hermes/config.yaml
terminal:
  backend: local    # or: docker, ssh, modal, daytona, vercel_sandbox, or a plugin backend (singularity, sprites)
  cwd: "."          # Working directory
  timeout: 180      # Command timeout in seconds
```

### Shell startup files and non-interactive commands

Agent terminal calls run your shell **non-interactively** — there is no TTY and no human at the prompt. Heavy or interactive shell initialisation that you never notice in a normal terminal can break or badly slow every command the agent runs:

- **Slow init (`nvm`, version managers, network-touching prompts):** the classic `nvm.sh` sourcing adds noticeable latency to *every* shell start, and the agent starts many shells. Multi-second rc files turn a quick `git status` into a timeout risk.
- **TTY-expecting blocks:** anything in `.bashrc`/`.zshrc` that prompts, runs `tmux`/`screen` attach, calls `read`, or prints a menu will hang a non-interactive shell — the command appears to run forever and then times out.
- **Unconditional output:** rc files that `echo` banners pollute every command's output the agent has to parse.

The fix is the standard guard most distros already ship at the top of `.bashrc` — return early when the shell is non-interactive, and keep anything heavy or interactive below it:

```bash
# ~/.bashrc — keep this guard near the top
case $- in
  *i*) ;;      # interactive: continue
  *) return;;  # non-interactive: stop here
esac

# heavy/interactive init goes BELOW the guard
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
```

Zsh users: put login-only setup in `.zprofile` and interactive-only setup in `.zshrc`; keep `.zshenv` minimal, since it runs for every shell including non-interactive ones. If the agent genuinely needs a tool that only your rc file puts on `PATH`, export the `PATH` change *above* the guard (path exports are cheap) or symlink the binary into `~/.local/bin`.

If agent terminal commands hang or time out immediately after working in your own terminal, your shell init is the first suspect.

### Docker Backend

```yaml
terminal:
  backend: docker
  docker_image: python:3.11-slim
```

**One persistent container, shared across the whole process.** Hermes starts a single long-lived container on first use (`docker run -d ... sleep infinity`) and routes every terminal, file, and `execute_code` call through `docker exec` into that same container. Working-directory changes, installed packages, environment tweaks, and files written to `/workspace` all carry over from one tool call to the next, across `/new`, `/reset`, and `delegate_task` subagents, for the lifetime of the Hermes process. The container is stopped and removed on shutdown.

This means the Docker backend behaves like a persistent sandbox VM, not a fresh container per command. If you `pip install foo` once, it's there for the rest of the session. If you `cd /workspace/project`, subsequent `ls` calls see that directory. See [Configuration → Docker Backend](../configuration.mdx#docker-backend) for the full lifecycle details and the `container_persistent` flag that controls whether `/workspace` and `/root` survive across Hermes restarts.

### SSH Backend

Recommended for security — agent can't modify its own code:

```yaml
terminal:
  backend: ssh
```
```bash
# Set credentials in ~/.hermes/.env
TERMINAL_SSH_HOST=my-server.example.com
TERMINAL_SSH_USER=myuser
TERMINAL_SSH_KEY=~/.ssh/id_rsa
```

### Singularity/Apptainer

An official plugin ([`singularity`](https://github.com/NousResearch/hermes-official-plugins/tree/main/singularity)), formerly built in; `hermes update` installs it for agents that already use it.

```bash
hermes plugins install singularity

# Pre-build SIF for parallel workers
apptainer build ~/python.sif docker://python:3.11-slim

# Configure
hermes config set terminal.backend singularity
hermes config set terminal.singularity_image ~/python.sif
```

### Sprites

A plugin ([`sprites`](https://github.com/NousResearch/hermes-plugin-sprites)) that runs commands in a stateful [Sprite](https://fly.io/sprites) on Fly.io. See [Sprites Backend](../configuration.mdx#sprites-backend).

```bash
hermes plugins install NousResearch/hermes-plugin-sprites --enable
hermes config set terminal.backend sprites
# Add SPRITES_TOKEN to ~/.hermes/.env
```

### Modal (Serverless Cloud)

```bash
python -c "import pm; pm.sync_venv(['modal'], explicit=True)"
modal setup
hermes config set terminal.backend modal
```

### Vercel Sandbox

```bash
python -c "import pm; pm.sync_venv(['vercel'], explicit=True)"
hermes config set terminal.backend vercel_sandbox
hermes config set terminal.vercel_image vercel/sandbox/universal:latest
```

Authenticate with all three of `VERCEL_TOKEN`, `VERCEL_PROJECT_ID`, and `VERCEL_TEAM_ID`. This access-token setup is the supported path for deployments and normal long-running Hermes processes on Render, Railway, Docker, and similar hosts. Fresh sandboxes start from `terminal.vercel_image` (default `vercel/sandbox/universal:latest`; the legacy `vercel_runtime` presets are deprecated by Vercel); Hermes defaults to `/vercel/sandbox` as the remote workspace root.

For one-off local development, Hermes also accepts short-lived Vercel OIDC tokens:

```bash
VERCEL_OIDC_TOKEN="$(vc project token <project-name>)" hermes chat
```

From a linked Vercel project directory:

```bash
VERCEL_OIDC_TOKEN="$(vc project token)" hermes chat
```

With `container_persistent: true`, Hermes uses Vercel snapshots to preserve filesystem state across sandbox recreation for the same task. This can include Hermes-synced credentials, skills, and cache files inside the sandbox. Snapshots do not preserve live processes, PID space, or the same live sandbox identity.

Background terminal commands use Hermes' generic non-local process flow: spawn, poll, wait, log, and kill work through the normal process tool while the sandbox is alive, but Hermes does not provide native Vercel detached-process recovery after cleanup or restart.

Leave `container_disk` unset or at the shared default `51200`; custom disk sizing is unsupported for Vercel Sandbox and will fail diagnostics/backend creation.

`container_cpu` sizes a Vercel sandbox (2048 MB of memory per vCPU), so `container_memory` applies only when `container_cpu` is `0`. When one Hermes process serves several profiles (a multi-profile gateway), each profile needs its own `VERCEL_TOKEN`, `VERCEL_PROJECT_ID` and `VERCEL_TEAM_ID`, and `VERCEL_OIDC_TOKEN` is not used. See [Vercel Sandbox Backend](../configuration.mdx#vercel-sandbox-backend).

### Container Resources

Configure CPU, memory, disk, and persistence for all container backends:

```yaml
terminal:
  backend: docker  # or modal, daytona, vercel_sandbox, singularity (plugin)
  container_cpu: 1              # CPU cores (default: 1)
  container_memory: 5120        # Memory in MB (default: 5GB)
  container_disk: 51200         # Disk in MB (default: 50GB)
  container_persistent: true    # Persist filesystem across sessions (default: true)
```

When `container_persistent: true`, installed packages, files, and config survive across sessions.

### Container Security

All container backends run with security hardening:

- Read-only root filesystem (Docker)
- All Linux capabilities dropped
- No privilege escalation
- PID limits (256 processes)
- Full namespace isolation
- Persistent workspace via volumes, not writable root layer

Docker can optionally receive an explicit env allowlist via `terminal.docker_forward_env`, but forwarded variables are visible to commands inside the container and should be treated as exposed to that session.

## Background Process Management

Start background processes and manage them:

```python
terminal(command="pytest -v tests/", background=true)
# Returns: {"session_id": "proc_abc123", "pid": 12345}

# Then manage with the process tool:
process(action="list")       # Show all running processes
process(action="poll", session_id="proc_abc123")   # Check status
process(action="wait", session_id="proc_abc123")   # Block until done
process(action="log", session_id="proc_abc123")    # Full output
process(action="kill", session_id="proc_abc123")   # Terminate
process(action="write", session_id="proc_abc123", data="y")  # Send input
```

PTY mode (`pty=true`) enables interactive CLI tools like Codex and Claude Code.

A PTY background process the agent asked to hear back from (`notify_on_complete` or
`watch_patterns`) that stops and waits for an answer, such as `Overwrite config? [y/N]`, would
never exit, so the agent would never be told. Hermes now wakes the agent instead: once the
process has printed nothing for a minute and its last line looks like a question (`[y/N]`,
`(yes/no)`, `password:`, a trailing `?` or `:`), or for five minutes with any other last line, the
agent gets one message with the last output and the hint to answer with
`process(action="submit", ...)` or kill it. It gets another only after the process prints
something new, at least five minutes after the last one and at most eight times per process, and
none once that process's `watch_patterns` were turned off for matching too often. A message
that is no longer true when it would be delivered (the process printed more, was answered or
exited) is dropped. Only a `notify_on_complete` process is also told when it exits; after
answering a `watch_patterns`-only one, check it with `process(action="wait", ...)`. With
`display.background_process_notifications: off` the gateway still delivers this message for a
`notify_on_complete` process, as it does that process's exit. Non-PTY background processes read no input (stdin is empty), so they are never
reported this way. Like `heartbeat_seconds`, this wake is not delivered inside a non-interactive
one-shot run (`hermes chat -q`, `hermes -z`).

A foreground command whose only backgrounding is a trailing `&` (for example
`python3 -m http.server 8765 &` or `cd app && npm start > app.log 2>&1 &`) runs
as `background=true` with the `&` removed, and the result carries an
`auto_backgrounded` note with the `session_id`. It goes through the same
approval checks as any background command. Shapes that mix in other commands
(`server & curl ...`, `a; b &`, multi-line scripts), `nohup`/`disown`/`setsid`
wrappers, command substitutions (`$(...)`, backticks, `<(...)`) and commands
whose approval category would change without the `&` are still refused with
guidance, because Hermes cannot safely tell which part should keep running.

### Repeated waits on a quiet process

When the agent calls `process(action="wait")` or `process(action="poll")` twice in a row on a
process that is still running and has printed nothing new, Hermes turns on `notify_on_complete`
for that process and the result tells the agent to stop checking: the exit (code and final output)
arrives later as its own message, so the agent can do other work or end its turn instead of
spending a model call on every unchanged check. New output, the process exiting, or any other
action on that process resets the count.

This applies where a completion can reach the agent: the interactive CLI (including interactive
`hermes chat -q`), the TUI and desktop app, messaging chats, and one-shot runs (non-interactive
`hermes chat -q`, `hermes -z`). A one-shot run delivers the completion itself: when the model gives its
final answer while a `notify_on_complete` process it started is still running, the turn waits for that
process (bounded by `terminal.oneshot_completion_wait_seconds` and `--run-budget`), hands the model the
exit code and output, and continues, so the result is never lost when the run exits. That allowance is
one deadline for the turn, not a fresh wait each time the model ends its answer again, and a one-shot
run sends no `heartbeat_seconds` updates. Cron jobs, Kanban
workers, stateless API requests and delegated subagents keep the previous behaviour because they cannot
receive a later completion, as does any agent with
`display.background_process_notifications: off` (completions never start an agent turn there); there a
second unchanged `poll` gets a note pointing at a blocking `wait` instead. Checking
a process whose completion goes to someone else (another session's process, or a subagent's process
that was not handed off) also stays plain polling. Admin-managed settings and `${VAR}` values count.
To keep plain polling everywhere, set:

```yaml
terminal:
  process_wait_auto_notify: false
```

Text sent to a background process with `process_manage` (`write`, `submit`, `close`) is
checked the way a `terminal` command is whenever it finishes a line, before the line end is
written. Ordinary input (`y`, `print('hello')`) is written as before. What the check reads and
what it does not:
[Text sent to a background process](../security.md#process-stdin).

Completed background commands retain their exit status and captured output in the
active agent. Resume the conversation that launched the command (or its
compressed continuation), then use the original `session_id` with
`process(action="log")` for output and `process(action="poll")` for exit status.
Unrelated conversations and requests without a bound owning session cannot read
retained receipts, even with an exact process handle. `process(action="list")`
also includes retained results for the current task or conversation.

Hermes keeps the newest **64 completed results**, for up to **7 days after
completion**, under `logs/process-results/` in the agent's Hermes home. Each
receipt contains at most the existing rolling **200,000-character output tail**,
with terminal secret-redaction rules always applied, even when live-output
redaction is disabled. Receipts expire on subsequent
result reads or writes. Recovery does not rerun commands or replay completion
notifications. This preserves work that finished while the parent was alive;
it does not keep unfinished children alive after a timeout or crash.

## Sudo Support

On an interactive parent session, supported sudo commands use the masked password prompt (cached for the session). This includes literal absolute or quoted executable paths and `env` prefixes with ordinary options and assignments, such as `env -u UNUSED /usr/bin/sudo id`. Passwordless sudo does not need a prompt. You can also configure `SUDO_PASSWORD` in your agent's `.env` file on the agent machine. It is sent to whichever terminal backend runs the command, so set it to the sudo password of that backend (the remote host for SSH, the container user for Docker), not to a password that belongs to a different machine. Programs running in a container, cloud sandbox or remote backend can read the password there, so use one that is only valid in that environment, or set up passwordless sudo in its image; Hermes logs a one-time warning the first time it sends a sudo password to a backend other than the local one.

Where the backend's sudo supports an askpass helper (`sudo -A`) and its temp directory allows running a small helper script, the password is handed to each sudo invocation through that helper, so other commands in the same command line never read it from stdin. Otherwise, and for commands that already pass their own `-S` or `-A`, the password goes to sudo through its stdin.

A password Hermes pipes to sudo is masked by its exact value in later tool results, transcripts and logs of that agent, wherever it appears. Masking needs at least 4 characters after surrounding whitespace is trimmed: a shorter sudo password is still used, but it is not masked. A short password that is an ordinary word (`true`, `sudo`) also masks that word in other text, including the field names of a tool's JSON result.

Shell payloads such as `bash -c 'sudo id'`, `env -S` split strings, dynamic executable paths, and unrecognized `env` options are not interpreted by the password rewriter. Invoke sudo directly when you need the interactive prompt. This handling does not change approval rules or the guard against agent-supplied sudo passwords.

Delegated subagents cannot open a password prompt: their concurrent work does not have a serialized human password channel. Run the command in the parent session instead, or provision `SUDO_PASSWORD` locally. Messaging/headless sessions do not have a secure password reply channel; never send passwords in chat.

:::warning
On messaging platforms, if sudo fails, the output includes a tip to add `SUDO_PASSWORD` to `~/.hermes/.env`.
:::
