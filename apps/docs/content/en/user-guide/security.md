---
sidebar_position: 8
title: "Security"
description: "Security model, dangerous command approval, user authorization, container isolation, and production deployment best practices"
---

# Security

Hermes Agent is designed with a defense-in-depth security model. This page covers every security boundary — from command approval to container isolation to user authorization on messaging platforms.

## Overview

The security model has eight layers:

1. **User authorization** — who can talk to the agent (allowlists, DM pairing)
2. **Dangerous command approval** — human-in-the-loop for destructive operations
3. **File write safety** — denylist and optional write sandbox for `write_file`/`patch`
4. **Container isolation** — Docker/Modal (and the Singularity plugin) sandboxing with hardened settings
5. **MCP credential filtering** — environment variable isolation for MCP subprocesses
6. **Context file scanning** — prompt injection detection in project files
7. **Cross-session isolation** — sessions cannot access each other's data or state; cron job storage paths are hardened against path traversal attacks
8. **Input sanitization** — working directory parameters in terminal tool backends are validated against an allowlist to prevent shell injection

## Dangerous Command Approval

Before executing any command, Hermes checks it against a curated list of dangerous patterns. If a match is found, the user must explicitly approve it.

### Approval Modes

The approval system supports three modes, configured via `approvals.mode` in `~/.hermes/config.yaml`:

```yaml
approvals:
  mode: smart                     # smart | manual | off
  scope: dangerous                # dangerous | all — see "Approving every tool call" below
  timeout: 300                    # seconds to wait for user response (default: 300)
  cron_mode: deny                 # deny | approve — what cron jobs do when they hit a dangerous command
  single_query_mode: deny         # deny | approve — what single-query (-q) sessions do on a dangerous command
  unattended_mode: deny           # deny | approve — what webhook/API sessions and turns Hermes starts itself do on a dangerous command
  mcp_reload_confirm: true        # /reload mcp asks before invalidating the MCP tool cache
  destructive_slash_confirm: true # /clear, /new, /reset, /undo prompt before discarding state
```

The full set of keys:

| Key | Default | What it controls |
|---|---|---|
| `mode` | `smart` | Approval policy for dangerous shell commands — see the table below. |
| `scope` | `dangerous` | `dangerous` asks only for flagged commands and protected paths. `all` asks a present human before **every** tool call — see [Approving every tool call](#approve-every-tool-call). |
| `timeout` | `300` | Seconds Hermes waits for an approval reply before timing out. |
| `discord_prompt_timeout` | `300` | Seconds Discord's interactive buttons (approvals, clarify, update and slash-command prompts) stay clickable; minimum 30. See [Discord](./messaging/discord.md). |
| `cron_mode` | `deny` | How [cron jobs](./features/cron.md) behave headlessly when they trigger a dangerous-command prompt. `deny` blocks the command (the agent must find another path); `approve` auto-approves everything in cron context, unless the cron run is also a `-q` session whose `single_query_mode` is `deny`: when contexts stack, any `deny` blocks. |
| `single_query_mode` | `deny` | How one-shot [`hermes chat -q`](./cli.mdx) sessions behave when they trigger a dangerous-command prompt. A `-q` session runs a single turn and exits with no user waiting to answer prompts; `deny` blocks the command (the agent must find another path), `approve` auto-approves everything in single-query context, unless the run is also a cron job whose `cron_mode` is `deny` or, outside cron, on an unattended platform or in a turn Hermes started by itself while `unattended_mode` is `deny`: when contexts stack, any `deny` blocks. Mirrors `cron_mode`. |
| `unattended_mode` | `deny` | How sessions on unattended programmatic platforms (webhook, msgraph_webhook, api_server) behave when they trigger a dangerous-command prompt. These surfaces have no human who can answer `/approve`, so instead of blocking for the full approval timeout, `deny` blocks the command instantly (the agent must find another path) and `approve` auto-approves everything in unattended context, unless the run is also a `-q` session whose `single_query_mode` is `deny`. A cron job follows `cron_mode`, not `unattended_mode`, even on these platforms. Exception: an api_server session whose client can answer the card (`/v1/runs` and streaming chat completions, via `POST /v1/runs/{id}/approval`) still gets the approval request. The same mode governs a turn Hermes starts by itself in a chat or local session: a [Kanban](./features/kanban.md) card's completion waking its subscriber (`notify+wake` / `wake`), a background process's notification and an async delegation's result. Nobody typed those turns, so they never post an approval card. A person's steer joining such a turn makes it attended again. Mirrors `cron_mode`. |
| `approvers` | `["*"]` | Who may answer a pending approval from a messaging chat. `["*"]`: any admitted member. `[]` or a list of user ids: the requester, those ids and the platform admins only — see [Who can answer an approval in a shared chat](#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers). |
| `approvers_only` | `false` | Opt-in for independent approval of dangerous commands: the requester is not automatically trusted, only explicitly listed ids or chat-scope admins may approve. Deny remains available to admitted members. Use a finite `approvers` list (not `["*"]`). |
| `shared_chat_always` | `true` | Set `false` to drop **Always Allow** from dangerous-command cards in a group, channel or shared thread where `approvers` is narrowed or `approvers_only` is on. A typed `/approve always` there is granted for the session only and writes nothing to `command_allowlist`. See [Who can answer an approval in a shared chat](#who-can-answer-an-approval-in-a-shared-chat-approvalsapprovers). |
| `ask_in_local_turns` | `{execute_code: false, browser_exec: false}` | Opt-in, one entry per script tool, written as a nested mapping (`ask_in_local_turns: {execute_code: true}`); a bare `true` on the block does nothing. When a tool's entry is true, a turn you typed in a local CLI, TUI, Desktop or ACP session gets the same whole-script approval for that tool that a messaging turn gets. See [`execute_code` scripts](#execute-code-scripts). |
| `mcp_reload_confirm` | `true` | When true, `/reload mcp` asks before rebuilding the MCP tool set. Rebuilding invalidates the provider prompt cache (tool schemas live in the system prompt), so the next message re-sends full input tokens. Users who click **Always Approve** flip this key to `false`. |
| `destructive_slash_confirm` | `true` | When true, destructive session slash commands (`/clear`, `/new`, `/reset`, `/undo`) prompt before discarding conversation state. Three-option dialog (Approve Once / Always Approve / Cancel) routed through native yes/no buttons on Telegram, Discord, and Slack; text fallback elsewhere. Users who click **Always Approve** flip this key to `false`. The TUI also honors this setting for its `/clear`, `/new`, and `/reset` modal; `HERMES_TUI_NO_CONFIRM=1` force-skips that modal regardless of the configured value. |

| Mode | Behavior |
|------|----------|
| **smart** (default) | Use an auxiliary LLM to assess risk. Low-risk commands (e.g., `python -c "print('hello')"`) are auto-approved for that command only. Genuinely dangerous commands are auto-denied. Commands with a specific serious risk (a force push to `main`, stopping a service, discarding uncommitted work) escalate to a manual prompt. One class never reaches the auxiliary LLM: `osascript` that can destroy work the agent did not create (closing a document with `saving no`, quitting an app, deleting files, sending keystrokes, `do shell script`), or whose script is not visible on the command line. Only the operator can consent to that, so it always prompts, and the answer covers that one command. |
| **manual** | Always prompt the user for approval on dangerous commands. |
| **off** | Disable all approval checks — equivalent to running with `--yolo`. All commands execute without prompts, and write calls on `trust: untrusted` MCP servers run without the trust prompt. An MCP server's declared spend limit still asks (see [YOLO mode](#yolo-mode)). |

:::warning
Setting `approvals.mode: off` disables all safety prompts. Use only in trusted environments (CI/CD, containers, etc.).
:::

### Preapproved-only chats (`/approvals preapproved`)

`/approvals preapproved` makes **one chat** run only what is already authorized, without changing the profile's `approvals.mode`. Anything that would ask you is refused at once instead of waiting: a flagged shell command, an `execute_code` script, a protected or approval-required file write, a plugin-flagged action (for example a domain a plugin has not approved), and every MCP consent request (a write on a `trust: untrusted` server, connection changes, server elicitations). The agent is told the item was skipped and must not retry it another way.

Things that run without a prompt keep running: ordinary reads, commands that match your allowlist, and patterns you approved earlier for this session or always. Every stricter rule (hardline blocklist, `approvals.deny`, unattended deny modes) still applies first, so the mode can only turn a prompt into a refusal.

`/approvals` shows how many items were skipped so far; repeating `/approvals preapproved` keeps the list. Choosing a mode turns it off, lists the skipped items (secrets in them are masked; past the latest 50 the reply says how many more were skipped), and prompts return for the next action. Choosing the mode the profile already has (for example `/approvals smart` on a Smart profile) ends it without changing `config.yaml`, so it works on a managed or read-only profile too; choosing a different mode also saves that mode as usual. Ending the chat clears it; a compression or `/branch` continuation keeps it.

It cannot be turned on while approvals are bypassed (`--yolo`, `/yolo` or `approvals.mode: off`); turn the bypass off first. A bypass turned on afterwards does not lift it: the chat keeps refusing until you end preapproved-only. It is available from the classic CLI and messaging chats (including turns a managed worker runs, whose skipped items join the chat's list); the TUI and Desktop approval picker refuse it.

### YOLO Mode

YOLO mode bypasses **all** dangerous command approval prompts for the current session. It can be activated three ways:

1. **CLI flag**: Start a session with `hermes --yolo` or `hermes chat --yolo`
2. **Slash command**: Type `/yolo` during a session to toggle it on/off
3. **Environment variable**: Set `HERMES_YOLO_MODE=1`

The `/yolo` command is a **toggle** — each use flips the mode on or off:

```
> /yolo
  ⚡ YOLO mode ON — all commands auto-approved. Use with caution.

> /yolo
  ⚠ YOLO mode OFF — dangerous commands will require approval.
```

YOLO mode is available in both CLI and gateway sessions. `/yolo` applies only to the session it was typed in. It is saved with the session, so it survives a restart: a messaging chat keeps it across gateway restarts, and the TUI and the Desktop app keep it when you reopen or resume the session. On a messaging platform, `/new` and `/resume` start the next conversation with approvals back on.

On a messaging platform, turning YOLO **on** takes a gateway admin (`allow_admin_from` / `group_allow_admin_from`, the same check `/approvals` uses; with no admin list set, every allowed user counts as one) and a chat only you are in: a DM or a per-user group session. It is refused in a chat or thread several people share (a shared thread, a group with `group_sessions_per_user: false`, a Slack group DM, an ntfy topic, a webhook route), because every member would inherit the bypass. Turning it **off** has no admin or shared-chat check, but the sender still needs access to `/yolo` itself (an admin, or a user whose `user_allowed_commands` / `group_user_allowed_commands` lists it).

When YOLO is active, Hermes shows two persistent visual reminders so it's hard to forget that approval prompts are bypassed:

- A red banner line at session start when YOLO is already active: `⚠ YOLO mode — all approval prompts bypassed`. Hidden when YOLO is off so the default banner stays uncluttered.
- A `⚠ YOLO` fragment in the status bar across all width tiers, updated live as you toggle YOLO on or off (rich-text renderer and plain-text fallback).

:::danger
YOLO mode disables **all** dangerous command safety checks for the session — **except** the hardline blocklist and the question before [erasing a disk](#erasing-a-disk) (see below). Use only when you fully trust the commands being generated (e.g., well-tested automation scripts in disposable environments).
:::

YOLO and `approvals.mode: off` also skip the [`trust: untrusted`](../reference/mcp-config-reference.md) MCP prompt: a write-capable tool on an untrusted server runs without asking, with each source's usual reach. `/yolo` covers only the chat it was typed in (another chat is still asked); `--yolo` and `HERMES_YOLO_MODE` cover the sessions of the Hermes process they were given to; `approvals.mode: off` covers every chat and cron job of that agent. They do **not** skip:

- **An MCP server's spend limit.** A call that would take the chat past a declared [`spend_limit`](./features/mcp.md#tool-costs-and-spend-limits) still asks, and where nobody can answer (a cron job, `hermes chat -q`) it is refused. The limit is a budget you set, not a safety prompt.
- **Questions from an MCP server** ([elicitation](./features/mcp.md#mcp-elicitation-support)), permission forms included: the server is asking you, not Hermes.
- **Payment-card fill prompts** from the [credential vault](./features/credential-vault.md#paying-and-filling-addresses), which hand a card to a page, and MCP event subscriptions, which install a standing trigger.

For destructive session slash commands (`/clear`, `/new` / `/reset`, `/undo`, `/quit --delete` — `/exit --delete` is an alias), the CLI also prompts for confirmation before running them. See [Slash Commands — Confirmation prompts for destructive commands](../reference/slash-commands.md#confirmation-prompts-for-destructive-commands).

### Supervised-gateway lifecycle restriction

The terminal tool has a separate, non-overridable guard against stopping or
restarting the gateway from inside its own supervised process. A self-restart can
terminate the tool before it finishes and cause a supervisor/auto-resume loop.
User approval, YOLO mode, and `force=True` do not bypass this guard.

The guard also refuses process killers aimed at the interpreter image the gateway
runs as — `taskkill /F /IM python.exe`, `taskkill /FI "IMAGENAME eq python.exe"`,
`Stop-Process -Name python`, `pkill -9 python3`, `killall python`, `pkill -f python`,
and name-derived kills such as `pgrep python | xargs kill` — because a supervised
gateway is literally a `python` process and such a command takes it (and the agent's
own turn) down. Kills scoped to a process the agent owns pass: the `proc_*` id of a
background job (`process(action="kill", …)`) or an explicit PID
(`taskkill /F /PID <pid>`, `kill <pid>`). Other image names (`taskkill /F /IM notepad.exe`)
are unaffected. The guard is active under every generated launcher — systemd unit,
launchd plist, s6 run script and the Windows Scheduled Task — via the
`HERMES_SUPERVISED_CHILD` marker they export.

On macOS, executed `launchctl submit` and `launchctl bootstrap` commands are
restricted **regardless of the job label**. This is a conservative registration
restriction intended to catch indirect restart helpers with neutral labels, not
an inspection of the target plist. It also rejects independent scheduled jobs
with `RunAtLoad=false` and no `KeepAlive` key; rejection does **not** establish that
the job uses KeepAlive or controls Hermes.

For authorized LaunchAgent maintenance, use a separate shell outside the running
gateway. Some independent `load`/`unload` commands currently pass the label-based
checks, but that is not a target-verified exemption or a supported way to evade a
`bootstrap` rejection. Read-only `launchctl print` is not a lifecycle operation.
After external maintenance, distinguish the on-disk plist from the loaded job:
validate the plist and read back the loaded schedule before reporting activation.

A tool rejection means the command did not execute through that tool call. An
assistant declining to issue a call is a separate model decision; changing models
does not change the terminal guard's policy.

### Hardline Blocklist (Always-On Floor)

Some commands are so catastrophic — irreversible filesystem wipes, fork bombs, shutting the machine down — that Hermes refuses to run them **regardless** of:

- `--yolo` / `/yolo` toggled on
- `approvals.mode: off`
- Cron jobs running in headless `approve` mode
- User explicitly clicking "allow always"
- An internal caller's pre-confirmed command (`terminal(force=True)`, used by the TUI's remote path completion)

The blocklist is the floor below `--yolo`. It trips **before** the approval layer even sees the command, and there's no override flag. Patterns currently covered (not exhaustive; kept in sync with `approval/detection/patterns.py::HARDLINE_PATTERNS`):

| Pattern | Why it's hardline |
|---|---|
| `rm -rf /` and obvious variants | Wipes the filesystem root |
| `rm -rf --no-preserve-root /` | The explicit "yes I mean root" variant |
| `:(){ :\|:& };:` (bash fork bomb) | Pegs the host until reboot |
| `format C:`, `Format-Volume`, `Clear-Disk`, `rd /s /q C:\`, `Remove-Item -Recurse C:\` (a literal `-Include *.tmp` filter and a plain `Clear-Disk -WhatIf` preview stay approvable) | Windows analogues: format/wipe a volume or recursively delete a drive root |
| `Restart-Computer` / `Stop-Computer` (a plain `-WhatIf` preview stays approvable) | Windows analogue of `shutdown`/`reboot` |
| Piping untrusted URLs to `sh` at the rootfs top level | Remote-code-execution attack vector too broad to approve |

If you hit the blocklist, the tool call returns an explanatory error to the agent and nothing runs. If a legitimate workflow needs one of these commands, run it outside the agent. Erasing or formatting a disk (`mkfs`, `dd of=/dev/sda`, `wipefs -a`) is not on this list: a person can approve it, see [Erasing a disk](#erasing-a-disk).

The floor also fails closed on a command whose shell quoting cannot be parsed (`grep 'unterminated`): the error says `malformed executable payload`. Quoting is judged on the command exactly as written, so shell-valid escapes inside a quoted pattern (`grep -o "[^\"]*" file`) are not malformed, and an escaped quote before a separator (`echo "a\"b"; reboot`) does not hide the command that follows it.

Where the dangerous-command checks are active (not in the isolated container backends under **Container bypass** below, where only deny rules apply), a command that may expand a variable as a prompt string (any `${name@P}`, quoted, commented or not) or that contains the text `PS4` anywhere (it is expanded as a prompt string for each `set -x` trace line, and a name glued to an option such as `printf -vPS4` still sets it) is handled like a command too complex to scan fully; both are also looked for after `$'…'` escapes are decoded (`bash -c $'${a@\x50}'`). Only a person may approve such a command, once (smart approval does not decide it), and YOLO, `approvals.mode: off` and unattended approve modes refuse it. With Bash's `promptvars` option (on by default), prompt expansion runs command substitutions held in such a value, which the scan reads as plain data. Because quoting cannot be judged reliably here, a literal `@P}` or `PS4` in a quoted argument (a `grep` pattern, an `echo` text) gets the same prompt. The other `${name@…}` transforms (`@Q`, `@E`, `@A`, `@U` and so on) do not perform prompt expansion and are unaffected.

### Erasing a disk

Erasing, formatting or overwriting a disk is not on the blocklist, because wiping a spare disk is a normal job, but
Hermes asks a person every single time:

| Command | On |
|---|---|
| `wipefs -a`, `sgdisk --zap-all`/`--clear`, `blkdiscard`, `shred`, `mke2fs`, `mkswap`, `newfs_*`, `diskutil eraseDisk`/`zeroDisk`/`partitionDisk` | A whole disk, partition or LVM/RAID volume (`/dev/sda1`, `/dev/disk0`, `/dev/mapper/*`) |
| `mkfs`, `mkfs.ext4` and the other `mkfs.*` | Anything, a disk image included |
| `dd of=` and `>` (`cat x > /dev/sda`) | A disk or partition named `/dev/sd*`, `/dev/nvme*`, `/dev/hd*`, `/dev/vd*`, `/dev/xvd*` or `/dev/mmcblk*` |

- **With a person there** (CLI, TUI, Desktop, a messaging app) the card shows the full command and the disk, also under
  `--yolo`, `/yolo` and `approvals.mode: off`. The answer is **once** or **deny** and covers that one command. It cannot
  be saved, a `command_allowlist` entry does not skip it, and smart approval does not decide it.
- **With nobody there** (cron, `-q`, `hermes -z`, webhook and API sessions without a client that answers, turns Hermes
  starts itself, a pre-confirmed internal command) it is refused, also with `cron_mode`, `single_query_mode` or
  `unattended_mode` set to `approve`. The message says to run it from an interactive chat. The direct `!command` route
  has no prompt, so it is refused there too: ask the agent to run it.

Hermes recognizes these commands by their text. It does not look up what a path points to, so a relative path
(`../dev/sda`), a symlink to a disk, or a device name held in a variable can get past the question. It guards against
accidents and is not a security boundary: to protect a disk from the agent, run Hermes as a user or in a container that
cannot write to it.

Rehearsals (`wipefs -n`, `mke2fs -n`, `sgdisk --pretend`), disk images and loop devices (except with `mkfs`), and
commands sent to another machine (`ssh host '...'`, `adb shell ...`, `fastboot ...`) are not affected, and neither is an
isolated container backend. `dd` or `>` onto any other disk path (`/dev/rdisk4`, `/dev/disk/by-id/*`), as when flashing an SD card, is an
ordinary prompt that YOLO skips and a saved approval covers. A line that also holds a command from the blocklist above
(`mkfs.ext4 /dev/sdb1 && reboot`) is refused.

### User-Defined Deny Rules (`approvals.deny`)

The hardline blocklist is fixed and code-shipped. `approvals.deny` is its user-editable counterpart: a list of glob patterns that block matching terminal commands unconditionally — **before** `--yolo`, `/yolo`, and `approvals.mode: off` are consulted. Use it to run yolo-with-exceptions: "let the agent do everything, except these specific things, ever."

```yaml
approvals:
  deny:
    - "git push --force*"
    - "*curl*|*sh*"
    - "dd if=* of=/dev/*"
```

Details:

- Patterns are [fnmatch](https://docs.python.org/3/library/fnmatch.html) globs (`*`, `?`, `[...]`) matched **case-insensitively** against the whole command text and individual executable-command candidates. `git push --force*` matches `git push --force origin main` but not `git push origin main`.
- Matching runs over the same normalized/deobfuscated command variants the dangerous-pattern detector uses, so simple quoting tricks (`git pu""sh --force`) don't slip past a rule. Those variants also read a quoted command word or option word made only of plain characters as the shell passes it, so `git push '--force'`, `git reset --'hard'` and `rm "-rf" build` are caught like their unquoted spellings (the hardline floor and the dangerous-command prompt read the same variants). That pass leaves the quotes on every other word, and on text containing spaces, globs, `~`, `$`, or separators; the executable candidates below are still matched with their argument quotes removed.
- Executable candidates retain the literal path and also match its basename: `sudo *` covers `/usr/bin/sudo -n id` and `./sudo -n id`. A path-specific rule such as `/usr/bin/sudo *` does **not** become a rule for every binary named `sudo`.
- Quote-aware parsing exposes commands after assignments, leading redirections, `;`, `&&`, `||`, pipelines, groups, command substitutions, and ordinary `if`/`then`/`else`/`do` transitions. Supported launchers include `sudo`, `env`, `command`, `exec`, `nohup`, `setsid`, `time`, `nice`, `timeout`, `stdbuf`, `ionice`, `chrt`, `taskset`, and `chroot`. Known option operands are skipped; `command -v`/`-V` lookups are not executions. Shell `-c` payloads are inspected recursively. Literal executable-and-argument strings in `env -S` / `--split-string` use GNU quoting and escapes (including `\_` word boundaries and `\c` termination), with the remaining command arguments appended; shell punctuation inside those arguments stays data unless an actual shell `-c` consumes it. `env -a` / `--argv0` values are arguments, not executable names. Shell and GNU split-string comments do not introduce executable candidates.
- In the additional executable candidates, whitespace **between** words is collapsed, but quoted argument content and argument paths are retained. An exact rule such as `git status` therefore also matches `env git\tstatus; echo done` (where `\t` represents a tab). Quoted mentions such as `echo 'sudo -n id'` are not promoted to commands. Existing whole-input globs such as `*sudo*` still intentionally match mentions anywhere.
- **YAML quoting:** always quote patterns. A bare leading `*` is a YAML alias and fails to parse; `{`, `!`, and `: ` have their own YAML meanings. Single quotes are safest for shell-ish content.
- User-defined deny rules apply to all terminal backends, including isolated containers, before any backend-specific approval shortcut.
- A pre-confirmed internal command (`terminal(force=True)`) skips the approval layer (the prompt, smart approval, the allowlist, and the `cron_mode` / `single_query_mode` / `unattended_mode` deny) but not the floor: deny rules, the hardline blocklist and the `sudo -S` guard still apply, a command that [erases a disk](#erasing-a-disk) is refused, and a command too long or complex for the hardline scan to read to the end is refused, as it is under YOLO and `approvals.mode: off`. In an isolated container only the deny rules apply, as for any other command there.
- A denied command returns a BLOCKED error to the agent telling it not to retry or rephrase. Nothing runs.
- A `config.yaml` that cannot be read or parsed keeps its rules through the last-known-good copy. When there is none (typically a file that has never loaded on this machine) and the file might declare a `deny` or `tools` key, or cannot be read at all, **every** terminal command is blocked until the file is fixed (`hermes config check`): rules that could not be read are not treated as an empty list. A file that isn't UTF-8 text (for example UTF-16, which Windows PowerShell 5.1's `>` writes) counts as unreadable. A broken file that never mentions `deny` or `tools` keeps working as before.

Like the rest of the approval config, changes take effect immediately (the config cache is mtime-keyed) — no session restart needed.

:::note[Threat model]
Deny rules are a shell-command policy, not a complete shell interpreter or an OS capability sandbox. Normalization does not resolve arbitrary variables (including GNU `env -S` `${NAME}` expansion), aliases, functions, renamed binaries, scripts, interpreter programs, or every shell/launcher grammar (for example, case-pattern syntax, clustered launcher options, or options embedded inside an `env -S` string). Do not use a basename deny rule as a guarantee that a capability cannot be reached by other means. For containment, use OS permissions and an isolated backend with appropriately restricted mounts, credentials, and network access. This matching behavior does not change the configured approval mode or the empty-deny-list default.
:::

### Per-Tool Approval Policy (`approvals.tools`)

Command globs cover the terminal, but the agent has many other tools: `send_message`, `write_file`, browser automation, every connected MCP tool. `approvals.tools` sets a permission level per tool: **allow** (default), **ask** (pause for your approval before every run), or **deny** (never).

```yaml
approvals:
  tools:
    send_message: ask                         # confirm before messages leave your account
    "mcp__gmail__*send*": ask                 # globs work: every send tool of one MCP server
    "mcp__gmail__*draft*": allow              # drafts stay on your account: no prompt
    "send_message(target=discord:*)": deny    # one destination is never allowed
    browser_navigate: deny                    # never allow, even under yolo
```

Details:

- A rule is a tool name or [fnmatch](https://docs.python.org/3/library/fnmatch.html) glob, matched case-insensitively. Add `(argument=glob)` to narrow it to calls whose argument matches: `send_message(target=telegram:*)`, `"mcp__gmail__*(to=*@example.com)"`. The rule matches if any value the argument carries does: each entry of a list or nested object, each comma- or semicolon-separated item of a text value, and the bare address inside `Name <addr>`, so `to=*@blocked.example` still catches `"ok@a.example, Bob <bad@blocked.example>"`. Surrounding whitespace is ignored, and a missing argument reads as the tool's default (`send_message` without `action` is a `send`) or as empty.
- **The strictest matching rule decides: `deny`, then `ask`, then `allow`.** Order and specificity never loosen a rule, so `send_message: allow` next to `"send_*": ask` still asks, and a denied target stays blocked whatever else matches.
- Values are exactly `allow`, `ask` or `deny`. An unknown value, a malformed rule, a blank or non-string key, or a non-mapping `approvals.tools` **blocks** the call, so a policy you wrote is never silently skipped. A `config.yaml` that fails to parse keeps enforcing the last-known-good copy's rules; with no such copy, every tool call is blocked when the file might declare a `tools` key or cannot be read at all, while a broken file that never mentions `tools` (or `deny`) leaves tools running as if no policy were set. The model sees only a generic "could not be evaluated" message; the specific problem is logged as a warning (`hermes logs`).
- **`ask`** uses the same approval prompt as dangerous commands (CLI prompt, native buttons on messaging platforms). The prompt names the rule that asked and shows the tool's arguments (secrets redacted), and a `session` / `always` answer covers only that exact call: approving `send_message` to Alice does not approve a message to Bob.
- The decision is made by Hermes from your config, never by a model: the smart-approval reviewer is not consulted, and nothing the agent reads (a web page, an email) can change it.
- Preview a rule set before you rely on it. `hermes approvals test --tool send_message --args '{"target": "discord:123"}'` prints the call as an approval prompt would show it (secrets redacted), the verdict, the rule that decided it and every rule that matched, without running, prompting or saving anything (exit 0 allow, 2 ask, 3 deny; `--json` for scripts).
- An ask rule names the tool explicitly, so it fires **even under `--yolo` / `/yolo` / `approvals.mode: off`**, and it is never auto-approved: cron jobs, `-q` runs and other contexts with nobody to answer block the call (`cron_mode: approve` does not cover it), and so do subagents under `delegation.subagent_auto_approve: true`. `deny` beats every bypass too.
- Both tool dispatch paths enforce the policy on the final arguments (after plugin hooks and `tool_execution` middleware): the agent loop, and direct calls from `execute_code` scripts, Tool Search `tool_call`, and connector batches. Built-in, MCP and plugin tools are all covered. The terminal tool keeps its own command-level pipeline; use `approvals.deny` for command granularity, and `terminal: ask` only if you want every shell command gated.
- With [`approvals.scope: all`](#approve-every-tool-call) or an [approval tool](#approval-tools), the policy and those prompts are one decision, so a call gets **at most one card**: a `deny` rule refuses before anything is asked; an `ask` rule's card shows what the call will do (a file tool's change, the paths or the command and its directory, a tool's declared preview) and still covers only those exact arguments; an `allow` rule covers the call without the full-scope card; with no matching rule the full-scope card asks, with its own grants.

### Approval Timeout

When a dangerous command prompt appears, the user has a configurable amount of time to respond. If no response is given within the timeout, the command is **denied** by default (fail-closed).

An expired prompt cannot be reopened: the pending entry is discarded and the agent is told not to retry on its own within that turn. To run the operation after all, send a new message asking for it (for example "go ahead and run that now") — the agent issues a fresh tool call, which raises a fresh approval card, and a "once" approval applies only to that call. A timeout is not counted as a denial, so asking again is never penalized.

You can still keep the answer you would have given for next time. When the expired prompt offered **Always** (the command is a kind Hermes may remember, not a one-run class such as a command too complex to scan), its request carries a `rule_proposal` listing the exact pattern keys **Always** would have saved. A client calls `approval.save_rule` with that request's id to add them to this profile's `command_allowlist`. The expired command stays refused and is never run by this call. A late **Approve** on the old request is still rejected. The rule is checked against the current policy and saved to the profile that asked, and a request id is saved only once (`already_saved`), unless its rule has since left `command_allowlist`, in which case saving it again restores it. The save must satisfy the same approval policy as an **Always** answer to the original prompt: with `approvals.approvers_only` set, or `approvals.approvers` narrowed to a list without `"*"`, a client that cannot identify an approver is refused (`not_allowed`). If the config write fails, a managed install refuses it, or the file read back after the write does not hold the rule (for example, an administrator pinned `command_allowlist`), the call returns `not_saved`, nothing is approved, and the same request can be saved again later. A second save of the same request while the first is still writing waits for its outcome instead of reporting it saved early. The next matching command then runs without a prompt. Expired requests are kept only in the running Hermes process, for 30 minutes each and at most 8 per chat; restarting Hermes or ending the chat discards them. This applies to sessions the TUI gateway serves directly. Sessions owned by the unified gateway do not offer it yet.

Configure the timeout in `~/.hermes/config.yaml`:

```yaml
approvals:
  timeout: 300  # seconds (default: 300)
```

### What Triggers Approval

The following patterns trigger approval prompts (defined in `approval/gate.py`):

| Pattern | Description |
|---------|-------------|
| `rm -r` / `rm --recursive` | Recursive delete |
| `rm ... /` | Delete in root path |
| `chmod 777/666` / `o+w` / `a+w` | World/other-writable permissions |
| `chmod --recursive` with unsafe perms | Recursive world/other-writable (long flag) |
| `chown -R root` / `chown --recursive root` | Recursive chown to root |
| `mkfs` | Format raw block device (asked every time, see [Erasing a disk](#erasing-a-disk)) |
| `dd if=` | Disk copy |
| `tee`, `cp`, `mv` or `install` onto a disk, and `dd of=` or `>` onto a disk, partition or RAID volume such as `/dev/rdisk4`, `/dev/disk/by-id/*` or `/dev/mapper/*` (`/dev/sda` and the like: see [Erasing a disk](#erasing-a-disk)) | Write to block device |
| `DROP TABLE/DATABASE` | SQL DROP |
| `DELETE FROM` (without WHERE) | SQL DELETE without WHERE |
| `TRUNCATE TABLE` | SQL TRUNCATE |
| `> /etc/` | Overwrite system config |
| `systemctl stop/restart/disable/mask` | Stop/restart/disable system services |
| `kill -9 -1` | Kill all processes |
| `pkill -9` | Force kill processes |
| Fork bomb patterns | Fork bombs |
| `bash -c` / `sh -c` / `zsh -c` / `ksh -c` | Shell command execution via `-c` flag (including combined flags like `-lc`) |
| `python -e` / `perl -e` / `ruby -e` / `node -c` | Script execution via `-e`/`-c` flag |
| `curl ... \| sh` / `wget ... \| sh` | Pipe remote content to shell |
| `bash <(curl ...)` / `sh <(wget ...)` | Execute remote script via process substitution |
| `tee` to `/etc/`, `~/.ssh/`, `~/.hermes/.env` | Overwrite sensitive file via tee |
| `>` / `>>` to `/etc/`, `~/.ssh/`, `~/.hermes/.env` | Overwrite sensitive file via redirection |
| `git checkout --force`, `git switch --discard-changes` / `--force` | Discards uncommitted changes |
| `git push --mirror` / `--prune` (not with `--dry-run`) | Deletes remote branches missing locally |
| `xargs rm` | xargs with rm |
| `find -exec rm` / `find -delete` | Find with destructive actions, in any `-exec` and behind a wrapper (`-exec sudo rm`) |
| `cp`/`mv`/`install` to `/etc/` | Copy/move file into system config |
| `sed -i` / `sed --in-place` on `/etc/` | In-place edit of system config |
| `pkill`/`killall` hermes/gateway | Self-termination prevention |
| `gateway run` with `&`/`disown`/`nohup`/`setsid` | Prevents starting gateway outside service manager |
| `docker stop/kill/restart`, `docker compose down/stop/kill/restart` | Container lifecycle (also catches global flags and `docker-compose`) |
| `docker`/`podman` `rm`, `container rm/remove`, `volume rm/remove/prune`, `container/system prune`; `podman system reset`; `docker compose rm` / `docker-compose rm` | Container and volume destruction (`image rm`/`rmi`/`network rm` stay ungated: a pull or recreate restores them) |
| `docker -H`/`--host`/`--context`, `DOCKER_HOST=`/`DOCKER_CONTEXT=` | Docker daemon redirect — the command targets a different (often remote) daemon |
| `docker context use` | Switches the default daemon for all future docker commands |
| `podman --remote`/`-r`/`--url`/`--connection`/`--identity`, `CONTAINER_HOST=` | Podman remote daemon redirect |
| `osascript` or `osacompile` whose script closes, quits, saves, deletes, moves, writes, sends keystrokes/clicks or runs `do shell script` / Terminal's `do script` (any JXA `-l JavaScript` program counts; `¬` continuations and comments are read through), or whose script comes from a file, pipe, `$VAR`/`$(...)` expansion or a carrier (`sh -c`, `eval`, `ssh`, `xargs`, ...) | AppleScript can discard the operator's unsaved work in any app. Always a manual, one-time prompt, even in `smart` mode. Detection is a command-line heuristic, not a boundary. Read-only literal scripts (`get name of first application process whose frontmost is true`, `activate`, `display notification`) are not flagged |

:::info
**Container bypass**: When running in `docker`, `modal`, `daytona`, or `vercel_sandbox` backends (or a container plugin backend such as `singularity` or `sprites`), dangerous command checks are **skipped** because the container itself is the security boundary. Destructive commands inside a container can't harm the host. On Docker Desktop and OrbStack a networked container can still reach services on the host's loopback address; set `terminal.docker_network: false` to cut it off.
:::

A cron job or `-q` run with nobody to answer refuses these commands. If a job needs a forced checkout (for example
`git fetch origin main && git checkout -f FETCH_HEAD`), allow only that instead of setting `cron_mode: approve`:

```yaml
command_allowlist:
  - "git checkout --force (discards uncommitted changes)"
```

The entry also applies when the checkout follows other harmless commands, as in `cd repo && git checkout -f main`.

For a mirror or prune push the refusal names the entry to add. `git push --all/--mirror (includes the default branch)`
allows `git push --mirror`, and `git push --mirror/--prune (deletes remote branches missing locally)` is needed for
`--prune`. **Upgrading:** a mirror job you already allowed with the first entry keeps running unchanged.

### Remote repository writes with nobody present

A turn a person asked for merges, publishes and pushes with no prompt: an attended session, or your own
`hermes chat -q`. A turn Hermes started by itself (a cron job, a webhook/API or other unattended platform
session, or a turn a Kanban wake, a background process or a delegation result started), when its
`cron_mode`/`unattended_mode` is `deny`, refuses these instead:

- `gh pr merge`
- `gh repo delete`, `edit`, `archive`, `unarchive` and `rename`
- `gh secret` and `gh variable` `set` / `delete`
- `gh issue delete` and `gh issue transfer`
- `gh workflow run`, and `gh run rerun` / `cancel` / `delete` (its own rule key)
- `gh release create` / `gh release delete`, and `gh release edit` (its own rule key)
- `gh api` writes: `-X`/`--method` POST, PUT, PATCH or DELETE, field flags (`-f`/`-F`/`--input`) on a REST endpoint, and GraphQL mutations
- `git push` to `main` or `master` (including `HEAD:main`, `+main`, `:main` and `--delete main`), `git push --all` and `--mirror`, past any git global options (`git --git-dir=<repo>/.git push origin main`)

A `-q` run counts as yours unless a Hermes turn launched it. A `hermes chat -q` that a Hermes turn
ran (from its terminal tool, a background process, `execute_code` or a delegate) and every
[Kanban](./features/kanban.md) worker is that turn's request, not yours: under
`single_query_mode: deny` it refuses the writes above too, so a woken turn cannot get a merge through
by running `hermes chat -q "merge PR 5"`. The terminal tool stamps each command it runs, and the `-q`
reads only its own environment, never the processes above it, so a `-q` you type in your own shell
is always yours. Under a pseudo-terminal such a Hermes-launched `-q` still runs single-query instead
of opening an interactive session. A command that deliberately strips the stamp is not caught.

`hermes -z` is the scripted one-shot: with nobody to answer a prompt, a run that you or your script starts
approves flagged commands and `execute_code` scripts without asking (the hardline blocklist and `approvals.deny`
still apply). A `hermes -z` that a Hermes turn ran follows `single_query_mode` like a `-q`, so by default it
blocks them. Set `approvals.single_query_mode: approve` if your agent's own one-shot runs need them.

A push to any other branch still runs, so cron jobs and woken turns keep pushing their work branches.
So do the other `gh` subcommands: opening, reviewing, commenting on, editing and closing pull requests and
issues is ordinary unattended work. `gh repo sync --force` and `gh release upload --clobber` are not refused
either: the rules for these subcommands do not read options.
To let an unattended job run a refused command, add its rule key (shown in the refusal, e.g.
`git push to main/master (default branch)`) to `command_allowlist`, or set the context's mode to `approve`.

All of this comes on top of the dangerous-command rules above, which still apply to every push, your own `-q` runs
included: a force, mirror or prune push asks first, and is refused where nobody can answer.

### What a connected-app action will do

When a plugin rule asks you to approve a call to a connected app (for example sending mail through
Gmail), the Desktop approval card shows what the call will do, read from the call's own arguments
rather than from the agent's description:

- **Sends to** / **Draft for** / **Deletes in**: every recipient or channel the call names. A draft
  says that nothing is sent.
- **Acts as**: the signed-in account the app last reported for a call on it. Until a call on that app
  has run since Hermes started, the card says the account is not known yet.
- **Not read by Hermes**: attachments the card did not open, by name, and any recipient it could not
  read. A call naming no recipient the card can read says "recipients not read by Hermes".
- Whether the action can be undone, or that Hermes can't tell.

Gmail, Outlook and Slack send, draft and delete actions get this summary; other apps keep the plain
card. **Allow this session** and **Always allow** cover the same action, recipients and account only:
a call to someone new, or as a different account, asks again. A call the card cannot fully name (a
reply or a stored draft, whose recipients come from the thread; an account not known yet) is approved
one call at a time, and two such calls running at once each ask for their own answer. Connecting,
reconnecting, renaming or removing an account clears the account the cards name until the next call
reports it. Hermes compares the account it has recorded for the app with the one the card named when
your answer arrives and again before every request that would send the call (after any attachments
are staged, and before each retry, including one under the tool's literal name); if the record changed,
the call is not sent. If that happens before the first request, the call never ran. If it stops a
retry after an earlier request was already sent and its outcome is unknown (the connection dropped,
the gateway answered 5xx, or a success reply was cut off), only the retry is stopped: the original
action may have completed. The result then says so (`OUTCOME_UNKNOWN`), and the agent is told not to
resubmit it until its outcome has been checked, since a new call would be a new request. In both
cases the newer account record is kept. Hermes never sends an automatic fallback (the older request
form an earlier gateway needs, or the tool's literal name after the usual one was not found) while
an earlier request's outcome is unknown, even when the account did not change: the fallback is a new
request the gateway cannot match to the first, so it could repeat the action. The result is
`OUTCOME_UNKNOWN` then too. The answer that invited the fallback was a gateway answer that did not say
which account the call runs as, so, as after any such answer, Hermes drops the account it recorded for
the app (unless that answer reported the account) and the next call on the app asks again instead of
reusing an approval given for that account. The same applies when the retry itself fails (an expired connection,
another error, or a refused sign-in) or cannot be sent at all (the sign-in is no longer available):
the result is `OUTCOME_UNKNOWN`, written by Hermes whatever the gateway's answer says, and it keeps
only what repairs the connection (the reconnect link or card), never an instruction to send the call
again. The result is also `OUTCOME_UNKNOWN` when the last request Hermes sent may have run the call
and no answer to it showed how it ended, even when every earlier request was proven never to reach the
gateway: its answer was lost or unreadable (the connection dropped after it may have connected, a
success reply was cut off, or the reply could not be read or held no result for the call), or it
arrived whole without the call's outcome (a timeout, whether the gateway's `PROVIDER_TIMEOUT` or a
proxy's 504 page, a bad-gateway page or other 5xx, a gateway failure, or a redirect). A success reply
read whole is always kept. If saving a file that reply returned then fails on your side, the result
reports that download failure, although the gateway already reported the action as completed. A
failure that settles the call (the request or its arguments rejected,
the app not connected, the provider's own error or rate limit, the policy check unavailable), read
whole after requests proven never to reach the gateway, keeps its own guidance. A redirect from the
gateway is not followed, so it cannot resend the call past that check.
Attachments staged before that check may already be in the gateway's file storage.
This checks Hermes's own record, not the app: a change Hermes has not been told about, or one made
after the call is sent, is not caught.
A plugin that changes who a call reaches after you approved it (its recipients, or the
thread, draft, message or account it acts on) is refused.

The account is the one the app reported for the last call, so a change made outside Hermes (on the
app's own site) shows on the card only after the next call on that app reports it. When calls on the
same app run at once, the report of the call that started last is kept: an earlier call whose answer
arrives later does not replace it or void a card naming it. A call that failed before the gateway
answered anything about it (a missing or refused file, staging that never connected, the app turned
off for this agent) says nothing about the account, so it leaves the recorded account, and any open
card naming it, as they were.

### `execute_code` Scripts [#execute-code-scripts]

A script run by [`execute_code`](./features/code-execution.md) can call `subprocess`, `os` or `shutil` directly, and those calls never pass through the patterns above. Messaging, API and other gateway sessions therefore ask once for the whole script before it starts; a denied or unanswered script never runs. `cron_mode`, `single_query_mode` and `unattended_mode` decide the script at once, as they decide a command; YOLO and `mode: off` skip the prompt.

`browser_exec` gets the same whole-script prompt: its Python runs in a Browser Harness process on the Hermes host, whichever browser it drives and whatever `terminal.backend` is set to. The prompt also shows the workspace `agent_helpers.py` the harness imports before the script and the workspace `.env` it loads into its environment (as the `KEY=value` lines the harness reads, secret-looking values masked). A call that would prompt but whose workspace files cannot be shown in full (too large, not a regular file, or a `.env` that sets a variable inside a multi-line value, which the harness reads one line at a time) is refused before anyone is asked. The harness loads only the approved bytes of both files: a file rewritten or removed after the prompt stops the run (retry to be asked again). The harness daemon a call starts (a separate interpreter that inherits the harness's environment and reads `.env` again) does not start on a rewritten `.env`; one removed before it starts is simply not read again. This covers the workspace files only, not what the approved code itself reads or runs. Configured decisions that show nobody the script (`cron_mode`, `single_query_mode`, `unattended_mode`, YOLO, `mode: off`, an earlier "session"/"always" answer) decide `browser_exec` exactly as they decide `execute_code`: they read no workspace file, so an unshowable one refuses nothing, and they apply no pin. Its approvals are stored under their own key, so approving `execute_code` for a session does not approve `browser_exec`, and the reverse.

Local sessions (classic CLI, TUI, Desktop, ACP editor) follow the interactive CLI's rule instead. Under `manual` (and `smart`), a turn the session's viewer typed gets **no whole-script approval**: Python-level file and process operations inside the script run without a prompt, and only the script's `terminal()` calls ask, each on the session's own prompt, as in the CLI before the one-gateway runtime. The exemption needs both a turn the viewer submitted and a viewer attached who can answer approvals when the script starts. These keep the whole-script approval in a local session:

- turns nobody typed in it: plugin `inject_message` turns, delegation completions, background-process and watch-pattern notices, `/loop` ticks, heartbeats, hosted-room tasks
- `delegate_task` children and `/bg` / `/btw` side tasks
- a viewer's turn that runs while no viewer who can approve is attached

To be asked in the turns you type as well, turn it on per tool:

```yaml
approvals:
  ask_in_local_turns:
    execute_code: true   # execute_code scripts in the turns I type go through approval too
    browser_exec: true   # the same for browser_exec
```

Both entries are off by default, and nothing above changes until one is set. With an entry on, a turn you typed is decided the way a messaging turn is: under `manual` the prompt carries the whole script (the classic CLI shows its first lines and a **Show full command** choice) and a denied or unanswered script never runs; under `smart` the reviewer reads the script first and may approve it without a prompt; YOLO and `mode: off` still skip it. Allowing it for the session covers every later script of that tool in the session, not only the one shown. **Always** saves the tool's name in the profile's `command_allowlist` (when the file can be written), which every session of that profile shares: it ends the prompt in messaging and API sessions too, and an entry already there keeps the prompt from appearing. Each profile reads its own value, and an administrator can pin it in the [managed scope](./managed-scope.md). The key adds no prompt anywhere else: cron jobs, `-q` runs, subagents and side tasks are decided as before.

[`approvals.tools`](#per-tool-approval-policy-approvalstools) is the stricter choice: `execute_code: ask` there needs a person's answer for every script not yet allowed, in every session and under YOLO too. A session or Always answer covers only that exact script, and a script nobody has allowed is blocked where nobody can answer (cron jobs, `-q` runs).

### Approving every tool call (`approvals.scope: all`) [#approve-every-tool-call]

The pattern list only covers shell commands, so a model can reach a file the terminal refused through `read_file`, `write_file` or `search_files`. With `approvals.scope: all`, every tool call asks first: file tools, meta tools (`tool_call`, `execute_code`'s own tool calls, connector entries), `delegate_task`, memory and MCP tools, and **each** terminal command. The check runs with the [`approvals.tools`](#per-tool-approval-policy-approvalstools) policy, as one decision on the final arguments at both dispatch paths, under the real tool name: a `deny` rule refuses without a card, an `ask` rule's card replaces this one, and an `allow` rule covers the call. A call you already approved through a plugin's `approve` hook is not asked again.

"Allow for this session" and "Always" are bound to one tool and a scope, never to the bare tool:

| Tool | A grant covers |
|---|---|
| `read_file`, `search_files` | calls of that tool inside the session workspace, or only the exact outside path that was asked |
| `write_file`, `patch` | calls of that tool inside the workspace, or only the exact outside file(s); a `write_file` grant does not cover `patch` |
| `terminal` | that exact command in that working directory only; every other command is asked. A command the dangerous-command check flags is asked by that check instead (once, with its own rules: the selected approval transport, once-only answers for commands it could not fully read, Desktop batching) |
| any other tool | every call of that tool |

The prompt shows the change, not the raw arguments, and it is computed by the tool's own pre-write step on the same backend, so the matcher, escape corrections, BOM handling and CRLF preservation are the ones that will run. The first row names the file and line; the changed lines follow directly (`-` old, `+` new), so even the CLI panel's short view shows them. `write_file` shows the changed lines against the existing file, or the first lines of a new one; a `patch` that will not match says so instead of showing a change. V4A patches (with or without `mode: patch`) are shown as the model wrote them and scoped by the files their headers name. A command that matches a dangerous pattern is asked by the dangerous-command check, under its "Dangerous Command" title; other calls are titled "Command approval" or "Tool approval: `<tool>`".

`tool_search`, `tool_describe`, `todo_list` and `clarify` are never asked. The [hardline floor](#hardline-blocklist-always-on-floor) and [`approvals.deny`](#user-defined-deny-rules-approvalsdeny) are checked **before** the prompt, so a command that can never run is blocked without asking; an approved command is not asked again by the dangerous-pattern prompt. YOLO and `mode: off` skip the gate.

Every decision is recorded on the tool message's `display_metadata` as `approval` (kept in the session transcript, never sent to the model), for example `{"decision": "approved", "by": "user", "choice": "once", "scope": "this exact command in /home/me/project only"}`; a flagged command handed to the dangerous-command check is recorded as `{"decision": "deferred", "to": "command_guard"}`. `by` is `user`, `session_grant`, `permanent_grant`, `bypass` (YOLO / `mode: off`), `subagent_auto_approve`, `rule` (a deny rule or floor), `unreachable`, `plugin_approve` (a plugin hook's approval), `replay` (a replayed call answered from its stored decision), `approvals_tools_grant` or `approvals_tools_allow` (an `approvals.tools` grant or allow rule); a decision on an `approvals.tools` card also carries `"rule": "approvals.tools"`. Decisions are also logged (`tool approval:` in `agent.log`). A refused call still shows as a failed tool line with its reason, in the CLI and in a subagent's live transcript.

Only sessions with a human who can answer are gated. Single-query (`-q`, `hermes -z`), cron and unattended platforms keep the pattern-only behaviour. `delegate_task` children are gated too: a synchronous child's prompts reach you while the parent's turn is running, and it shares the parent session's grants. An approval prompt can only reach you while a turn is running, so with `scope: all` a `background: true` request runs the child synchronously instead (the result carries a note saying so); YOLO and `mode: off` keep background delegation. If a child still ends up outside a running turn, a call that needs approval is refused at once with a "do not retry" reason (grants you already gave still apply). In the classic CLI a child cannot prompt, so `delegation.subagent_auto_approve` answers (default: deny). A child's turn budget is `delegation.max_iterations` (default 250), separate from `agent.max_turns`. Two paths are outside the gate: a plugin calling `ctx.dispatch_tool` directly, and the Codex app-server runtime's native shell and patch tools (they use Codex's own approvals).

### Tools that ask before they act (preview + apply) [#approval-tools]

A tool can declare itself an **approval tool** when it is registered (built-in or plugin): it supplies a `preview(args)` that renders the exact change, and an `apply(args, decision_id)` that performs it. For such a tool:

- **It is asked under every `approvals.scope`,** including the default `dangerous`. This is the tool author's opt-in, not a change to your defaults; tools that declare nothing behave exactly as before.
- **The approval card shows the tool's own preview** (for example the exact message a send tool will post, or the exact amount a spend tool will charge) instead of the raw arguments. `write_file` and `patch` declare a preview this way too, which is what the `scope: all` card shows for them.
- **`apply` runs only from the approved arguments.** The approval mints a decision bound to a digest of the exact arguments; dispatch runs `apply` only for a call whose arguments hash to it, and the plain handler is never called.
- **It runs at most once per decision.** Decisions are kept in `approvals/decisions.db` under your Hermes home. A replayed or retried tool call (same session, tool call id and arguments) finds its decision and returns the stored result, exactly as the first run returned it, without asking or running again (also when a plugin hook asked for approval). After 30 days the stored result is dropped but the decision is kept, so a replay of an old call is still never run again. If Hermes stopped while `apply` was running, the decision is reported as `UNCONFIRMED`: the change may or may not have happened, so it is not re-run and the model is told to check instead.
- YOLO / `mode: off` approve it like any other gated call (still once per decision); cron, `-q` and unattended platforms follow `cron_mode`, `single_query_mode` and `unattended_mode` (default: deny). A plugin `pre_tool_call` hook that returns `{"action": "approve"}` for the call counts as the approval. A call that reaches the tool without passing the gate (for example `ctx.dispatch_tool`) is refused rather than run.

The decision id is recorded on the tool message's `display_metadata.approval` as `decision_id`.

### Text sent to a background process [#process-stdin]

A shell or interpreter started as a background `terminal` command reads further commands from its stdin. Text sent there with `process_manage` (`write`, `submit`, `close`) is checked as the text of a `terminal` command is: the deny rules, the hardline blocklist and the patterns above apply, and a flagged line gets the same prompt, or the same `cron_mode`, `single_query_mode` or `unattended_mode` decision. A refused call writes nothing. A process that has exited or has no stdin answers with that error and nobody is asked.

The check reads finished lines. Text sent without a line end is written at once and remembered; when a later call ends the line (a line end, an end-of-input character, or `close`), the line is checked as a whole, the new part is also checked on its own, and the call is written only if both pass. Several lines finished by one call are checked together. Remembered text is dropped only where the program's line is over: at a newline, or at the Enter a PTY gets, unless a backslash continues the line. Text before an end-of-input character, before a `close` on a PTY, or before a carriage return on a pipe stays remembered. Text from a refused line that was already written stays typed into the process and is checked again with whatever ends that line.

Length alone never refuses input. An unfinished line is remembered whole up to 4,096 characters, the longest text without a command separator that the check reads, so a line up to that length is checked as one line however many calls it took. Past that it is checked as it stands, where a part can be refused that the whole line would not be, and only its last 2,048 characters are carried on. Text too large for the check to read as one command (for example more than 4,096 characters with no command separator or line end in it, or more than 128,000 characters in all), which `terminal` refuses unread, is checked here in overlapping windows of 4,096 characters, each starting 2,048 after the one before, and all of them before any of it is written. In such text a flagged command spread wider than the overlap can go unrecognised, and a window can be refused where the whole text would pass. Each window is one more check: very large input takes noticeably longer to send.

This is the same text check, with the same limits, and it reads the text sent, not what the program makes of it. It does not follow state a program keeps from one line to the next (a shell variable set on one line and used on a later one), editing keys and control characters, or input a program acts on before a line ends.

### Approval Flow (CLI)

In the interactive CLI, dangerous commands show an inline approval prompt:

```
  ⚠️  DANGEROUS COMMAND: recursive delete
      rm -rf ~/old-project

      [o]nce  |  [s]ession  |  [a]lways  |  [d]eny

      Choice [o/s/a/D]:
```

The four options:

- **once** — allow this single execution
- **session** — allow this pattern for the rest of the session
- **always** — add to permanent allowlist (saved to `config.yaml`)
- **deny** (default) — block the command

For the first half second after the prompt appears in the CLI or TUI, Enter and number keys that would allow the command are ignored, so a keystroke meant for the input line (sending a message just as the prompt pops up) cannot approve it. Deny works right away. In the TUI, Esc denies too. In the classic CLI Esc does nothing here: choose deny, or press Ctrl+C, which denies and also stops the current turn.

#### Why you are being asked

Every approval prompt in the CLI, the TUI, the desktop app and messaging platforms carries one
line saying why it asked. It names the policy that asked (Manual mode, smart review escalating or flagging the
command, or a kind of command that is approved one run at a time), the part of the command a
saved approval already covers when only part of it is new, and, for recognized Git verbs and chmod modes, a summary of the closest saved
`command_allowlist` rule that did not match. Saved targets and other arguments stay out of the prompt.
Saved command rules never match commands joined by shell operators.
A **session** answer covers only the chat it was given in, so the same command in another chat
asks again; the line says so. It reads only the asking chat's and profile's own approvals:
it never names another chat or another profile, and it never suggests a broader grant. In
the desktop app the line links to **Settings → Safety**. On messaging platforms it follows the
flagged reason, and a card that runs out of room shortens this line first.

### Approval Flow (Gateway/Messaging)

On messaging platforms, the agent sends the dangerous command details to the chat and waits for the user to reply:

- Reply **yes**, **y**, **approve**, **ok**, or **go** to approve
- Reply **no**, **n**, **deny**, or **cancel** to deny

When several commands wait in one chat (parallel subagents, for example), a **yes** or a plain `/approve` approves none of them, because Hermes cannot tell which prompt you read. It replies with a numbered list: use the buttons on the command's own card, `/approve 2` for one command (`/approve 2 session` works too; `/approve command 2` while a job card is waiting as well), or `/approve all`. A number stays with its command, so an old number never approves a newer command or a job (while a job card waits, `/approve jobs 1` picks a job). `/deny` still denies the oldest one.

A messaging approval never asks you to approve a command you cannot read in full. When the command is too long for the approval card, Hermes first sends the whole command as its own message (split across several messages if needed), and the card says the preview was shortened. If the full command cannot be shown (the send fails, or the command itself contains a triple-backtick fence), the card offers **Deny** only. Review such a command in the CLI or the desktop app. On platforms that cut long messages instead of splitting them (ntfy, DingTalk, Photon, LINE), the plain-text prompt puts the answer instructions before the command. When the command would still be cut, the prompt offers only `/deny` and shows the same "preview shortened" notice.

The `HERMES_EXEC_ASK=1` environment variable is automatically set when running the gateway.

#### Who can answer an approval in a shared chat (`approvals.approvers`)

By default any member admitted to the chat can answer a pending approval, whoever's message raised it. In a group, channel or shared thread you can bind each approval to the person who asked instead:

```yaml
approvals:
  approvers: []            # default ["*"]: any admitted member answers
  # approvers: ["U024BE7LH", "123456789"]   # requester + these chat user ids + admins
```

With `approvers` narrowed from `["*"]`, only these people can approve or deny a command:

- the user whose message started the turn that raised it;
- the user ids listed in `approvers`, using each platform's own id form (Slack `U…`, Telegram numeric id, Matrix `@user:server`, or the IRC nick, which identifies a person only on a network that [enforces nick registration](./messaging/irc.md#access-control));
- the platform's admins of the chat the approval came from: `allow_admin_from` in a DM, `group_allow_admin_from` in a group (the same scopes slash commands use; a DM admin is not a group admin), from the agent whose bot received the chat. On IRC these lists match the nick only, with the [same limit](./messaging/irc.md#access-control).

In a group, channel or shared thread (not a DM), a narrowed `approvers` (or `approvers_only: true`) also changes the card itself:

- **It says who can answer**, under the deadline line: *Who can answer: Alice, a listed approver or an admin.* With `approvers_only: true` it reads *Who can approve: a listed approver or an admin. Anyone here can deny.* The plain-text `/approve` prompt carries the same line.
- **Optionally, it offers no Always Allow.** By default the card keeps Always Allow, and an Always answer there writes a permanent `command_allowlist` rule that later covers every member's identical command. Set `shared_chat_always: false` to keep every answer inside this chat's session: the card offers Allow Once, Allow Session and Deny, and a typed `/approve always` (or an older client's Always) is treated as Allow Session. The command runs, and Allow Session lets matching commands through for the rest of this chat's session (not only this one request), but nothing is written to `command_allowlist`. In a `/approve all always` batch each request gets its own widest offered tier, so a request that still offers Always keeps its permanent rule.

A shared-chat setup that names the reviewers, keeps the requester from approving their own command and never turns an answer into a permanent rule:

```yaml
approvals:
  approvers: ["U024BE7LH"]   # who may approve; the requester is not one by default
  approvers_only: true        # anyone admitted may still deny
  shared_chat_always: false   # no Always Allow in shared chats
```

Identical commands raised at the same time by two different requesters get one prompt each, so one requester's answer never decides the other's. A turn that carries messages from two members (follow-ups merged while the agent was busy) has no single requester: its approvals go to the listed approvers and admins only.

When anyone else clicks a button, adds a reaction, or sends `/approve`, `/deny` or a bare "yes", they get *Only &lt;name&gt; can answer this approval.* The command stays pending, so the requester can still answer it. Where the platform supports a private reply, only the clicker sees that note: a Slack ephemeral message, a Discord ephemeral reply, a Telegram callback alert, a Feishu toast or a Teams card response. Matrix, WhatsApp and the relay post it in the chat instead. A bare "yes" or "no" from an account the platform marks as a bot never answers an approval, even when that bot may answer it: it is read as conversation, and the bot has to send `/approve` or `/deny`, which runs only if the chat's admin list or allowed-commands list [permits that bot to](./messaging/index.md#other-bots-in-a-chat) (being listed in `approvers` is not enough). The relay marks no sender as a bot, so list peer bots in its [`bot_users`](./messaging/index.md#other-bots-in-a-chat) there.

The same rule covers the other prompts a member can answer for someone else: a slash-command confirmation (`/reload mcp`'s Approve Once / Always / Cancel) and the agent's clarify question (a choice button, "Other", or a typed answer). Another member's tap gets the same note and the prompt stays pending; another member's typed message is handled as their own message, never as the answer.

**With slash admin gating (`allow_admin_from` / `group_allow_admin_from`) set for the chat's scope**, the default `approvers: ["*"]` no longer means "any admitted member": answering an approval is `/approve` or `/deny`, and answering a slash-command confirmation runs that command, so only someone allowed to run that command in the chat can answer, on every path (button, reaction, typed `/approve`, bare `yes` / `always`, typed confirm reply). That is the scope's admins, plus members whose `user_allowed_commands` lists `approve` (who may then also deny) or `deny` (deny only), or the confirmed command. Anyone else, the member whose message raised the approval included, can answer neither way: they get *⛔ /approve is admin-only here* and the prompt stays pending for an admin, or is denied when it times out.

When both are set, a narrowed `approvers` takes precedence: it is the explicit answer to "who approves", so the requester, the listed ids and the scope's admins answer with a button, reaction or bare "yes", as described above, whatever `user_allowed_commands` says. Typing `/approve` or `/deny` is itself a slash command, so it still needs that command's permission.

| Config for the chat's scope | Who can answer |
|---|---|
| neither | any admitted member; a bot only with `approve` / `deny` or the confirmed command in `user_allowed_commands` |
| `allow_admin_from` only | admins, plus members with `approve` (approve or deny) / `deny` (deny only) or the confirmed command in `user_allowed_commands` |
| `approvers` narrowed (with or without `allow_admin_from`) | the requester, the listed ids, the scope's admins |

A DM with the bot's owner keeps working when the owner is on the DM admin list. Clarify questions are not commands and only follow `approvers`.

Discord interactions through the relay are checked more tightly. The relay forwards a Discord button press or application command (such as `/approve` or `/deny`) without checking who sent it. So under `approvers: ["*"]`, a member answers with one only once the relay has delivered one of their messages to this gateway (since it last started); anyone else must be the requester or one of the scope's admins, on top of the rules above. Other senders get the same note and the prompt stays pending. Any other Discord interaction (an application command such as `/status` or `/new`, a modal) from a sender the relay has not delivered a message from is dropped unless they are one of the scope's admins. When Hermes starts again, a member's application commands do nothing until they have sent a message. Ordinary messages, and button presses on the relay's other platforms, keep the rules above.

Picker cards (`/model`, `/reasoning`, `/fast` and the usage-limit switch offer) and the `/update` Yes/No prompt always belong to the member who opened them, whatever `approvers` says: only that member and the chat scope's admins can tap them or, for `/update`, answer by typing. Anyone else gets the same private note and the card stays open; their typed text is an ordinary message. A member refused an admin-only command therefore cannot apply an admin's open card instead.

The setting is read when the approval is raised, so with multiplexed agents each agent's own `config.yaml` decides. Host surfaces (CLI, TUI, Desktop, the API server) answer as the host and are not affected. Matrix keeps its own stricter `MATRIX_APPROVAL_REQUIRE_SENDER` (default on), except for independently approved exec prompts. QQBot already accepts clicks only from the session's own user.

For a shared Matrix room where another bot can request commands, enable independent approvals rather than relying on the requester identity:

```yaml
approvals:
  approvers: ["@operator:example.org"]
  approvers_only: true
```

This opt-in applies to **dangerous-command approvals** and to an MCP server's [permission forms](./features/mcp.md#mcp-elicitation-support) in a chat, not slash confirmations, clarify questions or host UI approvals. For those requests, only explicitly listed chat user ids and scoped admins can **approve** (once, session, or always; an MCP form offers once only); the requester is not trusted solely for asking. A listed requester can still approve, so omit bot ids from the list. Any admitted chat member can **deny** via a reaction or reply. With `approvers_only: true`, the default wildcard `approvers: ["*"]` grants **no** approval authority by itself (explicit admins still qualify). Matrix allows a separately listed approver to react even with `MATRIX_APPROVAL_REQUIRE_SENDER` enabled, and silently ignores unauthorized exec-approval reactions to avoid bot loops. Typed slash commands still honor the chat's command access policy.

### Permanent Allowlist

Commands approved with "always" are saved to `~/.hermes/config.yaml`:

```yaml
# Permanently allowed dangerous command patterns
command_allowlist:
  - rm
  - systemctl
```

These patterns are loaded at startup and silently approved in all future sessions.

Managed workers (`gateway.managed_workers`) follow edits to this list even while
other settings stay fixed for the turn. Safe mode and `--ignore-user-config`
do not read the profile file for these checks.

If the "always" answer cannot be saved (the file cannot be read or written, or
the install's configuration is managed by a package manager), the approval
still applies in the running Hermes process until it exits, and is not written
to `config.yaml` by that save. It stays process-local, so a later "always" answer
in the same process whose save succeeds may write it to `config.yaml` along
with the new entry.

Entries can be exact command text, a shell-style glob (`podman *`), or a
dangerous-pattern rule key such as `script execution via heredoc` (the key shown
in the approval prompt). Rule keys are honored on every surface, including
unattended ones: a cron job, `hermes chat -q` run or webhook session under
`cron_mode`/`single_query_mode`/`unattended_mode: deny` still runs a command whose
detected rule key is in `command_allowlist`.

The setting must be a list of strings. Legacy installs that stored a list as a
quoted YAML/JSON string recover that list at load time and log a warning to
re-save it with `hermes config edit`. Other malformed values are ignored with
a warning; they never become per-character approvals. Loading does not rewrite
your configuration file.

:::tip
Use `hermes config edit` to review or remove patterns from your permanent allowlist.
:::

:::caution
Hermes re-reads `command_allowlist` before each approval check, so an entry you
add or remove by hand applies to the next matching command in every open chat,
with no restart. While the file cannot be read (for example, a YAML error),
Hermes keeps the list it last read until you fix the file. That includes the chat where you answered `always`: the answer
is stored only in the allowlist, so removing the entry withdraws it there too.
A separate `session` answer you gave in a chat is its own approval and still
covers that chat until the chat ends (`/new`, or close it).
:::

### Mining Approval History (`hermes approvals suggest`)

Instead of answering the same prompt session after session, you can mine your
past approval decisions into allowlist proposals:

```bash
hermes approvals suggest            # dry run — prints a numbered proposal
hermes approvals suggest --apply 1,3  # merge picks into command_allowlist
hermes approvals suggest --json     # machine-readable output
```

The command scans the session database (`~/.hermes/state.db`) for
dangerous-classified commands you approved at the prompt, turns them into
command globs (`docker restart *`), and ranks them by how often you approved
them:

```
Proposed command_allowlist additions (from approval history, last 90 days):

  1. docker restart *    — approved 14x
       class: docker restart/stop/kill (container lifecycle)
       e.g. docker restart web
  2. docker stop *    — approved 9x
       class: docker restart/stop/kill (container lifecycle)
       e.g. docker stop web
```

Safety rules:

- **Nothing is ever applied automatically** — the default run is read-only;
  only an explicit `--apply N[,M...]` writes to `config.yaml`.
- **Only a person's approvals count.** A run that smart approval, an
  allowlist entry, a remembered `session`/`always` answer, YOLO or
  `approvals.mode: off` let through is not counted, and neither is text a
  command printed: only the approval note Hermes records when you approve at
  the prompt.
- **Only reviewed patterns are proposed.** Today that is container
  lifecycle as `docker restart *`, `docker stop *` or `docker kill *`, with
  bare `docker` or `docker` in `/usr/bin`, `/bin`, `/usr/sbin`, `/sbin` or
  `/snap/bin`, spelled exactly. An entry naming any other path would
  auto-approve whatever file is later written there, so `/tmp/docker`, <!-- no-tmp: ok — an agent-writable path suggest refuses -->
  `/opt/…/docker`, `/usr/local/bin/docker` (user-owned under Homebrew) and
  `/usr/bin/../../tmp/docker` are not proposed. Everything else is never proposed, no
  matter how often you approved it: recursive deletes, `sudo` with privilege flags, force pushes,
  reverse shells, gateway restarts and `hermes update`, changes to approval
  settings, uninstalls, inline interpreter and shell `-c` code, every hardline
  class, and any class added later until someone reviews it. `rm -rf build/`
  approved 100 times still never yields an `rm` entry.
- **No pattern wider than its class.** A command whose glob would cover
  more than the class (`timeout 30 docker restart web` → `timeout 30 *`,
  `docker --debug restart web` → `docker *`) is not proposed, and neither is a
  dangerous-class key: a key approves whatever is chained after the command.
- Proposals already in your `command_allowlist` (same text) are skipped.
- **Credentials inside mined commands are masked** (`ghp_…`, `bot<id>:<token>`
  URLs, `KEY=value` assignments, bearer tokens) in both the printed `e.g.`
  examples and the `--json` payload, using the same redactor as terminal
  output. Masked text is never used as an allowlist pattern: a command whose
  glob would embed a credential (`TOKEN=… docker …`) is not proposed. The
  session database itself still holds the command as it was executed.
- An approval counts only from the terminal tool's own result, in the same
  session as the command's call; a note on any other tool's result is
  ignored. A tool-call id that two different commands share anywhere in the
  stored history, inside the `--days` window or not (some providers reuse
  ids), is not counted, and an id repeated with the same command counts
  once, so those providers may see fewer proposals.

Useful flags: `--days N` (history window, default 90), `--min-count N`
(minimum approvals to qualify, default 2), `--limit N`, and `--db PATH`.

## File Write Safety [#file-write-safety]

Before `write_file` or `patch` touches disk, Hermes checks the target path against a denylist and an optional sandbox. Blocked writes return an error to the agent immediately — **there is no approval prompt** and no way to override from the chat UI. The agent sees the refusal in the tool result and reports it.

### Protected paths (always blocked)

These categories are always denied, even when `HERMES_WRITE_SAFE_ROOT` is unset:

| Category | Examples |
|----------|----------|
| OS credential stores | `~/.ssh/` (keys, `authorized_keys`), `~/.aws/`, `~/.kube/`, `/etc/sudoers`, `~/.netrc` |
| Device and kernel pseudo-filesystems | `/dev/`, `/proc/`, `/sys/`, judged on the path as given and on the file it resolves to, so a symlink to `/dev/null` is refused too (on container and remote backends, such as Docker, SSH or Modal, a symlink on the backend's side is not followed). `/dev/shm` stays writable as ordinary scratch space. A patch whose delete or move would be refused applies none of its operations. Use the terminal tool when a device or kernel file really has to be written. |
| Hermes secret stores | `.env`, `.anthropic_oauth.json`, `auth/google_oauth.json`, the google-workspace skill's `google_token.json`, `google_client_secret.json` and `google_oauth_pending.json`, Bitwarden and 1Password caches (`bws_cache.json`, `bws_cache.enc.json`, `op_cache.json`), the Photon sidecar token (`photon-sidecar.json`), `vault/`, `browser-profile/`, `mcp-tokens/`, `pairing/` under HERMES_HOME: the active agent, every agent under `profiles/`, and the global root. Control files (`auth.json`, `config.yaml`, `webhook_subscriptions.json`) are read-denied but stay writable. |
| Windows NT/device-namespace paths | `\??\...`, `\\.\...`, `\\?\UNC\...`, `\\?\GLOBALROOT...` — rejected for both reads and writes on every platform. On Windows, merely *resolving* such a path (e.g. `\??\UNC\host\share`) triggers outbound SMB authentication and can leak the user's NTLM hash; the prefixes also bypass normal path normalization. Ordinary extended-length local paths (`\\?\C:\...`) and plain UNC shares (`\\server\share`) are unaffected. |

Project-local `.env`, `.env.local`, `.env.production` and `.envrc` files, and backup copies of `.env` (`.env.bak*`, `.env.pre-docker-migrate.<stamp>`), are **read-denied** anywhere on disk (the file tools refuse to read them) but remain writable: the agent can create or edit them for you, it just cannot read the values back.

Sensitive paths inside the safe root are still blocked — pointing `HERMES_WRITE_SAFE_ROOT` at `$HOME` does not allow writing `~/.ssh/id_rsa`.

The `~` in the OS-credential rows means *every* home a write can land in, not just the process `HOME`: the OS user's real home, the agent home (`{HERMES_HOME}/home` under `TERMINAL_HOME_MODE=profile`, containers and spawned workers, where the process `HOME` is pinned), and named accounts (`~root/.ssh/authorized_keys`). An absolute path to the real home's `~/.aws/credentials` is denied even when the agent process runs with `HOME` pointed elsewhere.

Safe-root violations return `Write denied: '…' is outside HERMES_WRITE_SAFE_ROOT (…)`. Credential-path blocks use `Write denied: '…' is a protected system/credential file.`

**Exception — `~/.ssh/config` is approval-gated, not hard-blocked.** The SSH
*client config* holds no private-key material and editing it (host aliases,
`ProxyJump`, VS Code Remote-SSH targets) is a routine task, so `write_file` /
`patch` route it through the same approve-once/session/always prompt the
terminal tool already uses for `~/.ssh` writes — instead of the flat refusal
that used to apply. It can still carry `ProxyCommand` / `Match exec` directives
that run commands, so the write is never silent. Non-interactive callers (ACP
file bridge, background jobs with no human channel) fail closed. Private keys,
`authorized_keys`, and everything else under `~/.ssh/` remain hard-blocked.

### HERMES_WRITE_SAFE_ROOT (optional sandbox)

When set, `write_file` and `patch` may only target paths inside the listed directory prefix(es). Anything outside is **hard-blocked** — not routed through dangerous-command approval.

- Set automatically in the [official Docker image](https://github.com/NousResearch/hermes-agent) (`HERMES_WRITE_SAFE_ROOT=/opt/data`)
- Supports multiple roots separated by `:` on Unix or `;` on Windows
- **Do not add to `~/.hermes/.env` casually.** If you set it to a project directory, the agent cannot write to `~/.hermes/cron/jobs.json`, agent skills, or other Hermes state outside that prefix

To allow both a workspace and Hermes home:

```bash
export HERMES_WRITE_SAFE_ROOT=/path/to/project:/home/you/.hermes
```

Unset the variable to restore unrestricted writes (subject to the protected-path denylist). Full reference: [HERMES_WRITE_SAFE_ROOT](../reference/environment-variables.md#hermes_write_safe_root).

### Cron and other Hermes state

Do not ask the agent to `patch` `~/.hermes/cron/jobs.json` directly. Use the `cronjob_manage` tool, [`hermes cron`](./features/cron.md), or `/cron` — they update the job store through the supported API. The same applies to other Hermes control files when write safety blocks direct edits.

:::note[Defense-in-depth, not a hard boundary]
Write guards apply to `write_file` and `patch` only, with one exception: the Windows NT/device-namespace row is also enforced on reads — `read_file`, `search_files`, `@file:`/`@folder:` context references and the ACP file bridge all refuse those paths on the raw string, before anything resolves them. The `terminal` tool runs as the same OS user and can still `cat` or overwrite denied paths via shell commands. The denylist reduces accidental damage and gives models a clear stop signal; it does not sandbox a hostile or compromised agent.
:::

## User Authorization (Gateway)

When running the messaging gateway, Hermes controls who can interact with the bot through a layered authorization system.

### Authorization Check Order

The `_is_user_authorized()` method checks in this order:

1. **Per-platform allow-all flag** (e.g., `DISCORD_ALLOW_ALL_USERS=true`)
2. **DM pairing approved list** (users approved via pairing codes)
3. **Platform-specific allowlists** (e.g., `TELEGRAM_ALLOWED_USERS=12345,67890`)
4. **Global allowlist** (`GATEWAY_ALLOWED_USERS=12345,67890`)
5. **Global allow-all** (`GATEWAY_ALLOW_ALL_USERS=true`)
6. **Default: deny**

### Platform Allowlists

Set allowed user IDs as comma-separated values in `~/.hermes/.env`:

```bash
# Platform-specific allowlists
TELEGRAM_ALLOWED_USERS=123456789,987654321
DISCORD_ALLOWED_USERS=111222333444555666
WHATSAPP_ALLOWED_USERS=15551234567
SLACK_ALLOWED_USERS=U01ABC123

# Cross-platform allowlist (checked for all platforms)
GATEWAY_ALLOWED_USERS=123456789

# Per-platform allow-all (use with caution)
DISCORD_ALLOW_ALL_USERS=true

# Global allow-all (use with extreme caution)
GATEWAY_ALLOW_ALL_USERS=true
```

The global allow-all can also live in `config.yaml` as `gateway.allow_all_users: true` (or top-level `allow_all_users: true`); a true value is bridged to `GATEWAY_ALLOW_ALL_USERS` at gateway startup (re-derived on every config load and restart, so flipping it back to `false` closes the gate), an explicit env var wins, and the gateway logs a warning naming `config.yaml` as the grant source. In a multi-agent gateway a secondary agent sets `GATEWAY_ALLOW_ALL_USERS` in its own `.env` (its `config.yaml` is never bridged into the process environment).

:::warning
If **no allowlists are configured** and `GATEWAY_ALLOW_ALL_USERS` is not set, **all users are denied**. The gateway logs a warning at startup:

```
No user allowlists configured. All unauthorized users will be denied.
Set GATEWAY_ALLOW_ALL_USERS=true in ~/.hermes/.env to allow open access,
or configure platform allowlists (e.g., TELEGRAM_ALLOWED_USERS=your_id).
```
:::

### DM Pairing System

For more flexible authorization, Hermes includes a code-based pairing system. Instead of requiring user IDs upfront, unknown users receive a one-time pairing code that the bot owner approves via the CLI.

**How it works:**

1. An unknown user sends a DM to the bot
2. The bot replies with an 8-character pairing code
3. The bot owner runs `hermes pairing approve <platform> <code>` on the CLI
4. The user is permanently approved for that platform

Control how unauthorized direct messages are handled in `~/.hermes/config.yaml`:

```yaml
unauthorized_dm_behavior: pair

whatsapp:
  unauthorized_dm_behavior: ignore
```

- `pair` is the default for chat-style DM platforms. Unauthorized DMs get a pairing code reply.
- `ignore` silently drops unauthorized DMs.
- `decline` sends one short, polite decline ("I can only chat with my owner") instead of a pairing code, then ignores further messages from that sender for 24 hours. Customize the text with `unauthorized_dm_decline_message`.
- Email defaults to `ignore` unless `platforms.email.unauthorized_dm_behavior: pair` is set, because inboxes can contain unrelated unread mail.
- Platform sections override the global default, so you can keep pairing on Telegram while keeping WhatsApp silent.

**Security features** (based on OWASP + NIST SP 800-63-4 guidance):

| Feature | Details |
|---------|---------|
| Code format | 8-char from 32-char unambiguous alphabet (no 0/O/1/I) |
| Randomness | Cryptographic (`secrets.choice()`) |
| Code TTL | 1 hour expiry |
| Rate limiting | 1 request per user per 10 minutes |
| Pending limit | Max 3 pending codes per platform |
| Lockout | 5 failed approval attempts → 1-hour lockout |
| File security | `chmod 0600` on all pairing data files |
| Logging | Codes are never logged to stdout |

**Pairing CLI commands:**

```bash
# List pending and approved users
hermes pairing list

# Approve a pairing code
hermes pairing approve telegram ABC12DEF

# Revoke a user's access
hermes pairing revoke telegram 123456789

# Clear all pending codes
hermes pairing clear-pending
```

:::tip[Docker users: run pairing commands as the `hermes` user]
The official Docker image runs the gateway as the unprivileged `hermes` user
(uid 10000) via `gosu`, but `docker exec` defaults to root. Approval files
created by root are written with mode `0600 root:root` and the gateway
cannot read them — the approval is silently ignored ([#10270][i10270]).

Always pass `-u hermes`:

```bash
docker exec -u hermes hermes-agent hermes pairing approve telegram ABC12DEF
```

If you already ran the command as root and the user is still unauthorized,
restart the container — the entrypoint will fix ownership on the next start.

[i10270]: https://github.com/NousResearch/hermes-agent/issues/10270
:::

**Storage:** Pairing data is stored in `~/.hermes/pairing/` with per-platform JSON files:
- `{platform}-pending.json` — pending pairing requests
- `{platform}-approved.json` — approved users
- `_rate_limits.json` — rate limit and lockout tracking

## Container Isolation

When using the `docker` terminal backend, Hermes applies strict security hardening to every container.

### Docker Security Flags

Every container runs with these flags (defined in `terminal_backends/docker.py`):

```python
_BASE_SECURITY_ARGS = [
    "--cap-drop", "ALL",                          # Drop ALL Linux capabilities
    "--cap-add", "DAC_OVERRIDE",                  # Root can write to bind-mounted dirs
    "--cap-add", "CHOWN",                         # Package managers need file ownership
    "--cap-add", "FOWNER",                        # Package managers need file ownership
    "--security-opt", "no-new-privileges",         # Block privilege escalation
    "--pids-limit", "256",                         # Limit process count
    # no-tmp: ok — configures the sandbox's own tmpfs
    "--tmpfs", "/tmp:rw,nosuid,size=512m",         # Size-limited /tmp
    "--tmpfs", "/var/tmp:rw,noexec,nosuid,size=256m",  # No-exec /var/tmp
]
```

`SETUID`/`SETGID` are **not** in the base list — they're added conditionally when the container starts as root and an init/entrypoint must drop privileges (the s6 privilege-drop path). They're skipped when the container already runs as a non-root `--user`. The `/run` tmpfs is also split out from the base list and mounted per-image (hardened `noexec` by default, `exec` only for s6-overlay images that exec from `/run`).

### Resource Limits

Container resources are configurable in `~/.hermes/config.yaml`:

```yaml
terminal:
  backend: docker
  docker_image: "nousresearch/hermes-sandbox:desktop"
  docker_forward_env: []  # Explicit allowlist only; empty keeps secrets out of the container
  container_cpu: 1        # CPU cores
  container_memory: 5120  # MB (default 5GB)
  container_disk: 51200   # MB (default 50GB, requires overlay2 on XFS)
  container_persistent: true  # Persist filesystem across sessions
```

### Filesystem Persistence

- **Persistent mode** (`container_persistent: true`): Bind-mounts `/workspace` and `/root` from `~/.hermes/sandboxes/docker/<task_id>/`
- **Ephemeral mode** (`container_persistent: false`): Uses tmpfs for workspace — everything is lost on cleanup

:::tip
For production gateway deployments, use `docker`, `modal`, `daytona`, or `vercel_sandbox` backend to isolate agent commands from your host system. This eliminates the need for dangerous command approval entirely.
:::

:::warning
If you add names to `terminal.docker_forward_env`, those variables are intentionally injected into the container for terminal commands. This is useful for task-specific credentials like `GITHUB_TOKEN`, but it also means code running in the container can read and exfiltrate them.
:::

## Terminal Backend Security Comparison

| Backend | Isolation | Dangerous Cmd Check | Best For |
|---------|-----------|-------------------|----------|
| **local** | None — runs on host | ✅ Yes | Development, trusted users |
| **ssh** | Remote machine | ✅ Yes | Running on a separate server |
| **docker** | Container | ❌ Skipped (container is boundary) | Production gateway |
| **singularity** (plugin) | Container | ❌ Skipped | HPC environments |
| **sprites** (plugin) | Cloud microVM | ❌ Skipped | Stateful cloud sandboxes |
| **modal** | Cloud sandbox | ❌ Skipped | Scalable cloud isolation |
| **daytona** | Cloud sandbox | ❌ Skipped | Persistent cloud workspaces |
| **vercel_sandbox** | Cloud microVM | ❌ Skipped | Cloud execution with snapshot persistence |

## Environment Variable Passthrough [#environment-variable-passthrough]

Both `execute_code` and `terminal` strip sensitive environment variables from child processes to prevent credential exfiltration by LLM-generated code. However, skills that declare `required_environment_variables` legitimately need access to those vars.

First-party platform credentials — the `BUZZ_*` variables used by the Buzz messaging platform — are passed through to `terminal` children (foreground and background/PTY spawns) **only when the session is actually operating as a Buzz agent**: the process is a Buzz-ACP managed agent (`BUZZ_MANAGED_AGENT` set by the Buzz Desktop harness) or the live gateway session's platform is `buzz`. This lets a Buzz platform agent invoke its platform-mandated CLI (e.g. `buzz`) from the terminal tool, while Telegram/CLI/cron sessions on the same host keep the variables stripped. Because `_sanitize_subprocess_env` also feeds search workers (e.g. the ddgs web-search subprocess), the computer-use driver binary, and user-script runners (bang `!` commands, quick commands, cron scripts, webhook-filter scripts), those children receive the variables too when spawned from a Buzz session. The carve-out is **terminal-only**: it does not apply to `execute_code`, browser/TUI-host spawns (`hermes_subprocess_env`), Docker/Modal children, or `env_passthrough` registration, which remain sealed.

### How It Works

Two mechanisms allow specific variables through the sandbox filters:

**1. Skill-scoped passthrough (automatic)**

When a skill is loaded (via `skill_view` or the `/skill` command) and declares `required_environment_variables`, any of those vars that are actually set in the environment are automatically registered as passthrough. Missing vars (still in setup-needed state) are **not** registered.

```yaml
# In a skill's SKILL.md frontmatter
required_environment_variables:
  - name: TENOR_API_KEY
    prompt: Tenor API key
    help: Get a key from https://developers.google.com/tenor
```

After loading this skill, `TENOR_API_KEY` passes through to `execute_code`, `terminal` (local), **and remote backends (Docker, Modal)** — no manual configuration needed.

:::info[Docker & Modal]
Prior to v0.5.1, Docker's `forward_env` was a separate system from the skill passthrough. They are now merged — skill-declared env vars are automatically forwarded into Docker containers and Modal sandboxes without needing to add them to `docker_forward_env` manually.
:::

**2. Config-based passthrough (manual)**

For env vars not declared by any skill, add them to `terminal.env_passthrough` in `config.yaml`:

```yaml
terminal:
  env_passthrough:
    - MY_CUSTOM_KEY
    - ANOTHER_TOKEN
```

The [managed scope](./managed-scope.md) can set the same list (an administrator's, or a sandbox launcher's for the variables its children need); a managed list replaces the agent's, and provider credentials are refused from either.

Both lists apply to `terminal`, `execute_code` and `no_agent` cron scripts alike. A declared variable is forwarded with the value of the agent the child runs for: when one process serves several agents (multi-agent gateway, Desktop/dashboard backend) each agent's declared value comes from its own `.env` / secret sources, never from the process environment the launch agent populated, and the launch agent's `.env` credentials are dropped from a served agent's children.

### Credential File Passthrough (OAuth tokens, etc.) [#credential-file-passthrough]

Some skills need **files** (not just env vars) in the sandbox — for example, Google Workspace stores OAuth tokens as `google_token.json` under the active agent's `HERMES_HOME`. Skills declare these in frontmatter:

```yaml
required_credential_files:
  - path: google_token.json
    description: Google OAuth2 token (created by setup script)
  - path: google_client_secret.json
    description: Google OAuth2 client credentials
```

When loaded, Hermes checks if these files exist in the active agent's `HERMES_HOME` and registers them for mounting:

- **Docker**: Read-only bind mounts (`-v host:container:ro`)
- **Modal**: Mounted at sandbox creation + synced before each command (handles mid-session OAuth setup)
- **Local**: No action needed (files already accessible)

A skill's declaration is checked against a deny-list: Hermes refuses its own state (`config.yaml`, `state.db` and its sidecars, `SOUL.md`, `sessions/`, `memories/`, `logs/`, `skills/`, `cron/`, also under `profiles/<name>/`) and the master credential stores, by the declared name and by the file it resolves to, and reports a refused entry as a missing credential file. Other files under `HERMES_HOME` are not refused, so install only skills you trust. The `terminal.credential_files` list below is operator config and is not limited this way.

You can also list credential files manually in `config.yaml`:

```yaml
terminal:
  credential_files:
    - google_token.json
    - my_custom_oauth_token.json
```

Paths are relative to `~/.hermes/`. Files are mounted to `/root/.hermes/` inside the container. This list is read by `terminal_backends/credential_files.py` (`terminal.credential_files`) — it lives under the `terminal:` block but is loaded by the credential-files module, not the core terminal backend, so it isn't part of the bundled `DEFAULT_CONFIG` snapshot.

The [managed scope](./managed-scope.md) can set this list too. From either source, Hermes's own credential stores (`.env`, `auth.json`, `mcp-tokens/` and the other files the agent is denied from reading) are never mounted: an entry that names one is skipped with a warning, as it is when a skill asks for it. The Google Workspace token files above are the exception a skill has as well.

### Borrowed CLI logins (Codex CLI, Claude Code) [#borrowed-cli-logins]

When Hermes has no usable login of its own for `openai-codex` or `anthropic`, it can borrow the Codex CLI's `~/.codex/auth.json` and Claude Code's `~/.claude/.credentials.json` (or Keychain entry) and refresh them on your behalf. Both use single-use, rotating refresh tokens: once two programs hold one token family, whichever refreshes first invalidates the other's copy, which shows up as "I logged in once in the terminal and Hermes keeps failing" (or the reverse). If you run those CLIs alongside Hermes, give Hermes its own login and turn adoption off:

```yaml
auth:
  adopt_external_logins: false   # default: true
```

With the switch off Hermes never reads or refreshes those files: the `claude_code` credential-pool row disappears, `hermes auth list` prints one line saying so, and the log carries one INFO line per process. Only automatic adoption is affected — `hermes auth add openai-codex` still asks before importing an existing Codex CLI login. Automatic recovery also only repairs the credential Hermes already holds: a Codex CLI/Desktop login into a different ChatGPT workspace is refused with a warning (re-authenticate with `hermes auth add openai-codex`), and a login you complete while recovery is running is never overwritten. Add your own logins with `hermes auth add anthropic` / `hermes auth add openai-codex`.

A provider plugin that drives Claude Code itself (for example the Claude Code subscription provider) takes over Claude Code's login while it is enabled: the built-in `anthropic` provider then stops borrowing it, so it no longer shows as signed in through that login or bills requests to it, and `hermes auth list` says which plugin uses it. To keep the built-in `anthropic` provider as well, give it a login of its own with `hermes auth add anthropic`; disabling the plugin brings the borrowing back.

### What Each Sandbox Filters

| Sandbox | Default Filter | Passthrough Override |
|---------|---------------|---------------------|
| **execute_code** | Blocks vars containing `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL`, `PASSWD`, `AUTH` in name, names ending in `_PASS`, database URLs with a password in them, and the secrets installed plugins declare (`type: secret` settings; for plugins other than platform plugins also `requires_env` entries marked `secret`/`password`); only allows safe-prefix vars through | ✅ Passthrough vars bypass these checks |
| **terminal** (local) | Blocks explicit Hermes infrastructure vars (provider keys, gateway tokens, tool API keys) and the secrets installed plugins declare (`type: secret` settings, `requires_env` entries marked `secret`/`password`) | ✅ Passthrough vars bypass the blocklist |
| **terminal** (Docker) | No host env vars by default | ✅ Passthrough vars + `docker_forward_env` forwarded via `-e` |
| **terminal** (SSH) | No host env vars by default | ✅ Passthrough vars forwarded via `SendEnv`; the remote `sshd_config` needs a matching `AcceptEnv` (see [SSH backend](configuration.mdx#ssh-backend)) |
| **terminal** (Modal) | No host env/files by default | ✅ Credential files mounted; env passthrough via sync |
| **MCP** | Blocks everything except safe system vars + explicitly configured `env` | ❌ Not affected by passthrough (use MCP `env` config instead) |

### Security Considerations

- The passthrough only affects vars you or your skills explicitly declare — the default security posture is unchanged for arbitrary LLM-generated code
- Credential files are mounted **read-only** into Docker containers
- Skills Guard scans skill content for suspicious env access patterns before installation
- Missing/unset vars are never registered (you can't leak what doesn't exist)
- Hermes infrastructure secrets (provider API keys, gateway tokens) should never be added to `env_passthrough` — they have dedicated mechanisms. Such a name is refused when declared, and a declared name that a platform adapter claims later (a plugin adapter registering after the skill loaded) stops being forwarded from then on. Hermes' own credentials (bot tokens, the Slack signing secret, dashboard sign-in credentials such as `HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH`, 1Password service-account, Connect and `op signin` session settings) are not inherited by commands the model runs (terminal, `execute_code`, MCP servers) or by credentialed CLIs, and are refused here too; Hermes' own 1Password lookups and a restart of a profile's own gateway keep the ones they use. A credential name carrying the active agent's suffix (`OPENAI_API_KEY_<PROFILE>`, `TELEGRAM_BOT_TOKEN_<PROFILE>`: the form [agent aliasing](secrets/index.md) also applies under the shorter name) is withheld from commands the model runs and refused here like the name it stands for, whether or not aliasing is on; a credentialed CLI or gateway restart that Hermes starts for the agent it was launched as keeps it, and a child of [another served agent](multi-profile-gateways.md) gets it only from that agent's own `.env` or secret source.

## MCP Credential Handling

MCP (Model Context Protocol) server subprocesses receive a **filtered environment** to prevent accidental credential leakage.

### Safe Environment Variables

Only these variables are passed through from the host to MCP stdio subprocesses:

```
PATH, HOME, USER, LANG, LC_ALL, TERM, SHELL, TMPDIR
```

Plus any `XDG_*` variables and `NODE_EXTRA_CA_CERTS`, which adds your company's CA to the ones a Node server already trusts. All other environment variables (API keys, tokens, secrets) are **stripped**.

Proxy settings are not passed, because a proxy address may contain a password and `NO_PROXY` lists internal hosts. `SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` are not passed either, because they replace the CAs a server trusts instead of adding to them. If a server needs any of these, name them in that server's `env`:

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      HTTPS_PROXY: "${HTTPS_PROXY}"
      NO_PROXY: "${NO_PROXY}"   # left out when it is not set
      SSL_CERT_FILE: "${SSL_CERT_FILE}"
```

Variables supplied by an [external secret source](secrets/index.md) (Bitwarden, 1Password, a command helper) are also passed, except Hermes-managed credentials: model-provider keys, tool keys Hermes uses itself, and bot, gateway and relay tokens. That covers every name Hermes reads such a credential by: the numbered rotation keys (`DEEPSEEK_API_KEY_2`), any variable a [credential pool](features/credential-pools.md) entry points at (`source: env:MY_KEY`), any variable the agent's `config.yaml` names as a provider key (`key_env` / `api_key_env` on `model`, `custom_providers`, `providers`, `auxiliary` or fallback entries, or a credential field such as `api_key` written as `${VAR}` / `${env:VAR}`), any variable a remote MCP server's `headers` reference as `${VAR}` or `${env:VAR}`, and the agent-suffixed form the active agent uses (`TELEGRAM_BOT_TOKEN_<PROFILE>`). Those are stripped wherever they are stored. If a server needs one, declare it in that server's `env` (for example `OPENAI_API_KEY: "${OPENAI_API_KEY}"`).

Variables explicitly defined in the MCP server's `env` config are passed through:

```yaml
mcp_servers:
  github:
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-github"]
    env:
      GITHUB_PERSONAL_ACCESS_TOKEN: "ghp_..."  # Only this is passed
```

### Credential Redaction

Error messages from MCP tools are sanitized before being returned to the LLM. The following patterns are replaced with `[REDACTED]`:

- GitHub PATs (`ghp_...`)
- OpenAI-style keys (`sk-...`)
- Bearer tokens
- `token=`, `key=`, `API_KEY=`, `password=`, `secret=` parameters

### Website Access Policy

You can restrict which websites the agent can access through its web and browser tools. This is useful for preventing the agent from accessing internal services, admin panels, or other sensitive URLs.

```yaml
# In ~/.hermes/config.yaml
security:
  website_blocklist:
    enabled: true
    domains:
      - "*.internal.company.com"
      - "admin.example.com"
    shared_files:
      - "/etc/hermes/blocked-sites.txt"
```

When a blocked URL is requested, the tool returns an error explaining the domain is blocked by policy. The blocklist is enforced on `web_extract`, browser navigation, `vision_analyze` and `video_analyze` URLs, and skills hub downloads. A `web_extract` redirect to a blocked host is caught after the provider has fetched it, so the page is withheld from the agent but the host still saw the request. `web_search` takes a query, not a URL, so it is not gated, and its result list is not filtered. Kanban URL attachments, cron URL monitors and gateway media downloads apply only the private-address SSRF check.

See [Website Blocklist](./configuration.mdx#website-blocklist) in the configuration guide for full details.

### SSRF Protection

All URL-capable tools (web search, web extract, vision, browser) validate URLs before fetching them to prevent Server-Side Request Forgery (SSRF) attacks. Blocked addresses include:

- **Private networks** (RFC 1918): `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`
- **Loopback**: `127.0.0.0/8`, `::1`
- **Link-local**: `169.254.0.0/16` (includes cloud metadata at `169.254.169.254`)
- **CGNAT / shared address space** (RFC 6598): `100.64.0.0/10` (Tailscale, WireGuard VPNs)
- **Cloud metadata hostnames**: `metadata.google.internal`, `metadata.goog`
- **Reserved, multicast, and unspecified addresses**

SSRF protection is always active for internet-facing use and DNS failures are treated as blocked (fail-closed), with one exception for proxies, below. Redirect chains are re-validated at each hop to prevent redirect-based bypasses.

When a proxy is configured in the environment (`HTTPS_PROXY`, `HTTP_PROXY` or `ALL_PROXY`), a hostname this machine cannot resolve is allowed through and the proxy resolves it, because networks that only reach the internet through a proxy often block direct DNS. Hermes cannot see which address the proxy picks, so the proxy's own rules must keep internal destinations out of reach. Cloud metadata hostnames, private IP addresses written directly in the URL, and names that do resolve locally to a blocked address are still refused.

The same guard covers fetches whose URL comes from a remote party rather than from you: image/video URLs returned by a generation provider, reference-image URLs a model supplies for edits, pet spritesheets and the petdex manifest, skills-hub index entries, and chat attachments that reach the relay gateway as a public URL. A provider or index that points one of those at a private or metadata address is refused before any connection opens; the operator's own provider `base_url` is not affected — a download fetched directly from your configured `base_url` (the OpenRouter video content endpoint) skips only the private-address class check on that first hop, while the cloud-metadata floor still applies and any redirect it issues is re-validated in full — and an image-generation provider hosted on your LAN needs `security.allow_private_urls: true` (below) for the *result* URLs it returns to be cached locally.

#### Intentionally allowing private URLs

Some setups legitimately need private/internal URL access — home networks that resolve `home.arpa` to RFC 1918 space, LAN-only Ollama/llama.cpp endpoints, internal wikis, and the like. For those cases there's a global opt-out:

```yaml
security:
  allow_private_urls: true   # default: false
```

When on, web tools, the browser, vision URL fetches, gateway media downloads, cron `monitor_url` fetches, and A2A push callbacks no longer reject RFC 1918 / loopback / link-local / CGNAT destinations. Cloud-metadata endpoints (`169.254.169.254`, `metadata.google.internal`, and the like) stay blocked even with this on. **This is a deliberate trust boundary** — only enable it on machines where the agent running arbitrary prompt-injected URLs against the local network is an acceptable risk. Public-facing gateways should leave it off.

The host-substring guard (which blocks lookalike Unicode domain tricks even when the underlying IP is public) stays on regardless of this setting.

The [managed scope](./managed-scope.md) can pin this key (or the legacy `browser.allow_private_urls`). A pinned value decides this guard in either direction: `HERMES_ALLOW_PRIVATE_URLS` and the agent's own keys are read only when the managed scope pins neither. Cloud and CDP browsers also read `browser.allow_private_urls` as their own switch, so pin that key as well to hold them.

#### What `allow_private_urls` covers, and what it doesn't

The setting guards the fetches Hermes makes or hands to a remote browser; it does
not stop every route to a private host. With it `false`:

| Surface | Private URL (`localhost`, `192.168.x.x`, ...) |
|---|---|
| `web_extract` | Refused before any backend is called. With it `true`, hosted extract backends still fetch from their own servers and cannot reach your LAN. |
| `vision_analyze` URL fetches, image/video result downloads, gateway media downloads | Refused |
| `browser_exec` on a cloud provider with `browser.auto_local_for_private_urls: false`, on a `/browser connect` (CDP) endpoint, or with a Docker/SSH/Modal terminal backend | Refused (`Blocked: URL targets a private or internal address`) |
| `browser_cdp` raw CDP calls on those same backends | Refused while a private page is open, and when an absolute `http(s)://` URL the call fetches (a `url` param, a script, injected HTML) is private. A scheme-relative `//host` URL is checked for cloud metadata only |
| `browser_exec` on a cloud provider with `browser.auto_local_for_private_urls: true` (the default) | **Opens**, in a local Chromium sidecar on the Hermes host ([hybrid routing](./features/browser.md#hybrid-routing-cloud-for-public-urls-local-for-lanlocalhost)) |
| `browser_exec` on the local Chromium with a local terminal backend | **Opens**: the browser reaches nothing the terminal can't |
| `terminal` (`curl http://localhost`, ...) | **Opens**: no URL guard |

Cloud-metadata endpoints are refused on every row except `terminal`, sidecar and
local Chromium included: a metadata URL written in `browser_exec` code, in a URL a raw CDP call
fetches, or in a script or HTML it injects is refused before the browser sees it. Raw CDP params the
call never fetches are not checked: typed text (`Input.*`), dialog answers, cookie scope URLs and
request blocking or interception patterns. The check reads the URL literals the agent writes, not a
URL assembled at run time (string concatenation, escapes) or split by a tab or newline the browser drops; it does not watch the browser afterwards, so a public page that redirects to, or
fetches from, a metadata address is not stopped by it. On a cloud VM, block the metadata service at
the network too (IMDSv2 with hop limit 1, a firewall rule). To keep the agent's browser off private hosts while a cloud provider is
configured, set `browser.auto_local_for_private_urls: false`; that matters most on
hosted installs (Docker, a VPS), where the sidecar sees the host's own loopback
services and its LAN.

#### Local proxy fake-ip ranges

A TUN proxy in fake-ip mode (Mihomo/Clash `fake-ip`, Surge enhanced mode) answers DNS with an
address from its own block — `198.18.0.0/15` (RFC 2544 benchmarking) by default — for every name
outside its filter. Those answers are the proxy's sentinel, not an internal host, so the
private-IP guard otherwise rejects every outbound fetch on such a host: `web_extract`, platform
attachment downloads and the browser relay all fail with *URL targets a private or internal
network address* while the request never reaches the network. Declare the block to let the
sentinel through:

```yaml
security:
  fake_ip_ranges:
    - 198.18.0.0/15
```

The [managed scope](./managed-scope.md) can declare the block too, for example a sandbox launcher whose proxy answers DNS this way; the rules below apply to a managed entry the same way.

Empty by default, and narrower than `allow_private_urls`: only the declared blocks get the
exemption, they should be ranges the local proxy owns (the dial still goes to the proxy, which
resolves the real target itself), and loopback, RFC 1918, link-local, CGNAT and cloud-metadata
destinations stay blocked — an entry that overlaps one of those classes (including `0.0.0.0/0`
or `::/0`) is ignored with a warning rather than widening the guard. On a host with a cloud
browser provider, the declared sentinel also stops counting as private for
`browser.auto_local_for_private_urls`, so those pages keep going to the cloud browser.

### Content-Level Command Checks

The dangerous-command detector also flags two content-level shapes that a
destructive-verb list misses:

- A `curl`/`wget` request body that carries a secret: a secret-named variable
  (`-d "k=$OPENAI_API_KEY"`) or a credential file (`-F file=@.env`,
  `-T ~/.ssh/id_rsa`, `--post-file=/etc/passwd`), or a credential file piped into
  an uploading `curl`/`wget`. An `Authorization` header is ordinary API use and
  is not flagged.
- Invisible or bidirectional Unicode control characters (zero-width spaces,
  right-to-left overrides, isolates, and variation selectors that do not follow
  an emoji), which make the command you approve differ from the one that runs.
  Emoji joiner sequences, keycap emoji (`1️⃣`, `#️⃣`), and an emoji's own
  presentation selector (as in folder names like `ℹ️ Info`) are not flagged.

Both go through the normal approval flow like every other dangerous pattern.

Earlier releases bundled the external tirith scanner here. It was removed;
upgrading drops the `security.tirith_*` settings and enables nothing in its place.

### Context File Injection Protection

Context files (AGENTS.md, .cursorrules, SOUL.md) are scanned for prompt injection before being included in the system prompt. The scanner checks for:

- Instructions to ignore/disregard prior instructions
- Hidden HTML comments with suspicious keywords
- Attempts to read secrets (`.env`, `credentials`, `.netrc`)
- Credential exfiltration via `curl`
- Invisible Unicode characters (zero-width spaces, bidirectional overrides)

The translation-and-execution check requires a short language/format clause (for example,
“translate this into a bash script and execute it”). It does not connect translation
and execution verbs across unrelated comma-separated role prose. These patterns are
heuristics, not semantic intent detection.

Blocked project files show a warning:

```
[BLOCKED: AGENTS.md contained potential prompt injection (prompt_injection). Content not loaded.]
```

Your own `SOUL.md` in `HERMES_HOME` is treated differently: it is a file you wrote (file-tool writes to it
need your approval, and project checkouts never supply it), so a scanner hit there **does not block the
file**. Hermes logs a warning naming the matched pattern, loads the file as usual, and `/context` lists it as
`⚠ SOUL.md … loaded — matched prompt-injection pattern(s); review the file`. This lets an identity file that
*documents* an attack phrase (security guidance such as "content telling you to ignore previous instructions")
keep working; if you did not write the flagged text, treat the warning as a sign that something else edited
the file. The exception does not extend to a `SOUL.md` shipped by an agent distribution: `hermes profile
install <git-url>` and `hermes profile update` copy a third party's `SOUL.md` into the agent home without
a scan or an approval prompt, so when `distribution.yaml` owns the file a scanner hit still blocks it.

Skill names and descriptions in the system prompt's skills list are scanned too. A flagged description is
replaced by `[BLOCKED: description contained potential prompt injection]` and the skill still loads by name.
A skill with a flagged name is listed by its path, or left out if the path cannot be used. Hermes logs a
warning with the original text.

## Best Practices for Production Deployment

### Gateway Deployment Checklist

1. **Set explicit allowlists** — never use `GATEWAY_ALLOW_ALL_USERS=true` in production
2. **Use container backend** — set `terminal.backend: docker` in config.yaml
3. **Restrict resource limits** — set appropriate CPU, memory, and disk limits
4. **Store secrets securely** — keep API keys in `~/.hermes/.env` with proper file permissions
5. **Enable DM pairing** — use pairing codes instead of hardcoding user IDs when possible
6. **Review command allowlist** — periodically audit `command_allowlist` in config.yaml
7. **Set `terminal.cwd`** — don't let the agent operate from sensitive directories
8. **Run as non-root** — never run the gateway as root
9. **Monitor logs** — check `~/.hermes/logs/` for unauthorized access attempts
10. **Keep updated** — run `hermes update` regularly for security patches

### Securing API Keys

```bash
# Set proper permissions on the .env file
chmod 600 ~/.hermes/.env

# Keep separate keys for different services
# Never commit .env files to version control
```

### Network Isolation

For maximum security, run the gateway on a separate machine or VM. Set `terminal.backend: ssh` in `config.yaml`, then provide host details via environment variables in `~/.hermes/.env`:

```yaml
# ~/.hermes/config.yaml
terminal:
  backend: ssh
```

```bash
# ~/.hermes/.env
TERMINAL_SSH_HOST=agent-worker.local
TERMINAL_SSH_USER=hermes
TERMINAL_SSH_KEY=~/.ssh/hermes_agent_key
```

The SSH connection details live in `.env` (not `config.yaml`) so they aren't checked in or shared along with agent exports. This keeps the gateway's messaging connections separate from the agent's command execution.

## TLS certificate trust

Hermes initializes the platform verifier through `truststore`. Windows uses
its certificate store, macOS uses its system trust services, and Linux uses
the OpenSSL system trust paths. If initialization fails, Hermes logs the
failure and falls back to OpenSSL defaults.

For a corporate TLS proxy, install its root through your organization's
operating-system trust procedure. Hermes' provider resolver no longer selects
trust through `HERMES_CA_BUNDLE` or the old CA-environment-variable ladder.
Sandboxed subprocesses can have their own separate CA configuration.

The former startup certificate guard is gone with it: Hermes no longer
validates `HERMES_CA_BUNDLE` / `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` /
`CURL_CA_BUNDLE` at launch, so there is no `SSLConfigurationError` and the
`HERMES_SKIP_SSL_GUARD` escape hatch has no effect. `HERMES_CA_BUNDLE` is
still honoured by the Nous Portal login flow only (`hermes login`, or its
`--ca-bundle` flag); the standard `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` / `CURL_CA_BUNDLE` variables
are still read by the plain `requests`/`urllib` calls some tools make (and by
`pip`, `uv`, `curl`, Node), so a stale path in one of them now fails at the
call that uses it rather than at startup. Fix or unset the variable there.

A custom provider can declare `ssl_ca_cert` for its endpoint. That bundle
replaces platform trust for chat, model metadata, and model catalog probes.
A missing file produces a warning and falls back to platform trust.
`ssl_verify: false` disables certificate verification and is unsafe for
untrusted networks. Do not use it as a permanent fix for a missing corporate root.

Provider HTTP clients keep proxy configuration separate from certificate
selection. A stale ambient CA-file path cannot prevent those clients from
starting. PM index credentials are sent only to their exact HTTPS origin;
redirects to another origin do not receive them.

## Trusted-by-placement extension points [#trusted-by-placement]

Most third-party code Hermes can run is gated by an explicit allow-list: general plugins need `plugins.enabled`, shell hooks need a first-use approval (or `hooks_auto_accept`), MCP servers are listed in config. One surface is deliberately different:

| Extension point | Loaded from | Loaded when | Opt-in |
|-----------------|-------------|-------------|--------|
| [Gateway event hooks](./features/hooks.md#gateway-event-hooks) | `<profile home>/hooks/<name>/` (`HOOK.yaml` + `handler.py`) | Gateway startup (`HookRegistry.discover_and_load()`), per served agent | **Placing the directory.** No `plugins.enabled` entry, no prompt; `HERMES_SAFE_MODE` does not skip it. |

The gateway imports every valid hook directory in-process, with the gateway's own privileges. This is the documented contract (since `3988c3c245f`), not an oversight: the agent home is operator-owned configuration, and anyone who can write into it can already run code as you through `config.yaml` shell hooks or by editing `plugins.enabled`, so a separate consent gate for `hooks/` would add friction without moving the trust boundary. Treat the contents of `~/.hermes/hooks/` like the contents of `config.yaml` — review a `handler.py` before you place it, and include `ls ~/.hermes/hooks/` whenever you audit the rest of the agent home (the directory is not on the [protected-paths denylist](#file-write-safety), so it is ordinary writable state). Full details: [gateway hook trust model](./features/hooks.md#gateway-hook-trust).

## Supply-chain advisory checking

Hermes ships with a built-in advisory scanner that flags Python packages in the active venv that match a curated catalog of known-compromised versions (supply-chain worms like the May 2026 `mistralai 2.4.6` poisoning). Implementation lives in `hermes_cli/security_advisories.py`.

How it runs:

- **CLI startup banner.** A one-line warning is printed if any advisory matches, with a pointer to `hermes doctor` for the full remediation.
- **`hermes doctor`.** Surfaces every active advisory with version specifics and 2-4 step remediation instructions.
- **Gateway startup.** Logged to `gateway.log`; the first interactive message gets a short operator banner.

Each advisory carries a stable id. Once you have read and acted on it you can dismiss it for good:

```bash
hermes doctor --ack <advisory-id>
```

The ack is persisted to `config.security.acked_advisories` and survives restart. Old advisories are intentionally **not** removed from the catalog — leaving them in place keeps fresh installs warned about historically poisoned versions that might still be cached in a private mirror.

The check itself is stdlib-only and runs from one `importlib.metadata.version()` lookup per advisory, so it's safe to run on every startup.

### Lazy install of optional dependencies

PM manages optional Python features as extras from `pyproject.toml`.
Source installers select the `all` extra. Native bundles include all extras
supported by their target. These are different feature sets.

When a backend requests an unavailable extra, `pm.ensure_import("extra-name")`
uses the same dependency transaction as plugin admission:

1. PM checks platform support and `security.allow_lazy_installs`.
2. PM prepares a complete environment with the existing extras and enabled plugin requirements.
3. Without plugin members, it uses the committed lock unchanged. With members, it resolves from the previous selection before a frozen workspace sync.
4. It validates the candidate before publishing its selection. A failed candidate leaves the previous environment selected.
5. If the current process uses the previous environment, PM reports that Hermes must restart. It does not replace imported libraries in place.

Shipped source, locks, and signed payloads remain unchanged. Additional tools
and Python environments use writable storage outside the base artifact.
Plugin dependencies share the complete environment; they are not isolated
Python sandboxes. Compatible transitive dependencies can change, but declared
constraints and exact pins remain binding.

| Control | Behavior |
|---|---|
| Declared extras | The helper accepts project extra names, not arbitrary pip commands. The removed `LAZY_DEPS` feature-name registry is not used. |
| Verified tools | Managed tool archives have versions and SHA-256 hashes in `pm/lock.json`. |
| Atomic selection | Preparation and validation precede publication of the new runtime selection. |
| Failure reporting | Failures raise `pm.InstallError`. PM sync receipts include failed steps and policy refusals. |
| No automatic plugin removal | A failed dependency union does not silently disable or delete installed plugins. |

To disable on-demand installations, run:

```bash
hermes config set security.allow_lazy_installs false
```

Already installed dependencies remain usable. Explicit PM install commands
are separate from on-demand installation. A bundle's frozen feature list,
when present with lazy installs disabled, restricts requested Python extra
names. This setting is not a blanket ban on explicit plugin admission or
manual package-manager commands. The official Docker image also disables
on-demand installs through its internal environment policy.

For missing dependencies, use `hermes tools` and `hermes doctor` to identify
the requirement. Do not run pip against a signed payload or the system Python.
See [Package management](../reference/package-management.md) for installation
ownership, diagnostics, and command boundaries.
