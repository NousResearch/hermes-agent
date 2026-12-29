---
title: Execution on This Computer
sidebar_position: 17
description: "Let a remote or Hermes Cloud agent run commands and read and edit files on the computer where the Hermes Desktop app is open."
---

# Execution on This Computer

When the Hermes Desktop app is connected to an agent on **another machine** (a remote gateway, an
SSH connection or Hermes Cloud; see [Desktop connections](../multi-connection-desktop.md)), that agent's tools normally act on the machine it runs on. With
**Execution on this computer** turned on, the agent can also act on the computer you are chatting
from: run commands, read, write, edit and search files, all in the same chat.

The agent keeps its own machine as the default. It acts on your computer only when you ask about
or want something done there, or when the task needs your local machine.

## The first time an agent reaches for your computer

You do not need to turn anything on. Every agent on another machine is offered your computer (unless you
[switched asking off](#keeping-every-agent-from-asking)), and the
first time one actually tries to use it, a card in the chat asks **Let <agent> use this computer?**,
showing what it wants to do:

- **Allow** turns the setting **On** for that agent and the action goes ahead. Hermes does not ask
  again for that agent.
- **Don't allow** turns it **Off** for that agent. The action is refused, the agent is told you said
  no, and new chats with that agent are no longer offered your computer.

Until you answer, nothing runs on your computer. If the agent stops or the chat is stopped while the
card is open, the card goes away and nothing is saved, so you are asked again next time.

## Keeping every agent from asking

If no remote agent should be offered your computer unless you say so first, switch **Remote agents may
ask to use this computer** off. It is in the Desktop app under **Agents**, then any agent on another
machine, then **Ask before acting → More settings → This computer**, below that agent's own switch (in
the classic interface: **Settings → Gateways → Primary gateway**). It applies to all agents and is on by
default. While it is off:

- No card appears. An agent you have not switched **On** is treated as **Off**.
- Nothing about your computer (hostname, user name, home folder, OS, hardware) is sent to a gateway,
  unless an agent on that gateway is switched **On**.
- Only agents you switched **On** yourself, or allowed earlier on a card, can use your computer. Their
  switches keep working as before.

Switching it off answers any open card with no, and ends access that was allowed for one chat only,
together with the commands that chat is running in the foreground. Switching it back on returns
unanswered agents to asking on first use. A gateway too old to accept a list of allowed agents is told
nothing while the switch is off, so an agent you switched **On** there cannot use your computer until
that gateway is updated.

## Turning it on or off later

Each agent has its own **On/Off** switch. In the Desktop app open the agent (**Agents**, then the
agent): the **This computer** row under **What it can use** holds it. The same switch is also under
**Ask before acting → More settings → This computer**. Before you have answered, the switch reads
**Off** with "Not asked yet" under it; switching it **On** there skips the question.

When it is **On**, the agent's actions on your computer go through the same
[command approvals](../security.md) as everything else it runs: its **Ask before acting** setting
decides which commands wait for you, and `/yolo` (approvals off) skips them, exactly as on the agent's
own machine. There is no separate card per action. To keep an agent off your computer entirely (a
shared code-review agent on Hermes Cloud, say), switch that agent **Off**; your other agents keep their
own setting. Updating from a build where agents were **On** by default (or had **Ask every time** /
**Always allow**) resets every agent to not asked yet, so each asks once; an agent you had switched
**Off** stays Off.

A command approval card says which side of that line it is on. A command for your computer
carries **Runs on your computer**: it runs through the app, outside the computer or sandbox the agent
runs in, so approving it never means "inside the sandbox". A command for an agent on an SSH host, in
a Docker container or in a cloud sandbox names that place instead (**Runs on the agent's SSH host**,
and so on). A command on the agent's own machine shows no extra line. Tool rows that acted on your
computer carry a **Your computer** badge.

The setting is stored by the Desktop app on this computer, never on the agent's machine, so an agent
cannot change it. It only appears in the Desktop app (never in the web dashboard) and only for an
agent on another machine: an agent running on this same computer already acts here. In the classic
interface, which has no agent pages, the row for the agent you are talking to is under
**Settings → Gateways → Primary gateway**.

Changing the setting takes effect at the agent's next turn. Turning it on, or chatting from a
different computer, changes the agent's tools and system prompt, so that turn starts a fresh prompt
cache for the chat.

Turning an agent **Off** in a chat that already used your computer keeps the agent's tools and prompt
as they were (no fresh cache): a `device="user"` call is refused at once, nothing reaches your
computer, and the agent is told you turned the setting off and where to turn it back on. Turning it on
again restores that chat's access. A chat started while the
agent is Off never gets the `device` parameter.

A backend older than per-agent settings (or a standalone dashboard) does not say which agent a request
comes from. The Desktop app then never guesses from the agent on screen: such a request is refused when
any agent on that machine is **Off**, and otherwise asks on a card whose answer covers that chat only.

Deleting an agent from the Desktop app removes its setting, so a new agent created later under the same
name is asked again; renaming it keeps the setting. Removing a connection, or pointing it at
another machine, removes the settings of every agent on it.

## What the agent sees

The agent's `terminal`, `read_file`, `write_file`, `patch` and `search_files` tools gain an optional
`device` parameter:

- `device="agent"` (the default): the machine the agent runs on.
- `device="user"`: your computer, through the Desktop app.

Its system prompt gets a short **User's computer** section naming your OS, architecture, CPU, cores,
memory, GPUs with their memory, hostname, user name, home folder, the shell commands run with, and the
starting folder, plus the same hardware line for the agent's own machine, so it can pick the better one
for a job. OS versions and installed software are not listed. A Windows
user on a Linux cloud agent is therefore described as Windows, and the agent writes commands and paths
for it.

Background commands work too: `terminal(background=true, device="user")` starts the process on your
computer, and `process_manage` polls, reads and stops it there.

Turning an agent **Off** stops its new access and any of its commands still running in the foreground. It is
not a kill switch: a background command you already approved keeps running on your computer, the way
a server started with `nohup` would, and the agent can no longer poll or stop it. Stop it yourself
(or ask the agent to before turning the setting off) if it should not outlive your approval.

## Other machines over SSH

Machines you save with `hermes machines add` (or **Settings → Machines** with **Allow agent tools** on)
are further `device` values, named by their id. Run these on the machine the agent runs on:

```bash
hermes machines add gpu-box me@192.168.0.50 --description "Fast GPU box: builds and tests"
hermes machines describe gpu-box "Training runs only"   # "" removes it
hermes machines test                                    # check them all and refresh their hardware
hermes machines list
```

The agent sees each machine's address, OS, architecture, CPU, cores, memory, GPUs, hostname, user name,
home folder and your description. `add` and `test` measure the hardware; a machine saved in Settings is
measured after the agent first uses it. A chat keeps the list it started with, so changes show in new
chats. A machine needs key-based SSH login and a POSIX shell with `bash`; Hermes itself is not needed there.
A machine without Hermes shows as **Agent tools only** in Settings → Machines and has no place among your
agents. Install Hermes on it and it joins them, at once after `hermes machines test`.

## The shell on your computer

Commands run with a POSIX shell, so the agent's file tools work the same everywhere:

- **macOS / Linux**: `bash` (required: without it nothing can run and the setting says so).
- **Windows**: Git Bash, from [Git for Windows](https://git-scm.com/download/win). Paths look like
  `/c/Users/you`, and PowerShell is reachable with `powershell.exe -NoProfile -Command ...`. Without Git
  for Windows nothing can run; the setting shows a warning and the agent is told so.

Commands run as you, with your environment, in your home folder by default. Each command's output is
capped (the latest part is kept) and its timeout is enforced by the app, which kills the whole
process tree on a timeout or when the agent's turn is interrupted.

## Security

- The Desktop app is the authority. Every action carries a grant the app itself issued for this chat
  and this agent; the app refuses anything else, and turning the agent **Off** revokes its grants at once.
  A grant lasts the working day. The agent you connected is the one you are trusting: the grant protects
  the Off setting, other connections and other chats; which commands run is the approvals' call.
- Requests go only to the app window that turned the setting on: another viewer of the same chat
  (the web dashboard, a second window) never receives them and cannot answer them.
- Only chats that started in Desktop, the CLI, or the TUI (local sessions) can reach your computer,
  and only through the Desktop window that turned the setting on. Every messaging-platform conversation
  (a Slack channel, a Telegram group, or any messaging DM — including your own) is excluded: neither
  its turns nor any subagents those turns start get the `device` parameter, and nothing asked there
  runs on your computer. The same holds immediately when you `/handoff` a local chat to a messaging
  platform: any bound device route is withdrawn and can no longer execute requests on your computer.
- If the Desktop app is closed or disconnected, the agent's calls with `device="user"` fail with a
  clear "not connected" error; nothing falls back to running on the agent's machine.
- Hermes's dangerous-command approvals are judged on the command text before it is sent, exactly as
  for the agent's own machine.

## Connector files on your computer

Ask the agent to "save the attachment to `./invoices` on my computer" or "attach `./report.pdf` from my computer". For supported tools, the agent sets `device="user"`. A relative path starts in the chat's working directory on your computer. The Hermes CLI on that computer must support `hermes connector-transfer`.

For downloads, `pull_to` names a folder. An attachment can go into an existing folder without replacing a file. A whole directory needs a missing or empty folder. Inside the Hermes home, only its `workspace` folder can receive downloads. To download a second copy, choose another folder. Hermes does not keep a sync record.

If you decline, disconnect, or lack a compatible CLI, the transfer stops. Hermes does not retry on the agent's machine. Without `device="user"`, connectors use the agent's local files or a mounted Docker path. Automatic downloads on a local agent go to `downloads/connectors` under its profile and expire after seven days.

## Computer use on your computer

When the Desktop app finds [cua-driver](./computer-use.md) on your computer, `computer_use` gains the
same `device` parameter: `computer_use(action="capture", device="user")` takes a screenshot of your
screen, and clicks, typing and scrolling land there, while the agent's switch is **On**.

- The driver runs on your computer as you: Hermes starts a private `cua-driver serve` daemon there on
  the first call (a socket in your temp folder) and stops it when the chat's computer-use session ends.
  It always runs in cua-driver's standard permission mode, even when the agent's approvals are
  bypassed (`/yolo`), and the `bounded` mode (a capability manifest on the agent's machine) is refused.
- Screenshots are written to a file on your computer and read back through the app; nothing is
  captured unless the agent asks.
- When the agent's own machine has no computer-use driver (a cloud machine, say), `computer_use` is
  still offered, for `device="user"` only.
- Tested on Linux (X11). The same commands run on macOS and Windows where cua-driver supports them.

## For developers

The wire contract is `client.capabilities {device}` (`UserDeviceDescriptor`, whose `off_profiles`
names the agents on that backend set to Off; sent only when the answer says `device_bridge_profiles`),
answered with `device_bridge: true`, and the server→client requests `device.authorize`, `device.exec`,
`device.cancel` and `device.release` (`tui_gateway/contracts/`). The gateway keeps one sticky device per
session (`gateway/user_device_bridge.py`); the tool side is `tools/user_device/` and the `device`
terminal backend (`terminal_backends/device.py`), which runs each command as one `device.exec`.
A connection to a backend with no session authority (a standalone `hermes dashboard`) runs its agent on
the legacy sidecar; it uses the same routes and tools, with the requests sent through the sidecar's own
server-request registry (`tui_gateway/user_device_sidecar.py`).
