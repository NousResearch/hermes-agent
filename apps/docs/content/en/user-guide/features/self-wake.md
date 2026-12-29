---
sidebar_position: 17
title: "Self-Wake"
description: "The agent can set itself a one-shot alarm and carry on in the same chat later."
---

# Self-Wake

The agent can set an alarm for itself with the `schedule_wake` tool: "wake me in 20 minutes and check the deploy". When the time comes, a new turn starts in the same chat with the agent's own instruction, and nobody has to type anything.

You can simply ask for it: "deploy, then check back in 15 minutes and tell me whether it is healthy". The agent also uses it on its own when the next step waits on something that will not notify it, such as a deploy in another system. Background commands and subagents already wake the chat when they finish.

## Which one to use

| | Self-wake | [`/loop`](./loops.md) and [`/heartbeat`](./heartbeat.md) | [Cron](./cron.md) |
|---|---|---|---|
| Who sets it | The agent | You | You or the agent |
| Runs | Once | Repeatedly | Once or on a schedule |
| Where | This chat, with its context | This chat, with its context | A fresh session |

## How it behaves

- **Works wherever the chat is open.** The gateway starts the turn, so it is the same in the CLI, the TUI, the desktop app and messaging chats. The gateway has to be running when the wake is due; if it was not, the wake runs when it is back.
- **One per chat.** A new wake replaces the one already set. The shortest delay is 60 seconds.
- **It waits for the chat to be idle.** A wake that comes due during a reply starts after it.
- **`hermes pause` holds it** until `hermes resume`.
- **Closing the chat drops it.** If you quit the CLI session or start a new chat with `/new` before the wake is due, it does not run, and resuming the old chat later does not bring it back.
- **Always a message, never a command.** An instruction that starts with `/` or `!` is plain text to the agent.
- **Limited per chat.** After `wake.max_fires` wakes (default 100, `0` for no limit) the agent has to ask you instead.

The tool is not available in one-shot runs (`hermes chat -q`, `hermes -z`), cron jobs, subagents, Kanban workers, group chats in Bot Mode, the API server or editor (ACP) sessions, because nothing would continue those chats later.

## Settings

```yaml
wake:
  max_fires: 100   # self-wakes per chat; 0 = no limit
```

To turn it off, uncheck Self-Wake in `hermes tools`, or set `agent.disabled_toolsets: [wake]`.
