---
sidebar_position: 13
title: "Inbox: what waits for you"
description: "One list of every question, approval and stopped task that needs your answer, and how to let questions wait for you"
---

# Inbox: what waits for you

The Inbox shows everything that needs a decision from you, across all chats of a profile. Results of
[scheduled jobs](cron.md#inbox-delivery-inbox) are in the same place, below it.

| Row | What it is | How you answer |
|---|---|---|
| Question | The agent asked you something | An option, or your own words |
| Approval | A command or action waits for your permission | `once`, `session` or `deny`, as on its card. Saving a permission for good (`always`) stays on the card |
| Interrupted turn | A gateway restart cut a turn off, and its chat runs nothing more until you let go of it | `discard` (the message is not run again) |
| Blocked card | A [Kanban](kanban.md) card assigned to this profile stopped for a person | Your words become a comment, and the card runs again |

Each row says which chat asks, since when, and what it holds up. The oldest row that holds something up
comes first. Rows whose chat went on with other work come last.

An approval with details that do not fit in a row can only be denied from the Inbox: a file change, a command on
another machine, a list of jobs or a very long command. Open its chat to see everything and allow it there.

## Open it

- **Desktop:** the **Inbox** page, section **Waiting for you**. The number on **Inbox** in the sidebar counts what waits
  plus unread results. It follows within about 15 seconds.
- **Terminal:** `hermes inbox`, then `hermes inbox answer <id> <text or option number>`. `--json` prints the list for scripts.
- **Any chat, the CLI and the TUI:** `/inbox`, then `/inbox answer <id> <text or option number>`.

After `answer`, a number means the option with that number, and a label means the option with that label. Where a
question takes several options, list them: `1, 3` or `Paris, Rome`. Anything else is sent as your own words. In the
Desktop text field everything you type is sent as your own words, numbers too; use the buttons to pick options.

`dismiss <id>` instead of `answer` drops a question that was kept for you. Its chat is told nothing.

On a messaging platform `/inbox` shows only the chat you send it from. In a private chat with an admin
(`allow_admin_from`) it shows every chat of the profile. In a group, a question is answered by the people its card
accepts. An interrupted turn is let go by the person who sent it or by an admin.

## Let questions wait for you

By default a question is dropped after `agent.clarify_timeout` seconds (90), and the agent goes on without your
answer. Turn this on to keep it:

```yaml
agent:
  clarify_waits: true
```

The question still shows in its chat for `clarify_timeout` seconds. After that the agent is told that it is
still open. It ends its turn, or goes on with work that does not depend on the answer. When you answer, hours later or
after a gateway restart, your answer arrives in that chat as your next message and the chat goes on.

A question leaves the list when:

- you answer or dismiss it;
- you write a message in its chat while it is the only question waiting there. When several wait, a message closes
  none of them, because nobody can tell which one it answers. A file without text closes none either;
- its chat is deleted, or reset after the question was asked.

A second answer is refused, and you see the first one.

## What does not change

- **Approvals still expire.** An approval is in the list only while its turn waits for it, and it ends after
  `approvals.timeout` as before. It is never granted later.
- **Agents cannot answer for you.** `hermes inbox answer` refuses to run from an agent's terminal.
- **Headless runs** (`hermes chat -q`, `-z`) do not keep questions, because nobody comes back to them.
- **Subagents** cannot ask you questions, so none appear here.
