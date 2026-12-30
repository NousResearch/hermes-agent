---
title: "Kanban Multi-Gateway Deployment"
description: "How one dispatcher serves a shared Kanban board and which gateway sends notifications"
---

# Multi-gateway deployment

By default, **one gateway serves all agents on a machine**. If you have a writer and a reviewer, you do not need two services or separate dispatcher settings. The shared gateway dispatches work and delivers notifications for the agents it serves. See [multi-agent setup](../multi-profile-gateways.md).

The separate-process instructions below apply only if you already operate independent gateways against the same board, for example with a legacy standalone agent. Do not disable dispatch for the agents on a shared gateway just because there are several of them.

Task subscriptions also cover review feedback. A `changes_requested` review
event is delivered as an actionable review-BLOCK notification. Subscriptions
using `notify+wake` additionally wake the exact originating chat/thread/session
so the controller inspects the existing card and current run; `notify` remains
passive-only and `wake` remains wake-only. Review feedback never creates,
unblocks, requeues, or otherwise mutates a task.

## Single-dispatcher posture

Only one gateway owns the kanban dispatcher. The owning gateway keeps
`kanban.dispatch_in_gateway: true` (the default); every other gateway sets it
to `false`.

**Why this matters:** dispatching is single-owner so multiple gateways do not
race to spawn the same work. Notification delivery is agent-owned instead:
each gateway polls only subscriptions for agents whose platform adapters it
hosts. The atomic event claim prevents duplicate delivery across watcher
processes.

## Configuration

On the dispatch-owning gateway (typically the `default` agent), no change is
needed. For each other independent gateway, add this to its own `config.yaml`:

```yaml
kanban:
  dispatch_in_gateway: false
```

Or set the env var: `HERMES_KANBAN_DISPATCH_IN_GATEWAY=false`

## What each gateway does

| Gateway role | dispatch_in_gateway | Opens subscribed board DBs? | Dispatcher | Notifier |
|---|---|---|---|---|
| default (confirmed dispatch-lock owner) | true (default) | yes | yes | owned agents + legacy unstamped subscriptions |
| writer, admin, coder, etc. | false | yes, when the agent has subscriptions | no | that gateway's owned agents |

Non-dispatch gateways still deliver messages for their own platform adapters
(Telegram, Discord, etc.). They do not dispatch tasks, and they skip boards
that have no subscriptions owned by their agents.
