---
sidebar_label: "Marketplace Agents"
title: "Marketplace Agents"
description: "What Official, Verified and Community mean, and what to check before you add an agent"
---

# Marketplace Agents

The Marketplace has ready-made agents: a study coach, an inbox manager, a game studio. Each one comes with its
own instructions, skills and starter messages. In the desktop app, open the Marketplace, choose **Agents**, and
add one. You get your own copy, with no chat history. It uses the model you already set up.

## Who made it

| Label | What it means |
|---|---|
| **Official** | Made and maintained by Nous Research. |
| **Verified** | Nous checked that it comes from the company behind the product or service it works with. |
| **Community** | Made by anyone. Nous reviewed this version before listing it. Some of them ship with Hermes, because Nous hosts the copy; they are still their author's work. |

Only Nous can set Official or Verified. The label says who made the agent, not how good its answers are.

## What the review covers

A maintainer reads one exact version, and that is the version you get. New versions are reviewed too. Automatic
checks read every file and look for private files, keys, hidden text and dangerous code. A review is not a security
audit, so take more care with agents you connect to important accounts.

## Before you add one

- **Instructions.** They come from the agent's author. Hermes never needs you to paste a key into a chat, or to
  turn off approvals, because an agent asks. Enter keys only in the agent's settings.
- **Tools and apps.** An agent you add gets the same built-in tools as a new agent of your own, often including
  your files, terminal and browser. Its page lists those, and separately the tools its author intended it to
  use. You approve plugins and connect accounts yourself.
- **MCP servers.** An agent can bring its own [MCP servers](mcp.md). The agent's page shows the full command one
  runs on your computer, or the address it connects to, and the names of the keys it is sent. Unless it is an
  Official agent that ships with Hermes, its servers arrive switched off and cannot use your model. Read them, then turn on the ones
  you want in the agent's MCP settings. Hermes does not start or contact a server that is off.
- **Routines.** Scheduled jobs arrive paused. Nothing runs on a schedule until you turn it on.
- **Costs.** Some plugins and services charge you. A good agent tells you before it spends anything.

## Updates and removed agents

Hermes shows you what changed before you update, and keeps your chats and settings. For each routine the update
changes, you see the old and new instructions, schedule, and delivery, and any changed files it uses.

- **Routines that are on.** If an update changes one, the agent's main instructions or a skill the routine uses,
  the update pauses it. You can choose to keep it running in the same review. Routines of Official agents that
  ship with Hermes stay on.
- **A new source.** If the agent now comes from another repository, Hermes names both and asks you to accept the
  new one. The agent's routines are paused.

If an agent is taken off the Marketplace, your copy keeps working. If it was removed for a security or policy
reason, Hermes shows you the reason, refuses to add, install, or update it, disables its shipped skills, and pauses
its routines once per recall. You can still chat (your memories and your own skills stay intact), and you can turn a
routine back on.

## Make your own

Anyone can submit an agent, whether you already use it or start from scratch. See
[Submitting an agent](../../developer-guide/agent-catalog-submission.md). To share one without listing it, see
[Agent distributions](../profile-distributions.md).
