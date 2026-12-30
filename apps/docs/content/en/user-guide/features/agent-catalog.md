---
sidebar_label: "Marketplace Agents"
title: "Marketplace Agents"
description: "Add a ready-made agent, set it up, update it, and know what to check first"
---

# Marketplace Agents

The Marketplace has ready-made agents: a study coach, an inbox manager, a game studio. Each one comes with its
own instructions, skills and conversation starters. In the desktop app or the web app, open **Hermes Market** and
choose **Agents**.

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
  turn off approvals, because an agent asks. Enter keys only in the agent's setup or
  settings.
- **Tools and apps.** An agent you add gets the same built-in tools as a new agent of your own, often including
  your files, terminal and browser. Before you add it, **Tool access** on its page lists the tools its author
  chose. After you add it, the page also lists the tools your copy really has. You approve plugins and connect
  accounts yourself.
- **MCP servers.** An agent can bring its own [MCP servers](mcp.md). The agent's page shows the full command one
  runs on your computer, or the address it connects to, and the names of the keys it is sent. Unless it is an
  Official agent that ships with Hermes, its servers arrive switched off and cannot use your model. Read them,
  then turn on the ones you want on the agent's page. Hermes does not start or contact a server that is off.
- **Routines.** They arrive paused. Nothing runs on a schedule until you turn it on.
- **Costs.** Some plugins and services charge you. A good agent tells you before it spends anything.

## Add an agent

Click **Add agent** on its page. You get your own copy, with no chat history, and nothing runs. If you already have
an agent with that name, Hermes asks you to choose another name for the copy. Otherwise it is added right away.

To have two copies of one agent, choose **Add another copy** and give the second one its own name. Each copy has its
own chats, settings and keys.

### Your model and its key

The new agent uses the model you already set up. If you signed in to that model's service, such as Nous Portal, the
agent can usually use the same sign-in.

An API key is different. Hermes does not copy your keys to a new agent, so the agent may need its model key before it
can answer. When Hermes can copy that key, its page offers **Use my model key for this agent**:

- It is off until you check it, and Hermes does not remember your choice for the next agent.
- It copies only the key for your selected model. Keys for other services are never copied.
- The agent's tools may be able to read the key. Leave the box empty if you would rather give this agent its own key.

If you add the agent without the key, set it later in the agent's settings.

### X Pulse needs access to xAI

X Pulse searches X through xAI, so it needs an xAI sign-in or an xAI API key. If you are already signed in to xAI in
Hermes, X Pulse can use that sign-in and its setup shows **Complete**. If you use a key, enter it in X Pulse's setup,
even if another agent already has it. See [X Search](x-search.md) for both ways.

## Set it up

After you add an agent, its page shows what is left to do. **Required setup** comes first, then **Optional setup**.
Each item has its own card with a status, such as **Not set up**, **Not connected** or **Complete**.

- **Plugins.** Choose **Review plugin** to see what it can do before you install it.
- **Keys and connected apps.** Choose **Configure**. To replace a saved key, choose **Edit** on its card. The old key
  is never shown.
- **MCP servers.** Choose **Show setup details** to see what the server runs or connects to. Enter its key if it needs
  one, then choose **Turn on**.
- **Optional items.** Choose **Skip for now** if you do not need one.

On this page, **Start chat** appears once the required items are set up. You can start without the optional ones.

Routines have their own cards, with the schedule and where the result goes. Use the switch to turn one on or off.
Before you turn one on, tell the agent in chat what it should work on, such as which website or mailbox. The agents
that ship with Hermes send their results to your Hermes [Inbox](cron.md#inbox-delivery-inbox). Another agent may keep
them in the routine's run history instead. The card says which.

## Update an agent

When a new version is out, the agent's page shows your version and the new one. Choose **Review update** to see what
would change. Nothing changes until you choose **Update this copy**. **Not now** takes you back.

Your chats and settings stay. If you edited something that the update also changes, your version stays, the review says
so, and the button reads **Keep my edits and update**. If the new version requires a new plugin, set that up first.

For each routine the update changes, you see the old and new instructions, schedule and delivery, and any changed
files it uses.

- **Routines that are on.** If an update changes one, the agent's main instructions or a skill the routine uses,
  the update pauses it. You can choose to keep it running in the same review. Routines of Official agents that
  ship with Hermes stay on.
- **A new source.** If the agent now comes from another repository, Hermes names both and asks you to accept the
  new one. The agent's routines are paused.

## When an agent is removed

Sometimes an agent is only taken off the list, for example because nobody maintains it. Your copy keeps working.

If it was removed for a security or policy reason, Hermes protects your copy:

- Its page says **Removed from the catalog** and gives the reason.
- The skills that came with it stop working, even if you edited them.
- Its routines are paused. The page marks those **Paused by Hermes**.
- You can no longer add, install or update it.

You keep the copy, its chats, its memories and the skills you made yourself. Its Marketplace page no
longer offers **Start chat**, but your chats and settings stay, and you can still open it from your agents. You can
also turn a routine back on, and Hermes will not pause it again for the same reason. To delete the copy, open
**Agent settings** from its page.

**If you made a new agent by cloning it,** the skills that were copied are still covered. When the original is removed
from the catalog, those skills stop working in the clone too. Routines are not copied to a clone.

## Make your own

Anyone can submit an agent, whether you already use it or start from scratch. See
[Submitting an agent](../../developer-guide/agent-catalog-submission.md). To share one without listing it, see
[Agent distributions](../profile-distributions.md).
