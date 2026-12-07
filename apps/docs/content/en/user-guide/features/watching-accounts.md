---
sidebar_position: 40
title: "Watching accounts"
description: "Let Hermes notice new mail, calendar changes and Slack messages in the accounts you choose, at zero model tokens"
---

# Watching accounts

Hermes can keep an eye on the apps you connect and note what changed: new mail, calendar events that
moved, Slack messages sent to you. Nothing is watched until you say so, one account at a time, and
watching never runs the model. This page covers the part that collects changes; deciding what is worth
telling you, and when, builds on it.

## Turning it on

```bash
hermes connectors watch gmail on          # the app's only account
hermes connectors watch gmail/work on     # one of several named accounts
hermes connectors watch mcp:mail on       # an MCP server configured in this profile
hermes connectors watch gmail/work off    # stop
```

Connecting an account in the CLI (`hermes connectors connect gmail`) asks **"Let Hermes watch this
account?"** afterwards; the answer defaults to no. Pass `--watch` or `--no-watch` to answer up front.
`hermes connectors list` and `hermes connectors accounts` show which accounts are watched.

The choice is stored per profile in `config.yaml` as `tools.connectors.watch` (a list, empty by
default):

```yaml
tools:
  connectors:
    watch:
      - gmail/work
      - mcp:mail
```

Watching a hosted account needs it to be addressable by name: an unnamed account among several has
to be named first (`hermes connectors rename`). You can turn watching on before signing in to Nous
Portal; the watcher then reports itself broken until you sign in and connect the account.

## What runs

Each watched account gets one scheduled job, `Watch <account>`, that runs every 5 minutes. It is an
ordinary job: `hermes cron list` and the Scheduled Jobs page show it, and `hermes cron pause`,
`hermes pause` and `hermes cron remove` stop it like any other. It is a built-in script-only job
(script `hermes-builtin:awareness-watch:<account>`), so it runs inside the scheduler with no model
call and no tokens.

A tick reads the app's change feed with the same read-only gate as
[`hermes connectors call`](../../reference/cli-commands.md#hermes-connectors-call):

| App | Change feed |
|---|---|
| Gmail | First tick: the profile's `historyId` and the 10 newest inbox messages. Then `GMAIL_LIST_HISTORY` since the stored `historyId`, and the metadata of each new message. |
| Google Calendar | `GOOGLECALENDAR_EVENTS_LIST` for the next 14 days, updated since the last tick. |
| Slack | `SLACK_SEARCH_MESSAGES` for `to:me` (direct messages and mentions), newer than the last seen message. |

Outlook is not watched yet. An MCP server is watched with the definition whose feed tool it exposes
under the same name (for example a server with a read-only `GMAIL_LIST_HISTORY` tool is read like
Gmail).

## The filter

Before anything is queued a free rule per app drops what is never news:

- **Gmail:** messages labelled `SPAM`, `TRASH`, `SENT`, `DRAFT`, `CATEGORY_PROMOTIONS` or
  `CATEGORY_SOCIAL`.
- **Google Calendar:** events outside the next 14 days, and events you organize or created yourself.
- **Slack:** anything that is not a direct message or a mention of you.

What Hermes writes on your behalf it writes as your account, so these same rules keep its own sends,
drafts and events out of the queue.

## The change queue

Changes land in one queue per profile (in the profile's `cron/executions.db`), one row per item:
account, app, item id, kind, a few short summary fields (sender, subject, title, start), when it was
received, whether it was pushed or pulled, and its state. The same item seen twice is stored once. A
watcher's position in its feed (its cursor) moves only after that tick's items are safely stored, so a
failed tick re-reads the same changes next time instead of skipping them.

```bash
hermes awareness queue           # new changes, oldest first, and each account's cursor
hermes awareness queue --all     # include changes already handed on
hermes awareness queue --json
hermes awareness queue --drain   # hand the new changes on (what the triage step does)
```

## When a watcher breaks

If a tick cannot read the account (signed out, account removed, sign-in expired) the run fails with
`Watcher for <account> is broken: ...`. The scheduler's [failure incidents](cron.md#failure-incidents-alert-once-remind-on-a-cooldown-acknowledge)
group every tick with the same cause into one incident, so a broken watcher is one entry in
`hermes cron incidents`, not one per tick, and it never wakes the model. Watcher jobs deliver
locally, so the incident and the job's status in `hermes cron list` and Scheduled Jobs are where it
shows. Fix the cause (for example `hermes connectors connect gmail --reconnect`) and the next good
tick resolves it.
