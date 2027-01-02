---
title: "Watch your accounts"
description: "Hermes checks a Gmail, Google Calendar or Slack account and tells you when something matters."
---

# Watch your accounts

Hermes can check a connected Gmail, Google Calendar or Slack account for you. When something needs you soon it sends a short message. Everything else worth knowing arrives once a day in one summary.

Watching is **off by default**. You turn it on for each account:

```bash
hermes connectors watch gmail on        # your only Gmail account
hermes connectors watch gmail/work on   # one of several
hermes connectors watch                 # what is watched, last check, alerts today
hermes connectors watch gmail off
```

A [configured MCP server](./mcp.md) with the same Gmail, Calendar or Slack read tools works too: `hermes connectors watch mcp:<server> on`.

## What gets read

- **Gmail:** new messages: sender, subject and the start of the text.
- **Google Calendar:** events other people added, changed or cancelled on your main calendar.
- **Slack:** direct messages to you and messages that mention you.

Only what arrives after you turn watching on is read, only from the account you chose, and only with read-only tools. If you replace the account with another one, turn watching on again for the new one.

## How it decides

About every 5 minutes Hermes looks for new items. This uses no model. Your own messages, drafts, spam and newsletters are dropped first. Mail sent to a group on your own domain, such as `team@`, is kept. A small model then sorts what is left: tell you now, put it in the daily summary, or ignore it. You can pick that model with `hermes model` under **Auxiliary models**, as "Account watching".

Only when something should be told does Hermes run its main model to write the message. That run has no tools, so a message somebody sends you cannot make Hermes do anything. If you want to act on it, reply as in any chat.

Alerts pause from 22:00 to 07:00 and stop after 12 in one day. What they would have said goes into the summary at 07:30.

To change this, edit `~/.hermes/config.yaml`:

```yaml
awareness:
  quiet_start: "22:00"
  quiet_end: "07:00"
  digest_at: "07:30"
  max_alerts_per_day: 12
```

The watched accounts themselves are listed under `tools.connectors.watch` in the same file. Use the command above to change them: it also starts and stops the checks.

Messages go to your Inbox, and to your home channel if you set one.

## Good to know

- Checks only run while Hermes is running. After a break it picks up where it stopped.
- If an account cannot be checked twice in a row, Hermes tells you once. `hermes connectors watch` shows the reason.
- Turning an account off, or removing it from Hermes, deletes what Hermes kept about its items.
- When an app has a short outage, Hermes reads the same items again at the next check. A mail that still cannot be read after an hour is named in the daily summary.
- Only the default profile can watch accounts.
