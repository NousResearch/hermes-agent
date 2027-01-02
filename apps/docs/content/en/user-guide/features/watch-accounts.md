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

About every 5 minutes Hermes looks for new items, or within seconds when the app reports them (see below). This uses no model. Your own messages, drafts, spam, newsletters and mails with a one-time sign-in code (in English) are dropped first. Mail sent to a group on your own domain, such as `team@`, is kept. A small model then sorts what is left: tell you now, put it in the daily summary, or ignore it. You can pick that model with `hermes model` under **Auxiliary models**, as "Account watching".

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

## Hearing about changes within seconds

If your Nous account has app events, turning an account on also asks the app to report changes to Hermes. You do not have to set anything up. A report only makes Hermes read the account right away, through the same filters, sorting and limits, so nothing is told twice.

While reports arrive, Gmail and Google Calendar are checked only about once an hour, as a safety net. If a change was not reported, or there are no app events for your account, Hermes goes back to checking every 5 minutes. Slack keeps its 5-minute check, because only direct messages are reported. Turning the account off also removes the reports Hermes asked for, and no others.

You can also ask for one thing in a chat, such as "tell me when a Linear issue is assigned to me". Hermes always tells you about those, in that chat if it is on a messaging app, otherwise in your Inbox. They wait until quiet hours end unless what you asked for says it is urgent, and they do not count toward the daily limit. For a mail, Hermes also looks up Google's own check of the sender. If that did not pass or could not be read, and the mail asks for money, a password or a code, the message says that the sender could not be confirmed.

## Which model reads your items

The small model set for "Account watching" under **Auxiliary models** in `hermes model` sorts the items, and your main model writes the message. Gmail and Google Calendar items carry a request not to train on them. Nous Portal then uses only model providers that do not. Another provider handles the text under its own terms, as it does when you ask about your mail in a chat.

## Good to know

- Checks only run while Hermes is running. After a break it picks up where it stopped.
- If an account cannot be checked twice in a row, Hermes tells you once. `hermes connectors watch` shows the reason.
- Turning an account off, or removing it from Hermes, deletes what Hermes kept about its items.
- When an app has a short outage, Hermes reads the same items again at the next check. A mail that still cannot be read after an hour is named in the daily summary.
- Only the default profile can watch accounts.
