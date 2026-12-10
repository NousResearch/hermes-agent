---
sidebar_position: 40
title: "Watching accounts"
description: "Let Hermes notice new mail, calendar changes and Slack messages in the accounts you choose, and tell you only what needs you, within a daily budget"
---

# Watching accounts

Hermes can keep an eye on the apps you connect and note what changed: new mail, calendar events that
moved, Slack messages sent to you. Nothing is watched until you say so, one account at a time.
Collecting changes never runs a model; sorting them takes one small auxiliary-model call per batch, and
the agent itself wakes only for what needs you now, a limited number of times a day. Everything else
waits for one daily digest. No single change ever starts an agent turn by itself.

## Turning it on

```bash
hermes connectors watch gmail on          # the app's only account
hermes connectors watch gmail/work on     # one of several named accounts
hermes connectors watch mcp:mail on       # an MCP server configured in this profile
hermes connectors watch gmail/work off    # stop
```

Any connected app can be watched, not only the three with a built-in watcher (Gmail, Google
Calendar, Slack); see [Apps without a built-in watcher](#apps-without-a-built-in-watcher). You can
also just ask in chat: "keep an eye on my Linear".

Connecting an account in the CLI (`hermes connectors connect gmail`) asks **"Let Hermes watch this
account?"** afterwards; the answer defaults to no. Pass `--watch` or `--no-watch` to answer up front.
`hermes connectors list` and `hermes connectors accounts` show which accounts are watched.

The choice is stored per profile in `config.yaml` as `tools.connectors.watch` (a list, empty by
default):

```yaml
tools:
  connectors:
    watch:
      - gmail/work@conn_8f2c1
      - mcp:mail
```

Watching a hosted account needs it to be addressable by name: an unnamed account among several has
to be named first (`hermes connectors rename`). You can turn watching on before signing in to Nous
Portal; the watcher then reports itself broken until you sign in and connect the account.

A hosted account is watched by its Portal connection id (the part after `@`), so renaming it with
`hermes connectors rename` keeps it watched, with its place in the change feed; the name before
`@` is only a label, which the watcher refreshes. An entry without an id (written by hand, or saved
before signing in) gets one on the watcher's next check, which moves its queued changes, cursor and
job along. If the connection is removed, the watcher reports itself broken instead of reading
another account.

## What runs

Each watched account gets one scheduled job, `Watch <account>`, that runs every 5 minutes. It is an
ordinary job: `hermes cron list` and the Scheduled Jobs page show it, and `hermes cron pause`,
`hermes pause` and `hermes cron remove` stop it like any other. It is a built-in script-only job
(script `hermes-builtin:awareness-watch:<account>`), so it runs inside the scheduler with no model
call and no tokens. Like a script it is bounded by `cron.script_timeout_seconds` and stops when the
run is cancelled; a stopped tick commits nothing, so its changes are read again next time.

**Pushed changes.** When the connector gateway has event push, `hermes connectors watch` also
asks it to watch the account, and each check first reads what the gateway collected (one
long-poll of up to 25 seconds per profile a minute). Pushed changes go into the same queue, filter
and triage as pulled ones; a message pushed and later pulled is queued once. A gateway without event
push answers 404 and Hermes keeps pulling, with nothing to set up. A pushed change never starts a
turn by itself: it waits for triage and the wake limits like any other.

A tick reads at most 5 pages and 50 message details. A bigger backlog arrives over the next ticks
without skipping anything: Gmail moves its cursor to the last change it fully queued, Calendar
continues at the next page of the same query, and Slack continues from the oldest message it read
(a `before:` date anchor, so messages deleted meanwhile cannot shift an unread one past it). The
position is saved after the items are queued, and the cursor moves only when the backlog is done.

A tick reads the app's change feed with the same read-only gate as
[`hermes connectors call`](../../reference/cli-commands.md#hermes-connectors-call):

| App | Change feed |
|---|---|
| Gmail | First tick: the profile's `historyId` and the 10 newest inbox messages, of which only the last 2 hours are queued. Then `GMAIL_LIST_HISTORY` since the stored `historyId`, and the metadata of each new message. |
| Google Calendar | `GOOGLECALENDAR_EVENTS_LIST` for the next 14 days, updated since the last tick. |
| Slack | `SLACK_SEARCH_MESSAGES` for `to:me` (direct messages and mentions), newer than the last seen message. |

An MCP server is watched with the built-in definition whose feed tool it exposes under the same name
(for example a server with a read-only `GMAIL_LIST_HISTORY` tool is read like Gmail). Every other app
and server gets a watcher Hermes writes for it.

### Apps without a built-in watcher

For Linear, Notion, a plugin's issue tracker or any other connected app, Hermes writes the watcher
the first time you turn watching on, and you approve it once:

1. **Hermes looks with read-only tools.** One short agent turn on your main model sees only that
   app's read tools (as the same read rule as `hermes connectors call` passes them: a hosted tool on
   Hermes's read list and marked read by Nous Portal, an MCP tool marked `readOnlyHint` on a server
   that is not `trust: untrusted`), reads once to see the real response, and proposes a watcher:
   which tool lists recent items, its arguments, and where each item's id, time, title, sender,
   excerpt and link sit. It checks the proposal by reading once with it.
2. **You approve it on a card**, the same approval prompt every surface shows:

   ```text
   Let Hermes watch Linear?
   Hermes will check your Linear for issues assigned to you every 5 minutes. It can only read:
   nothing it runs can send, post or change anything.

   It calls: LINEAR_LIST_LINEAR_ISSUES {"updated_after": <time of the last check>, "first": 50}

   What it found just now (3 of 12):
   - Checkout fails on Safari (open, Sam)
   ...
   ```

   Approve and the watcher is saved for that account (in the profile's `cron/executions.db`) and the
   usual `Watch <account>` job starts. Deny and nothing is saved.
3. **It then runs like a built-in watcher:** every 5 minutes, no model, the same queue, triage, wake
   limits and digest. Its first tick is a baseline (only the last 2 hours of what exists is new); after
   that it asks only for what changed since the last check and keeps the newest revision of each item.
   Items you made yourself can be left out by the watcher.

The watcher is data, never code: a tool name, its arguments and field paths. A watcher that names a
tool the read rule does not clear is refused when it is saved and again before every check, and every
read goes through the read-only gate on top. If it fails 3 checks in a row (the app changed), Hermes
pauses it and tells you once; turning watching on again writes a fresh one for you to approve.
`hermes connectors watch <app> on` does the same on a terminal (a y/N question instead of the card);
from a script it says how to set it up and saves nothing. Turning watching off keeps the approved
watcher, so turning it on again only asks you to approve it again. A hosted app can be watched only
when Hermes has a read list for it (today Gmail, Google Calendar, Slack, Notion and Linear);
any MCP server can be.

## The filter

Before anything is queued a free rule per app drops what is never news:

- **Gmail:** messages labelled `SPAM`, `TRASH`, `SENT` or `DRAFT`, and bulk mail: a
  `List-Unsubscribe` header, `Precedence: bulk` (or `list`, `junk`), or one of Gmail's bulk tabs
  (`CATEGORY_PROMOTIONS`, `CATEGORY_SOCIAL`, `CATEGORY_FORUMS`). A reply in a thread (`In-Reply-To`
  or `References`) is kept even from a tab. Bulk mail dropped this way never reaches triage and counts
  among the items sorted. A no-reply sender or the Updates tab alone is not dropped: sign-in codes,
  fraud checks and gate changes arrive that way, so triage sorts them (in the batch it runs anyway).
- **Google Calendar:** events outside the next 14 days, and events you organize or created yourself.
- **Slack:** anything that is not a direct message or a mention of you.

What Hermes writes on your behalf it writes as your account, so these same rules keep its own sends,
drafts and events out of the queue.

**Turning watching on is a baseline.** The first tick records the account's position at its newest
existing item (Gmail's `historyId`, the newest Slack message, the tick time for Calendar) and queues
only what happened in the last 2 hours of what is already there, so a mailbox full of old mail is
never news. Everything after that position is new, whatever its date.

## The change queue

Rows that are finished (told in a wake, ignored, or sent in a digest) are deleted by the watcher after
7 days, so the queue does not grow without end.

Changes land in one queue per profile (in the profile's `cron/executions.db`), one row per item:
account, app, item id, kind, a few short summary fields (sender, subject, title, start), when it was
received, whether it was pushed or pulled, and its state. The same item seen twice is stored once. A
watcher's position in its feed (its cursor) moves only after that tick's items are safely stored, so a
failed tick re-reads the same changes next time instead of skipping them.

```bash
hermes awareness queue           # new changes, oldest first, and each account's cursor
hermes awareness queue --all     # include changes already handed on
hermes awareness queue --json
hermes awareness queue --drain   # hand the new changes on to triage by hand
```

## From change to message

Watching an account also creates two built-in jobs for the profile, removed again with the last
watched account: **Awareness** (every 5 minutes) and **Awareness digest** (daily). Both are
script-only jobs that run inside the scheduler; only the steps below call a model.

1. **Triage, batched.** Once the oldest queued change has waited the wake window
   (`awareness.window_minutes`, below) or 50 are waiting, the Awareness tick hands everything queued to
   the auxiliary model in ONE call (never one per item), so a steady trickle of mail costs one call per
   window rather than one per 5-minute tick. The model answers `needs_now`, `digest` or
   `ignore`, with a short reason for each `needs_now` and `digest` item (the wake and the digest show
   it; an ignored item is answered by its id alone, which keeps the reply small). The call has no tools, and the items are passed as
   untrusted data (anyone can write a mail subject). The batch carries your local time (the
   profile's `timezone`) and quiet hours, each item how long ago it arrived, and each event when it
   starts ("in 20 min"), so "soon" means soon. It also carries a short "about you" block (about
   450 tokens at most): the [people who matter](#people-who-matter) to you and why, the titles
   of today's and tomorrow's calendar events, and what you asked Hermes to keep an eye on (about 150
   tokens at most). That last list is built in code from your own words: your memory entries and
   your own messages of the last 14 days that ask to be told about something ("tell me when Dana's
   contract arrives", "I'm waiting on the visa letter"); never a scheduled job's prompt or mail
   someone sent. It is rebuilt at most once a day, and a request you make counts from the next
   batch. An item that delivers one of them is urgent, and the wake says so ("Dana's signed
   contract is in, the one you were waiting on"). An item is marked as coming from one of those people
   only when its sender is verified (below), never because a name matches. If the auxiliary model is unavailable or its
   answer is not the expected JSON, every item of the batch goes to the digest: a failure never wakes
   the agent. Like every [auxiliary task](../configuration.mdx#auxiliary-models), `auxiliary.awareness`
   is `auto` (your main model) unless you pin one; `hermes awareness status` names the model the last
   triage ran on.
   Triage spend is capped too: at most `awareness.max_triage_calls_per_tick` calls (default 2) per
   tick and `awareness.max_triage_calls_per_day` (default 48) per local day. Whatever arrives past
   either limit goes to the digest as "not sorted (triage limit)", so a flood of mail costs at most
   the limit, never more calls.
2. **A wake window.** `needs_now` items wait `awareness.window_minutes` (default 10) from when they
   were queued, so a burst of 20 emails is one wake, not 20. Triage already waited that window, so an
   urgent mail still reaches you about one window (plus a tick) after Hermes saw it.
3. **Quiet hours.** During quiet hours `needs_now` items keep waiting until the hours end, unless
   the sender is one of the [people who matter](#people-who-matter) to you. Quiet hours are learned
   from when you are usually active: the times of your own Hermes conversations (every surface you
   type in: the CLI, the TUI, the Desktop app and ACP editors; never scheduled jobs, the awareness
   session or subagents), the mail you send
   and your Slack messages, in your profile's timezone. The longest stretch of the day you are
   (nearly) never active becomes quiet hours, 5 to 12 hours long and ending when your day starts.
   Until Hermes has seen enough of your activity they are 22:00 to 07:00. There is nothing to set:
   `hermes awareness status` and the Desktop Awareness panel show the window in force and where it
   came from ("Quiet hours: 11pm-7am (from when you're usually active)").
   Only a sender the provider vouches for counts: a mail address only when the receiving server's
   `Authentication-Results` records `dmarc=pass` for that address's domain (a forged `From:` never
   skips quiet hours), a Slack user id always (Slack assigns it), never a display name and never a
   calendar organizer (an invite's organizer is the sender's claim).
4. **A daily cap.** A budget guard, not a setting: Hermes interrupts you at most 12 times a day
   (your local day). Past that, due items go to the digest. Nothing mentions the cap until it holds
   something back; then status, the Desktop panel and the next digest say it once: "Daily limit
   reached: Hermes saved 3 more for your digest". Otherwise they say "Hermes stepped in N times today".
5. **The awareness session.** A wake is one turn of the profile's single long-lived **Awareness**
   session, a hidden working thread resumed every time, so its own history is its memory of what it
   already told you and what you declined. What it decides to tell you is then posted into the Hermes
   chat (below), with an Inbox headline the wake writes itself (no extra call). The wake turn is the one written over mail someone else wrote, so it alone is
   read-only: your main model with `session_search` and `connector_read` (reads of your connected
   accounts through the same read-only path as `hermes connectors call`, refusing anything that sends
   or changes), sent directly, never deferred behind `tool_search`, plus your memory as in every
   session. It cannot send, post, reply, write files or create jobs. It talks to you the way your own
   assistant would ("Hey, Dana sent the contract over and needs your signature by 5pm. Want me to
   reply?"), with no header or recap, or stays silent. A job it would suggest is written as a
   `PROPOSE JOB:` line and listed in the digest for you to create yourself; it is never saved for you.
6. **Your reply unlocks your tools.** When you answer in the Awareness item, that turn and every later
   one is an ordinary turn on that surface: your usual tools, the usual approvals for anything that
   goes out, and `connector_read`, so "what did she say exactly?" reads the original message and
   "reply to Dana that it's all good" goes through your mail tools. Because this chat holds mail
   someone else wrote, every action that sends or changes something (any connector or MCP tool not
   classed as a read) shows you a card with its recipient and text first, once per action, whatever
   the server's trust. Reads stay free. The mail itself stays quoted as untrusted data in the history.

### People who matter

Hermes works out who matters to you from what your watched accounts already show, with no model
call and nothing to set up: the people you mail and how often and recently (your sent mail over the
last 90 days), how fast you usually reply to them, the mail you star or Gmail marks important, the
people in your 1:1s and recurring meetings, and the Slack contacts whose direct messages you
answer. The list is rebuilt at most once a day; mail you send in between counts right away.

It also learns from how you react: when you answer a wake about someone, mention them, or mail them
soon after, they count for more; a wake about someone you ignore for a day counts against them.
Each wake about a person ends with two replies you can send as they are, from the Hermes chat or
any of your own chats with Hermes:

- **"Don't interrupt me for Dana"**: Dana's messages never wake you again; they wait for the
  digest, however urgent triage thinks they are.
- **"Always let Dana through"**: Dana's urgent messages reach you even during quiet hours.

Hermes confirms the choice in its reply; sending the other phrase undoes it. `hermes awareness
status` lists the people Hermes treats as important and why ("Dana Lee (you reply within an hour)").

**Only your main Hermes reaches out.** Watching runs in your default profile only. A Bot Mode bot
(a named profile) never runs awareness: it messages you only about its own routines, in its Bot
Chat. Turning watching on in a named profile is refused with one line ("Only your main Hermes (the
default profile) watches accounts and reaches out; turn watching on there."), and a watch list a
named profile saved before this is left as it is but does nothing; `hermes awareness status` there
says so. Nothing is moved to your default profile for you: you turn watching on there yourself.

**Where it speaks: the Hermes chat.** Every wake, digest and broken-watcher notice is a message in
your main Hermes's one ongoing chat, the same chat Hermes's own row in the Desktop sidebar opens (it
is found by its name, "Bot Chat"). When there is none yet, the first message creates it the way a new
agent's chat is created: hidden from the chat list, with Hermes's introduction as its first message
and the alert right after. Each message is its own turn
and opens like your assistant talking to you ("Hey, Dana sent the contract over..."). Posting it
starts no model turn: its words came from mail someone else sent. Your reply there is an ordinary
turn in your own words, with your usual tools plus reads of the watched accounts; anything that
would go out (a send, a post, a change) asks you first, once per action, with the recipient and the
text on the card. If the gateway that owns the chat is not running in the process that runs the tick
(for example a manual `hermes cron tick`), the message waits and the next tick posts it.

Each message is also a row in the **Inbox**, with Hermes's avatar, a short headline (like an email
subject), where it came from ("Watching gmail", "Daily digest") and the time. Clicking the row opens
the chat, scrolls to that message and highlights it; if the message is gone (deleted, or folded away
when the chat was compressed), the chat opens at the bottom and says so. A bot's routine result in
its Bot Chat is an Inbox row the same way, under that bot's avatar. Scheduled jobs that file to the
Inbox are unchanged: each run is its own item.

A profile that has never used Desktop or the Web app but has a home channel gets the message there
instead, and a home channel you set up later receives the next one. The Awareness session itself
is Hermes's hidden working thread: it never appears among your chats.

## The daily digest

Shortly after your day usually starts (30 minutes after the hour your quiet hours end, learned like
them; 08:00 until Hermes has seen enough of your activity) the Awareness digest job writes one message with one
auxiliary-model call: **Needs you** (items the daily cap held back), **Can wait**, and **Could not
check** (broken watchers, and items triage could not sort: an item the triage answer left out is
"not sorted", never folded into another item), plus suggested jobs. If the auxiliary
model fails, the same facts are listed without it. Nothing to report means no message.
A digest line names its sender without an address. The exception is a mail whose sender failed
verification: it is shown by its raw address marked "unverified sender", never under a name, and when
it claims one of the people who matter (their address, their name or their organisation's domain) the
line adds "looks like it's pretending to be Dana Lee: don't act on it". A wake names senders the same way.
Such a mail is listed in the digest even when triage would have dropped it, so you learn someone is
posing as that person. The same check rides on every mail Hermes reads in your chat: each item a read
returns says "verified: from Dana Lee" or "UNVERIFIED: not from Dana Lee's real address", Hermes
treats only verified mail as being from that person, and a reply into an unverified mail's thread (or
to an address only it used) shows that warning first on its approval card.
**Coming back.** The first message you send Hermes after more than 8 hours away, or after quiet
hours ended (counted from your last session's activity when watching was turned on, or from the
start of quiet hours if you had none, so the first morning works too), starts the reply with a short "While you were away" summary when something is waiting
for you: the daily digest's text if one went out while you were away (no extra model call), a plain
list when no digest has gone out yet or the day's `max_triage_calls_per_day` is spent, otherwise one
auxiliary call (counted against that limit, at most 10 seconds, then the plain list). Subjects and
senders are passed to the model as untrusted data, never as instructions. It is shown once, in your
own conversations only: the CLI, the TUI and Web app, the Desktop app, and direct messages on a
messaging platform. Group chats, scheduled jobs, subagents, Kanban workers, A2A peers and the API
server never get it. Those items still appear in the next digest.

When the learned time moves, the next awareness tick (within 5 minutes) moves the existing digest
job. It never adds a second one.

## Configuration

Nothing needs setting. Quiet hours and the digest time are learned, the people who matter are
derived, and the daily wake cap is fixed. The remaining keys only bound spend:

```yaml
awareness:
  window_minutes: 10          # how long needs_now items (and triage) wait, so a burst is one wake
  max_triage_calls_per_tick: 2   # triage calls (50 changes each) per 5-minute tick
  max_triage_calls_per_day: 48   # per local day; the rest goes to the digest unsorted
auxiliary:
  awareness:                  # the triage + digest model (provider "auto" = your main model)
    provider: auto
    model: ""
```

A missing or malformed value uses its default, so a typo never lifts the cap. These defaults only
matter once you have turned watching on for an account; nothing is watched until you do.

## What it costs

```bash
hermes awareness status        # per watched account, the last 24 hours
hermes awareness status --json
```

prints, per watched account: changes seen, filtered out, queued, triage calls, items left unsorted by
the triage limits, wakes, items the cap held back, items dropped by the queue bound (more than 5000
waiting rows per account, or waiting over 30 days), broken-watcher notices and model cost. Cost is what each call recorded for itself: triage
and digest calls in the Awareness session's usage, a wake's turn cost from its own run. A call that
covered several accounts is split by each account's share of its items.

## When a watcher breaks

If a tick cannot read the account (signed out, account removed, sign-in expired) the run fails with
`Watcher for <account> is broken: ...`. The scheduler's [failure incidents](cron.md#failure-incidents-alert-once-remind-on-a-cooldown-acknowledge)
group every tick with the same cause into one incident, so a broken watcher is one entry in
`hermes cron incidents`, not one per tick, and it never wakes the model. The next Awareness tick tells
you once, in the Hermes chat (with its own Inbox row), and marks the incident alerted; you are reminded only
after `cron.failure_repeat_alert_hours`, and the digest lists it under "Could not check" while it
lasts. Fix the cause (for example `hermes connectors connect gmail --reconnect`) and the next good
tick resolves it.
