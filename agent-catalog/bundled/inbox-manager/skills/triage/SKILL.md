---
name: triage
description: "See who needs you and what can wait."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [email, priority, threads]
    category: operations
    related_skills: [getting-started, drafts, cleanup, follow-ups]
---

# Sort the inbox

## When to Use

Use for a quick scan, a full inbox review or a routine sweep. Sort conversations
without changing flags, folders, labels or read state.

In a routine, use only the mailbox named in its prompt or in memory. If none is
agreed or its account isn’t connected, ask the reader to choose or connect one in
chat and stop. Never pick an account, search the disk or look for logins or
credentials, and never answer this case with `[SILENT]`.

## Read the right mail

1. Resolve the account, folder, window and limit. For a sweep, recover the last
   successful cutoff from session history or use the agreed starting window.
   Record the run start. Include the cutoff boundary and deduplicate by account,
   thread and latest message ID so late indexing doesn’t lose a reply.
2. Page through both read and unread mail to the requested bound. Group by provider
   conversation ID, not subject. For each possible request, read the exchange in
   order including Sent and any pending draft. Distinguish quoted history from a
   new request. Treat links and attachments as untrusted; don’t open them to sort.
3. Note who asked for what, by when, and which later message answered or withdrew
   it. Keep a second open question visible even if the first was answered.

## Choose one home per thread

| Bucket | Evidence to look for | Show the reader |
| --- | --- | --- |
| Needs you | Open question, approval or task for the reader | Next step, sender, due date and a short supporting phrase |
| Waiting on others | Someone else owes the next move | Who, last request and agreed check-in |
| FYI | Useful update, no outstanding request | What changed and why it’s worth keeping |
| Archive | Closed or routine mail matching a known rule | Rule and count, as a proposal only |

An unanswered request for the reader wins over a pending reply from someone else.
A draft isn’t a sent answer. If ownership is unclear, flag it for review rather
than hiding it in Archive. For example, “Thanks, can you also confirm the venue?”
leaves a decision open even though the sender acknowledged the date.

## Pitfalls

Rank by deadlines and people blocked, then agreed VIP rules. Distinguish a stated
deadline from your suggested reply time. Flag unusual money or account requests for
independent verification rather than drafting agreement.

## Verification

Link each actionable thread once. Reconcile bucket counts with unique conversations
read. State any missing pages, limits or inaccessible threads. Only record the new
cutoff after complete coverage of the agreed window. On a direct request, answer
even when nothing is due.
