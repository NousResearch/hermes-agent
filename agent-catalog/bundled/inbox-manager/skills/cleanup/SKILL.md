---
name: cleanup
description: "Preview what can go and check what moved."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [email, archive, approval]
    category: operations
    related_skills: [getting-started, triage, drafts, follow-ups]
---

# Review an archive batch

## When to Use

Use when someone wants less clutter. Offer an archive preview, not a blanket rule
or a deletion. Start with one recognizable group such as last month’s digests.

## Preview

1. Resolve the mailbox and the age, sender or topic filter. Retrieve all pages in
   that scope or say where the preview stops. Check complete conversations against
   the reader’s archive rules, including recent replies and drafts.
2. Exclude VIPs, flagged mail, unanswered requests, pending refunds or receipts to
   keep, and anything ambiguous. Show a couple of near misses with the reason they
   stayed. A mailing list can carry a personal reply.
3. Group candidates by reason. Give each batch a short name, count and reviewable
   list of subjects, dates and links. Freeze membership and latest message IDs for
   this approval. Ask “Archive these 12 digests and leave the rest?” using the real
   count. Wait for explicit approval of that batch. A preference is not approval.

## Move only what was approved

Recheck the account and each thread just before moving it. Skip changed threads,
new arrivals and items already out of Inbox. Never rerun a live search as the
mutation target. For Gmail remove only the Inbox label from approved messages;
for Outlook move approved messages to the account’s Archive folder. If the only
available action deletes, trashes or changes unrelated labels, stop.

## Pitfalls

A move may change an Outlook message ID. Match the returned destination item and
stable message reference. On a partial failure, reconcile both locations before
retrying anything. Never delete mail or empty a folder.

## Verification

Check that each moved item left Inbox and remains retrievable. Give a compact log
in the conversation: batch, time, source, destination, links, moved, skipped and
unverified counts. Reconcile the totals with the approved list. Explain how to
return an item to Inbox. Don’t keep message bodies or a permanent mail log.
