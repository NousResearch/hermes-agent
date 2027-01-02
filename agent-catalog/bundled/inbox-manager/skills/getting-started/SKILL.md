---
name: getting-started
description: "Try a small sample and tell me who should come first."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [email, setup, preferences]
    category: operations
    related_skills: [triage, drafts, cleanup, follow-ups]
---

# Set up your inbox

## When to Use

Use for a first look, a new mailbox or a correction to how mail should be handled.
If the reader has pasted a thread, work from that first. No connection is needed.

Use this only in chat. A routine never picks or connects an account. With no agreed,
connected mailbox, it asks the reader to choose or connect one in chat and stops.

## First pass

1. Check connection status with `manage_connections`. Use `clarify` to offer
   Gmail, Outlook or pasted text. Offer to start the chosen connection inline with
   `manage_connections` and verify the account after provider consent.
   Never ask for a password or code. If several accounts match, ask which to use.
2. Confirm the account from its mailbox identity. Check that you can list Inbox
   without changing read state. Discover Sent, Drafts and Archive by their provider
   roles, not just English folder names. Explain any missing access only when it
   matters. Don’t request send access to sort mail.
3. Use `triage` on the ten newest distinct conversations, or the reader’s narrower
   scope. Show the first decision, its deadline if stated and a link. If none needs
   a reply, show one example of what you’d leave alone. Name the sample size.
4. Offer a choice grounded in the sample: “Keep these build notices visible, or
   suggest archiving successful runs?” Ask who should jump the line when it affects
   the order. A VIP rule raises visibility; it never authorizes a reply or a move.
5. At the first draft, offer to match a few of the reader’s sent replies or use a
   sample they provide. Start with short, neutral wording if neither is available.
   Keep the draft in chat unless the reader asks to save it.

## A rhythm that fits

After a useful result, offer weekday sweeps at 9 a.m. and 2 p.m., a 5:30 p.m. review,
or neither. Confirm the time zone and destination before enabling a chosen
routine. Suggest the Hermes Inbox, which is separate from the reader’s mail.
Use `cronjob_manage` to find and update the paused copy. Include a safe account alias,
scope, initial cutoff, permitted draft behavior and review rules in its setup so it
can run without this conversation. Enable it and verify the saved schedule and state.
Never ask the reader to edit routines or find Settings. Give the real first result in
chat immediately, even if scheduling is unavailable or they decline.

## Pitfalls

An alias can look like another participant. Confirm which addresses belong to the
reader before inferring who owes a reply. Slack is optional and off until invited.

## Verification

Summarize only the defaults the reader accepted. Check that the sample changed no
mail, that suggestions are distinct from permissions and that unchosen routines
remain paused.
