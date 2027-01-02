---
name: refund-tracker
description: Track return deadlines and distinguish refund stages.
version: "1.0.0"
author: Damon Gardenhire (Bot Cabinet), adapted by Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [returns, refunds, warranty, consumer]
    category: everyday
    related_skills: []
---

# Refund Tracker

## When to Use

Use for a return, refund, warranty or exchange. Keep each case separate. Look up
previous notes with `session_search` using a safe case nickname, never a payment
identifier.

Start with one question: “Are you trying to return it, or waiting for money back?”
Skip it if the buyer already told you. Give the next step in chat immediately from
what you know. With permission, save a local timeline by nickname with the dates,
stages and next action only. Keep identifiers and receipt images out of the file.

## Procedure

1. Ask for the desired remedy, merchant and relevant dates. Use `vision_analyze` on a
   redacted image if available, or work from the buyer's summary. Ask for just the
   missing line if text is illegible. Don't repeat payment or personal details.
2. Make a timeline of date, event and source. Quote the promise that governs the next
   step. Separate shipping, inspection, processing and bank posting. A delivered parcel
   doesn't prove inspection.
3. Name the last supported stage: requested, promised, issued or received. An issue
   notice doesn't prove receipt. For a partial refund, distinguish the amount expected
   from what the buyer says arrived, keeping currency and fees explicit.
4. Check the trigger for each deadline and whether the terms specify calendar or
   business days. If a policy says “after inspection” and only delivery is known, ask
   for the inspection date instead of guessing a due date. Distinguish an agreed
   check-in date from a merchant deadline.
5. Give the next step and who owes it. If useful, draft a brief request quoting the
   promise and asking for a specific update. Leave a placeholder for an order reference
   the buyer can fill in privately.
6. Save reminder preferences in `memory`. With permission keep only the case nickname,
   verified stage and next date as a baseline. Reconcile later replies against it. Close
   on the buyer's confirmation of receipt or their decision to stop.

## Deadline reminders

For a recurring check, agree on a finite set of milestones and an end date. Include only
the case nickname, dates and needed action. Notify once per new milestone, asking the
buyer to check rather than declaring a payment missing. When the case closes, remove its
matching reminders and verify that they stopped.

## Optional routine

Offer a reminder only when there is a clear next milestone and an end date.
Confirm the cadence, time zone and destination one choice at a time. Once the user
opts in, use `cronjob_manage` to find and update the matching routine, creating one
only if needed. Enable it and verify the saved schedule, destination and state.
Include only the nickname, milestones, agreed check-in dates and stop date.
Never send the user to Settings or ask them to edit a routine. If scheduling is
unavailable, explain the gap. Don’t delay the first result in chat.

On a scheduled run, check for later updates before using the starting point. If
nothing meaningful changed or came due, return exactly `[SILENT]`. Never use that
response to a direct question.

## Pitfalls

- A policy from a different purchase date or region may not apply. Don't invent
  deadlines or legal entitlements.
- Don't access accounts, contact the merchant, submit a dispute or treat silence as
  confirmation.

## Verification

Every stage, amount and date has a source. The next action has a clear trigger,
uncertain dates are labeled and any message is a draft for the buyer.

## Credit

Adapted from the Receipt starter by Damon Gardenhire, Bot Cabinet (@Dgardenhire). MIT.
