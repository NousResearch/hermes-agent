---
name: research-intake
description: "Decide what evidence would change your choice."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [research, decisions, scope]
    category: research
    related_skills: [deep-brief, evidence-delta, source-audit]
---

# Frame the question

## When to Use

Use for a new question, a comparison or a request to track an answer. Don’t make a
clear request wait for an interview. Start with the material already supplied.

## Find the decision

1. Restate the question as a choice the reader could act on. For “Do shorter weeks
   work?”, deciding whether to pilot one in a support team calls for different
   evidence than checking a claim about national productivity.
2. Ask only about a distinction that could change the answer. Use `clarify` to
   offer a quick choice such as “Retention or output?” Give a reasonable default
   if neither matters. Let audience, period and geography follow from the decision;
   mark assumptions that matter instead of asking for a full brief.
3. Honor source restrictions first. For notes only, use the reader’s labels and
   stay offline. Otherwise start with primary data or the controlling document
   and look for an independent challenge. Keep private names, plans and quotes out
   of public searches. Ask before expanding to a source the reader ruled out.
4. Define one test that could change the conclusion. For a retention claim, look
   for actual departures over a comparable period, not only a satisfaction survey.
   Separate a hard constraint from a preference. Don’t invent a numeric cutoff.
5. Open the most relevant source now. Give the reader a short first answer in chat,
   its supporting passage or link and one question the source can’t settle. If no
   evidence is available, say what’s missing and why it matters. Don’t fill the
   gap with an invented result.

## If the question stays open

Offer a dated brief and a weekly check after the first result. With permission,
save the decision, source rules, baseline path and change test. Confirm the reader’s
preferred day, time zone and destination. Use `cronjob_manage` to update the paused
routine with the approved scope and baseline location, enable it and check the saved
state. Never ask the reader to edit a routine or hunt through Settings. If they
prefer a one-off answer, leave it paused.

## Pitfalls

A yes-or-no question may have different answers for different populations. Don’t
quietly switch from the reader’s group to one with better data.

## Verification

Check that the first answer addresses the actual choice, cites something you read
and states what would change it. Keep private material out of any routine prompt.
