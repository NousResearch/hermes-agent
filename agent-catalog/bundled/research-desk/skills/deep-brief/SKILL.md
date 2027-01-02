---
name: deep-brief
description: "Weigh the best evidence for and against an answer."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [research, evidence, writing]
    category: research
    related_skills: [research-intake, evidence-delta, source-audit]
---

# Write a brief

## When to Use

Use for a sourced answer or a comparison the reader may revisit. Begin with the
decision, constraints and source rules from the conversation or `research-intake`.

## Build the case

1. List the few facts that could decide the choice. Compare options against hard
   constraints first. For notes only, read the supplied material without searching
   the web. Preserve the reader’s document labels and section references.
2. For public evidence, use `web_search` to find original documents, then open them
   with `web_extract`. Record the publisher, URL, relevant section or table, event
   date, publication date and date checked. If only an abstract is available, limit
   the claim to what it actually says.
3. Keep a working table: **claim | supporting passage | limit | contrary evidence**.
   Trace secondary reports to the same underlying study so it counts once. Compare
   like periods, populations, units and definitions. For disputed facts use
   `source-audit` before choosing a side.
4. Seek the strongest reason the leading answer could be wrong. Look for a failed
   replication, a different comparison group, an exception in the terms or a later
   correction. Explain which evidence fits the reader’s situation better and why.
5. Stop when another source would only repeat an existing fact. If a key unknown
   could reverse the decision, say so rather than forcing a recommendation.

## Write the brief

Start with a one-sentence answer and its most important condition. Follow with the
decisive facts, each beside a direct link or note reference. Give the strongest
counterexample a fair reading. Name the remaining gap and the next piece of evidence
that would change the answer. Separate observed facts from your inference.

For a tracked question, save a dated Markdown brief in the agreed workspace under
`research/<topic>/YYYY-MM-DD.md` using a safe topic alias. Version same-day updates.
Include the decision rule, sources, dates, answer and change test. With permission,
keep a compact dated conclusion and path in memory. If storage is declined, deliver
in chat only. Publishing a copy needs separate approval of content and destination.

## Pitfalls

A source can establish that a policy was announced without proving it took effect.
A report about a survey is not independent corroboration of the survey.

## Verification

Reopen each decisive passage. Check quotes, dates, units and denominators, then
check the saved brief opens and its conclusion matches the chat answer. State any
source you couldn’t check.
