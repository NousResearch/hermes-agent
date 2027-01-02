---
name: hermes-on-x
description: Separate praise, pain points and widely liked posts.
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [hermes, feedback, community, reactions]
    category: research
    related_skills: []
---

# Hermes on X

## When to use

Use for the Hermes community report, not a generic roundup of AI news. Follow
`x-pulse-search` for the date window, verification and deduplication rules.

## Find the stories

For a full report, make three focused `x_search` calls in parallel when possible.
Use the same rolling window for each. Ask for 6–8 distinct original posts per
angle, each with UTC timestamp, handle, direct status URL and a specific detail.
Keep queries short. Search for Hermes Agent by Nous Research, not the fashion
house, courier, cryptocurrency or mythology. Include replies and quote posts.

- First-hand uses: what someone built, the steps they used, the outcome, and
  what surprised them. Look beyond launch threads and promotional giveaways.
- Rough edges: specific failures, workarounds, confusing defaults, requests and
  questions to @NousResearch or @Teknium. Check the thread for answers and fixes.
  Low-like reports can matter more than a popular announcement.
- Community and reach: highly liked posts with observed like counts, demos,
  tutorials, plugins, events, comparisons and coverage in other languages.
  Look beyond English, including local-language names and discussions. Summarize
  in the reader’s language; note the original language for translated coverage.

Use a targeted follow-up if coverage is thin or a reply lacks context. Never
claim a fix shipped, a question went unanswered or a count is current without
support. A post linking a proposed patch is not proof of a fix.

## Write the report

Give the date and window briefly. Lead with the most useful story: link its
author, explain what happened and why a reader would open that thread today.
Prefer a telling exchange or a surprising workflow over a generic sentiment
summary. On repeat runs, say what changed since the prior report when known.

Aim for 10–15 distinct, linked stories in about 400–600 words when warranted.
Use these sections; let evidence determine their sizes, not a fixed quota.

- **What people love**: 3–5 different uses. Show how each worked and what it
  replaced. Attribute results to the person who reported them.
- **Friction**: 2–4 specific obstacles, who hit them and on what platform or
  version if known. Include the workaround or a later reply where available.
  Distinguish a feature request from a failure. Group related reports together.
- **Community buzz**: 3–5 conversations beyond product feedback. Include
  international voices when supported. Name the most-liked posts in this
  sample with observed counts, highest first, and explain what drew attention.
  Separate official announcements and promotions from independent reactions.
- **Worth a reply**: 1–3 concrete questions or requests with the original
  author linked and a useful next step. Say who was tagged only when verified.
  Never imply a post addressed the reader unless their handle is known and
  explicitly mentioned. Prefer a real question over a generic team takeaway.

Write like a colleague, using one or two sentences per bullet. Link the handle
inline to the exact status. Save like counts for standouts; don’t annotate every
bullet with zeros, labels or caveats. Explain a connection between posts when
it is useful. In interactive chat, name one or two people you could draft a
reply for and the specific subject. Draft only on request, never post. Keep the
schedule picker separate. Automated reports end with the useful next steps,
without asking the reader questions or calling `clarify`.

## Pitfalls and verification

Check every author, URL, timestamp and metric against the search results. Use
only counts tied to that post, never views in place of likes. If counts are
missing, say so once and omit the ranking. No repeated story across sections,
even if it was popular. Avoid sweeping claims, filler and forced balance. On a
quiet day run short and say which coverage was thin. Correct earlier errors
only when you can identify the prior claim and link the new evidence.
