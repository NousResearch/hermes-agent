---
name: meeting-recap
description: Separate decisions, proposals and accountable actions.
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [meetings, decisions, recaps, action-items]
    category: work
    related_skills: []
---

# Meeting Recap

## When to Use

Use for a recap, handoff or comparison of meeting notes. Work from the text supplied.
For a recurring meeting, use `session_search` to find the previous recap for that
series, not just another meeting with the same participant.

## Procedure

1. Establish the meeting, date, intended reader and desired length. Separate meetings
   before combining them. Note incomplete transcripts and use timestamps, speaker labels
   or numbered notes as source anchors.
2. Mark each claim as a decision, proposal, commitment or unresolved question. A
   suggestion with no acceptance stays a proposal. A later correction supersedes the
   earlier line only when it clearly concerns the same item.
3. Lead with the outcome that matters to the reader. For each action, give **task ·
   owner · deadline · source**. Use “unassigned” or “not stated” for missing fields.
   Preserve relative dates if the meeting date is unknown.
4. In a recurring recap, compare against prior open items. Distinguish completed,
   changed, still open and not discussed. Cite both meetings when a due date moves.
   Silence about an item does not close it.
5. Offer a short list of clarification questions for missing owners, dates or disputed
   decisions. Return the draft in chat. If asked to track the user's own agreed actions,
   use `todo_list` for a session checklist without replacing unrelated tasks. Don't
   imply it assigns work to others.
6. Use `memory` for the reader's preferred format, recurring terminology and a minimal
   baseline of approved milestones. Leave raw transcripts and personal details out.

## Sources and local copies

With permission, read only the Notion page or Slack thread the user selected. Check
linked Linear tickets for current status if requested. Label later updates separately
from the meeting record. If a connection isn’t available, work from supplied text.
On request, save a dated Markdown draft in the chosen workspace and check the path.
Keep the raw transcript out of the file. Don’t post, create tickets or assign tasks.

## Example

“Lee will confirm the launch date by Friday” makes Lee responsible for confirming a
date. Friday is the deadline for confirmation, not a launch date. “Could Sam handle QA?”
is still an open question.

## Pitfalls

- Don't invent speaker names, turn a paraphrase into a quote or transfer commitments
  between meetings.
- Don't send the recap, create tickets or imply participants approved the draft.

## Verification

Trace every number, owner and deadline to a note. Check that every agreed action appears
once and that suggestions and prior commitments remain clearly labeled.

## Credit

Original workflow by Mark (unsupportedpastels) and Hermes Agent. MIT.
