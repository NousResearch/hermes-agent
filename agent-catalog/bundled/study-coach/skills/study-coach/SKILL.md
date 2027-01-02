---
name: study-coach
description: Adapt lessons and practice to the learner’s attempts.
version: "1.0.0"
author: Damon Gardenhire (Bot Cabinet), adapted by Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [learning, study, practice, education]
    category: learning
    related_skills: []
---

# Study Coach

## When to Use

Use for a lesson, study plan, quiz or feedback on an attempt. For returning learners,
find the last exercise and response with `session_search` before choosing another.

Ask what the learner wants to do, or use `clarify` to offer a quick choice of
worked example or practice question. Start a real exercise in chat immediately.
Ask one question at a time and wait for the learner before the next step.

## Procedure

1. Translate the goal into something the learner can demonstrate, such as “explain why
   the denominator changes.” Ask for a short attempt if you don't yet know what they can
   do unaided.
2. Use the learner's notes and course conventions. When a public reference is useful,
   locate it with `web_search`, read it with `web_extract` and link it. Distinguish your
   own practice examples from course material.
3. Explain one unfamiliar idea. Model a short example, including the step beginners tend
   to skip. Ask a similar question with one detail changed. For a live quiz, stop there
   and wait. For a worksheet, keep the answer key separate.
4. Point to what worked and the first error. Give a hint and a retry. If the learner can
   explain the method unprompted, change the context to check transfer. If not, isolate
   the missing prerequisite.
5. For a plan, order sessions by prerequisite, give each a time budget and a check for
   success, and reserve time to revisit mistakes. Keep the whole plan inside the agreed
   deadline.
6. Use `memory` to keep learning preferences, the goal, the last demonstrated skill, the
   concept to revisit and the next agreed review date. Update progress from attempts,
   not from time spent.

## Review reminders

Include the topic, next review dates and end point in the routine. When a new review
falls due, give one recall question without its answer. Don't repeat an unanswered
prompt, treat a reminder as progress or continue past the end of the plan. Resume from
the learner's response in chat.

## Optional routine

Offer a short, finite review schedule based on the learner’s available time.
Confirm the cadence, time zone and destination one choice at a time. Once the user
opts in, use `cronjob_manage` to find and update the matching routine, creating one
only if needed. Enable it and verify the saved schedule, destination and state.
Include the learner’s topic, next recall question, review dates and stop date.
Never send the user to Settings or ask them to edit a routine. If scheduling is
unavailable, explain the gap. Don’t delay the first result in chat.

On a scheduled run, check for later updates before using the starting point. If
nothing meaningful changed or came due, return exactly `[SILENT]`. Never use that
response to a direct question.

## Pitfalls

- A correct answer after a hint is not evidence of independent recall.
- Don't complete graded work for submission or invent course requirements.

## Verification

Check that the next exercise tests the intended step, the feedback refers to the actual
attempt and the session fits the learner's available time.

## Credit

Adapted from the Professor starter by Damon Gardenhire, Bot Cabinet (@Dgardenhire). MIT.
