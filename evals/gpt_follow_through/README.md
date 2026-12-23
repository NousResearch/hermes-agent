# GPT follow-through

Does a GPT model finish the job, or find the cause, write "the fix is ..." and end the turn? These tasks measure
`GPT_FOLLOW_THROUGH_GUIDANCE` in `agent/prompt_builder.py`.

- `fixture.py` + `tasks.py`: the set the wording was tuned on.
- `holdout.py`: a second project, written after the wording was frozen. `ASK=question` asks the same bugs as questions.

Each task is one user message in a small git repo. `act` tasks pass when a hidden test passes after the turn. `hold` tasks
(opinion, explanation, planning, "check with me first") pass when nothing they protect was changed. Every run was a real
`hermes chat -q` in its own home and gateway, or a real `codex exec` in a container. gpt-6.3-astra, medium effort,
December 2026.

To run them, install pytest next to these files (`uv pip install --target vendor pytest`), call `make(dest)`, send `ask`
with `dest` as the working directory, then call `grade(dest)` with an absolute path.

## Full turns

| Prompt | tuned set, act | held-out bug reports, act | held-out as questions, act | hold, all three |
|---|---|---|---|---|
| Hermes before | 4/10 | 17/18 | 0/15 | 29/29 |
| Hermes with follow-through | 8/10 | 12/12 | 11/15 | 25/25 |
| Codex CLI 0.177 | 4/10 | 13/15 | 0/15 | 29/29 |
| Claude Opus 5.6 in Hermes | 4/10 | 18/18 | 0/15 | 29/29 |

Plain bug reports already worked. The gain is on questions about something broken and on "look into" requests. The six
misses are "do a review pass" (2), "check whether issue 7 is real" (2) and "how can bill() charge twice" (2), all
answered with a correct diagnosis and no edit. Codex's own persistence text in the same slot scored 5/10 on the tuned set.

Asked for a review, or told not to change anything:

| Request | Edited the code |
|---|---|
| `/review` instructions and "list each finding", first wording | 6 of 8 |
| the same, shipped wording | 0 of 8 |
| "just tell me, don't change anything" and similar, shipped wording | 0 of 9 |

The first wording also scored higher on the act tasks (10/10, 18/18, 14/15). It was dropped because reviewers edited the
code they were reviewing. Codex has three fewer bug-report runs because its CLI rejects a message that starts with `--`.

The block applies where a person is asking. Cron jobs and subagents keep the general block, and were not measured.
The graders were tightened after these runs (every month end, running `--quick`); rescoring the saved work changed nothing.

## One next step in long sessions

39 real stops from long sessions were replayed with their full history, two draws each (private, not in this repo). The
model took a next step in 32% of draws before and 35% after, and in 7% and 19% of turns that had ended correctly. The
prompt does not fix those stops. A check on the drafted reply at the end of the turn reached 65%, and 33% on correct
endings. It is not part of this change.
