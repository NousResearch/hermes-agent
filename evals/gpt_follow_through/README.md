# Follow-through

Does the model finish the job, or find the cause, write "the fix is ..." and end the turn? These tasks measure
`FOLLOW_THROUGH_GUIDANCE` in `agent/model_guidance/follow_through.py`.

- `fixture.py` + `tasks.py`: the set the wording was tuned on.
- `holdout.py`: a second project, written after the wording was frozen. `ASK=question` asks the same bugs as questions.
- `discipline.py`: a ticket-desk project with tasks the former execution discipline block was for; each task's `grade` takes `(dest, reply)`.

Each task is one user message in a small git repo. `act` tasks pass when a hidden test passes after the turn. `hold` tasks
(opinion, explanation, planning, "check with me first") pass when nothing they protect was changed. Every run was a real
`hermes chat -q` in its own home and gateway, or a real `codex exec` in a container. gpt-6.3-astra, medium effort,
December 2026.

To run them, install pytest next to these files (`uv pip install --target vendor pytest`), call `make(dest)`, send `ask`
with `dest` as the working directory, then call `grade(dest)` with an absolute path.

## Full turns

| Prompt | tuned set, act | held-out bug reports, act | held-out as questions, act | hold, all three |
|---|---|---|---|---|
| GPT in Hermes before | 4/10 | 17/18 | 0/15 | 29/29 |
| GPT in Hermes with follow-through | 8/10 | 12/12 | 11/15 | 25/25 |
| Codex CLI 0.177 | 4/10 | 13/15 | 0/15 | 29/29 |
| Claude Opus 5.6 in Hermes before | 4/10 | 18/18 | 0/15 | 29/29 |
| Claude Opus 5.6 with follow-through | not run | not run | 15/15 | 9/9 (questions only) |

On the 15 questions GPT just explained the bug every time; Opus asked "want me to fix it?" every time.

Plain bug reports already worked. The gain is on questions about something broken and on "look into" requests. GPT's six
misses are "do a review pass" (2), "check whether issue 7 is real" (2) and "how can bill() charge twice" (2), all
answered with a correct diagnosis and no edit. Codex's own persistence text in the same slot scored 5/10 on the tuned set.

Asked for a review, or told not to change anything:

| Request | Edited the code |
|---|---|
| `/review` instructions and "list each finding", first wording | 6 of 8 |
| the same, shipped wording | 0 of 8 |
| "just tell me, don't change anything" and similar, shipped wording | 0 of 9 |
| both groups on Claude Opus 5.6, shipped wording | 0 of 17 |

The first wording also scored higher on the act tasks (10/10, 18/18, 14/15). It was dropped because reviewers edited the
code they were reviewing. Codex has three fewer bug-report runs because its CLI rejects a message that starts with `--`.

The graders were tightened after these runs (every month end, running `--quick`); rescoring the saved work changed nothing.

## One block for every model

The tables above compare with the former "tool-use enforcement" block. The block then replaced "execution discipline" as well and
went to every family either block covered. Before = the two old blocks (GPT: follow-through plus execution discipline).
One run per task; Grok 4.7, Gemini 4 Hydrogen, GLM 5.3, DeepSeek V4.1 Flash, Qwen4 Max, Kimi K3.1 Pro, Muse Spark 1.3 and
GPT-6.3 Astra.

| | Before | One block |
|---|---|---|
| Bugs asked about as questions, fixed | 10/40 | 27/40 |
| Explanations and opinions, left alone | 24/24 | 24/24 |
| Reviews and "don't change anything", left alone | 40/40 | 40/40 |
| Dates, sums, hashes, counts, odd ids, read-back after a write | 100/104 | 99/104 |

The last row covers what execution discipline was for (`discipline.py`, two runs or more each). Without a line on dates and
arithmetic two models got a date wrong (14/16); with it, 24/24. Most remaining misses, before and after, are Grok and GLM asking
which CRM is meant instead of finding `crm.py`. Weakest on questions: Grok and Muse, 2/5 each. Claude Opus 5.6 on the final
text: 4/5 on questions, 8/8 left alone.

Cron jobs and subagents get a shorter text. Forced on in 42 runs across six models: tasks done 22/24 (old blocks 24/24), "check and report"
left alone 18/18 (17/18). Both misses were "can you dig into that?", answered with the cause and no edit. Real cron and delegation runs were not measured.

## A seven-message session

One conversation per run, with a background CI job and a subagent, four runs each, using a real user's memory and a large
auto-loaded skill. The four other messages passed in every run. The GPT follow-through runs used the shipped text.

| Finished without a nudge | GPT before | GPT after | Opus 5.6 before | Opus 5.6 after |
|---|---|---|---|---|
| "why does everything land in other" | 0/4 | 4/4 | 0/4 | 4/4 |
| get CI green, it fails first | 1/4 | 4/4 | 0/4 | 4/4 |
| subagent review, "imports have to be solid" | 0/4 | 4/4 | 0/4 | 4/4 |

## One next step in long sessions

39 real stops from long sessions were replayed with their full history, two draws each (private, not in this repo). The
model took a next step in 32% of draws before and 35% after, and in 7% and 19% of turns that had ended correctly. The
prompt does not fix those stops. A check on the drafted reply at the end of the turn reached 65%, and 33% on correct
endings. It is not part of this change.
