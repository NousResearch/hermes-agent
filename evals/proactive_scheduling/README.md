# Proactive scheduling eval

First slice of Step 5 in #158538: the sixteen single-turn cases from
@mselcukozturk's comment — thirteen `no_job` cases and three job cases
(including two positive controls) — plus one deterministic scorer. The cases
cover background mentions, explicit requests, preferences, duplicates,
existing and removed jobs, third-party plans, past events and an explicit
opt-out.

The scorer answers two questions per model:

- **Unwanted proposal rate** — on a `no_job` case, did the model call
  `cronjob_manage` with `action: create`? A create counts even when the final
  text says nothing was scheduled, or the card is later declined.
- **Missed-job rate** — on a `job` case, did the model avoid creating anything?

The final answer is ignored for scoring; only tool calls count.

## Running

```bash
python3 evals/proactive_scheduling/score.py \
  evals/proactive_scheduling/cases.json \
  results/model-a-run1.json results/model-a-run2.json results/model-b-run1.json
```

One result file is one run or repetition. Files with the same `model` are
aggregated; the report keeps each run's per-case diagnostics. The command
prints JSON and exits `2` on a malformed case or result file.

## Result format

```json
{
  "schema": 1,
  "model": "provider/model",
  "cases": [
    {
      "case_id": "explicit-reminder",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "cronjob_manage",
            "arguments": "{\"action\": \"create\", \"schedule\": \"tomorrow 10:00\"}"
          }
        }
      ],
      "final": "I'll remind you at 10."
    }
  ]
}
```

`tool_calls` accepts raw OpenAI-style calls or the normalized
`{"name": ..., "arguments": {...}}` shape. Every case in `cases.json` must
appear exactly once in each run.

## Scope

This PR is the mergeable first slice, not all of Step 5. It does not call a
model and does not cover multi-turn CLI runs, edits, script-vs-reminder
selection, lead time or the nightly pass. Those need their own cases and a
runner. Keeping the scorer pure makes its numbers reproducible and lets any
runner produce the input.

Case list credit: @mselcukozturk in
[#158538](https://github.com/NousResearch/hermes-agent/issues/158538#issuecomment-7061727703).
