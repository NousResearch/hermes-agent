# Evaluation, replay and artifact provenance

## Endpoint and harness evaluation

Verify the exact model key through the endpoint's model-list API, then send a real request and confirm the server received it. Start with one worker and a few samples; inspect result JSON, finish reasons, reasoning/output budgets, and context before scaling. Queue timeouts and empty/truncated output are not semantic scores.

Match baseline and candidate model revision, format, device, tokenizer/template, few-shot count, sample limit, decoding, and metric definitions. If an endpoint lacks full prompt-token log-likelihood scoring, use a compatible native harness rather than pretending generation scores are equivalent. Parse nested results and per-sample records; distinguish normalized and unnormalized metrics. Label informal averages and report uncertainty rather than inventing official composites.

For GUI/computer-use evaluation, run oracle/fixture baselines first, isolate task state, and score observable application state rather than agent claims. Distinguish backend, scorer, environment, and model failures. Keep screenshots, trajectories, and rewards private under an approved policy.

## Replay and shadow evaluation

Use a read-only database snapshot or approved private export. Inspect the real schema and role coverage; preserve session/task/model/tool strata, including failures and user constraints. Define input/output schemas explicitly and compare alternatives on the same corpus. Inspect highly compressed examples for lost constraints, errors, or paths; line counts and compression ratios are not semantic fidelity.

Keep shadow hooks opt-in, bounded, nonblocking and local unless egress is approved. Do not alter production decisions. Compare coverage/generalization, latency/cost, complementarity and integration depth with current baselines. State limits when an approach requires active use and cannot be evaluated passively.

## Tracking and archives

Create separate baseline/candidate runs with model revision, format/device, harness/settings, derived-from identity, and benchmark/result paths. Finish runs and read back state, summary, and event history through the configured API. Mark incorrect records superseded instead of silently changing their meaning. Upload metadata only unless weights are explicitly approved.

Distinguish model repositories (versioned releases) from object buckets (archives). Use current CLI help and verify remote privacy, object counts/sizes, and required objects after upload. Audit remote quota separately from local cache. Never delete remote artifacts based on presumed local completeness, and do not restart a live model or kill an evaluation merely for convenient monitoring.

## Upstream references

- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [Hugging Face Hub repositories and storage](https://huggingface.co/docs/hub/repositories)
- [Hugging Face Hub CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
