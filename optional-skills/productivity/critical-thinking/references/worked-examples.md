# Worked Examples

Five short runs of the loop, one for each common situation. Notice how little of the full
apparatus is used — most of the value is in the first two or three questions.

---

## 1. A leading question with a false premise

**The user asks:** "Why did the new prompt cut costs by half?"

- **FRAME** — The question assumes (a) costs fell and (b) the prompt caused it. Check both
  before explaining. A "why" question smuggles its claim in.
- **EVIDENCE** — Read the spend log and the config diff. Costs: yesterday $4.10, today $2.30 —
  fell, but the day is not over. The prompt change landed only this morning. No controlled
  comparison.
- **ALTERNATIVES** — Fewer runs today; a cheaper model routed in; cache hits; the prompt is
  not the cause at all.
- **TEST** — Compare cost per run, not cost per day; check the model field and run count.
- **ANSWER** — "Costs are down ~44% so far today, but the day is partial and run count is
  half; per-run cost is flat. The prompt has not been shown to be the cause. Confidence low."
- **Lesson** — Answer the presupposition before the question. A number can be true and the
  implied cause false.

---

## 2. A paper claim

**Claim:** "Our method improves success rate by +8 points on Benchmark Y."

- **FRAME** — +8 points absolute or relative? On which split? Compared with what baseline?
- **EVIDENCE** — The paper reports 72% vs 64%. Baseline is not the strongest one in the
  table. Three seeds; ±2.1 std. Test split used for model selection (suspected leak).
- **ALTERNATIVES** — More training compute; tuned baseline; seed cherry-picking; a test-set
  contamination; the gain is real but narrow.
- **TEST** — Check the ablation table and the baseline's compute; ask for per-seed numbers;
  compare on the held-out split without selection.
- **WEIGH** — The gain may be real but the causal claim is not established; the effect is
  ~ 2–3× the seed noise on one split.
- **ANSWER** — "+8 points on this split with a weak baseline and three seeds; plausible but
  unproven, medium-low confidence; the ablation does not isolate the mechanism; ask for
  held-out and tuned-baseline numbers."
- **Lesson** — Read the number in units; find the baseline; variance before verdict.

---

## 3. A decision

**Decision:** "Should we spend $200 on extra compute for the sweep, or stay on the free tier?"

- **FRAME** — Objective: how many candidate configs can be tested before the deadline.
  Options: free tier only; $200 extra; a smaller targeted sweep; do nothing.
- **EVIDENCE** — Free tier: ~6 runs/day, deadline 4 days → ~24 runs. Paid: ~150 runs. Past
  sweeps: about 1 in 20 configs beat the baseline (5% hit rate).
- **ALTERNATIVES** — The hit rate may be lower for this family (last sweep 0/30).
- **TEST** — The value of information: what would we do with 150 runs that we cannot do
  with 24? If the plan is the same screen, the extra runs mostly buy precision.
- **WEIGH** — EV ≈ (chance the family has a real hit) × value of the hit × hit rate, minus
  $200. Reversibility: money is spent, experiment is repeatable. Worst case: $200 and no
  hit.
- **PRE-MORTEM** — It is a month later and we regret it: the sweep found nothing, the best
  config was already known, and the deadline slipped from setup time.
- **ANSWER** — "Targeted sweep on the free tier first (24 runs, 2 days); spend only if the
  screen clears. Confidence medium. Would change if the screen shows 2+ wins."
- **Lesson** — The outside view (base rate) and a pre-mortem do more than a long pros/cons
  list.

---

## 4. A disagreement with a co-author

**They say:** "The ablation proves the gain comes from the new loss."

- **STEELMAN** — If removing the loss drops performance to baseline while keeping everything
  else fixed, that is strong evidence the loss is responsible. That is a fair reading.
- **CRUX** — Did the ablation change only the loss, or also the training budget and the
  number of parameters? If only the loss, they are right; if more changed, not.
- **TEST** — The ablation table and the code diff: the no-loss variant also has 30% fewer
  parameters.
- **ANSWER (DH6)** — "The ablation is consistent with your reading but does not isolate the
  loss: the removed branch also cuts 30% of the parameters. A parameter-matched no-loss run
  would settle it. Until then, confidence medium-low."
- **Lesson** — Steelman first; find the crux; answer the central point; propose the test.

---

## 5. A status claim (agent self-check)

**About to say:** "The migration is done."

- **CHECK** — Read the log / file list / exit code this turn: 3 of 4 files migrated, the
  fourth failed with exit 1. The script said "finished" because it does not stop on error.
- **ANSWER** — "3 of 4 files migrated; the fourth failed (exit 1); not done." Then the next
  step.
- **Lesson** — "Done" is a claim about external state, so it needs a read-back. The script's
  word is not the state.

---

## 6. A health / lifestyle claim from the internet

**Headline:** "This supplement boosts memory by 20%."

- **FRAME** — 20% on what measure, in whom, compared with what?
- **EVIDENCE** — The study is a 3-week trial in 24 students; no placebo; the test is a
  word-list task practised by the supplement group; the press release is from the maker.
- **ALTERNATIVES** — Practice effect, publication bias, small sample, no blinding.
- **TEST** — Find the paper: 24 participants, no control; or find a meta-analysis (probably
  says the effect is zero or unknown).
- **ANSWER** — "One small uncontrolled trial in 24 people, no placebo, with a likely
  practice effect; that does not support the headline. Confidence low."
- **Lesson** — SIFT: trace to the original context; check sample, control, conflict of
  interest, base rate.
