# Calibration and Forecasting

Beliefs should come with a strength that matches the evidence. This file is the practical
side: how to say a probability, update it, score it, and make a decision under it.

---

## 1. Saying probabilities in words and numbers

Use numbers when the answer matters. When words are needed, use a fixed scale (ICD 203-style,
the US intelligence community's analytic standard) so "likely" means the same thing every
time:

| Term | Probability |
|---|---|
| Almost no chance | 01–05% |
| Very unlikely | 05–20% |
| Unlikely | 20–45% |
| Roughly even chance | 45–55% |
| Likely | 55–80% |
| Very likely | 80–95% |
| Almost certain | 95–99% |

Two different things are often conflated:

- **Likelihood** — how probable the event is (the number above).
- **Confidence** — how good the evidence and reasoning behind the number are. You can be
  "60% likely" with high confidence (good data, genuinely near a coin flip) or with low
  confidence (a guess from thin air). State both when they matter: "I put it at 70%, low
  confidence — based on one example."

Also: do not use "possible" as an estimate. It hides every probability from 1% to 99%.

---

## 2. Scoring: the Brier score

For a forecast of a binary event with probability *p* and outcome *o* (1 if it happened,
0 if not):

    Brier = (p − o)²

Averaged over many forecasts: mean squared error. Lower is better; 0 is perfect, 0.25 is the
score of always saying 50%, 1 is always confident and wrong.

Examples: said 90% and it happened → 0.01. Said 60% and it happened → 0.16. Said 90% and it
did not → 0.81.

Why it matters: the Brier score is a *proper* scoring rule — it is minimised, in expectation,
by reporting your true probability. So the honest number is also the winning strategy. Keep a
forecast log (the prediction ledger) and resolve entries against real state.

Calibration vs resolution:

- **Calibration** — of the things you said were 80% likely, about 80% happened.
- **Resolution** — your probabilities are spread out enough to discriminate (always 50% is
  calibrated but useless).

A simple check: bucket resolved forecasts (`~50`, `~60`, `~70`, `~80`, `~90`) and compare the
hit rate with the stated probability. Over many entries you want the points near the
diagonal.

---

## 3. Making a forecast (a procedure)

1. **Triage** — is this question answerable and worth the effort? (Not clocklike, not
   cloudlike.)
2. **Resolve it** — write the event so that it is unambiguously true or false by a date. If
   not, rewrite it.
3. **Base rate first** — reference class: how often do events of this kind occur? Give the
   outside view before the inside view.
4. **Decompose** — Fermi: split into sub-questions that can be estimated; write assumptions.
5. **Inside view, cautiously** — what do the specifics add? Adjust from the base rate in
   small, stated steps.
6. **Alternatives and clashing forces** — what argues for and against? What would make the
   answer 10 points higher or lower?
7. **Translate to odds / a number** — avoid round-number anchoring (50/75/90); 60/40 is
   different from 40/60.
8. **Update** — when new evidence arrives, move a step, not a leap. Ask how diagnostic the
   evidence really is.
9. **Record** — write the forecast, date, and reason. Resolve it later.
10. **Post-mortem** — misses and successes: was the reasoning good or merely lucky?

---

## 4. Base rates and the outside view

- Ask: "How often do things of this sort happen in situations of this sort?"
- Pick the reference class deliberately: similar tasks, similar people, similar projects.
  Use the widest class that still resembles the case.
- Inside view ("this case is special") is allowed — but state it as an adjustment and keep it
  small. Most people over-adjust.
- Places to find base rates: past records (your own logs, git history, experiment logs),
  published statistics, published benchmark results, base-rate papers.
- Known planning base rates: projects take longer and cost more than the plan; most
  predictions made by participants are too optimistic (planning fallacy). Reference-class
  forecasting (Flyvbjerg) exists to counter it: use the outcomes of similar projects, not
  the details of this one.

---

## 5. Fermi estimation (decomposition)

Break a hard quantity into a product or sum of estimable quantities; estimate each; check
units; carry the arithmetic; give a range.

Classic: "How many piano tuners in Chicago?" — population ≈ 3M → households ≈ 1.2M →
pianos ≈ 2% of households ≈ 24k → tunings/year ≈ 1 per piano ≈ 24k → tuner does ≈ 1000/year
→ ≈ 24 tuners (order of magnitude; the standard estimate is a few hundred depending on
assumptions). The point is not the exact number, it is that *exposed assumptions can be
checked* — and the final figure is an order of magnitude, not a false precision.

For a lab or engineering estimate: measure one unit (one run, one file, one call), multiply,
then check the arithmetic from a tool. Label the result "rough" and give the range.

---

## 6. Updating beliefs

Bayes' rule in one line:

    posterior odds = prior odds × likelihood ratio

- **Prior** — what you believed before (the base rate).
- **Likelihood ratio** — how much more likely this evidence would be if H is true than if it
  is false. Evidence that is equally likely under both hypotheses has a ratio of 1: ignore
  it. Evidence 10× more likely under H is a strong push.
- Write the odds down when the call is close; it forces the two questions: what was my
  prior, and is this evidence actually diagnostic?
- **Balance**: over-reacting to every headline and under-reacting to slow evidence are both
  errors. Tetlock: belief updating is to forecasting as brushing and flossing is to dental
  hygiene — boring, routine, pays over time.
- Ask of any evidence: could I have seen this if the other hypothesis were true? If yes, it
  is weak evidence.

---

## 7. Confidence intervals and overprecision

The practical test: give an 80% interval for a quantity — "there is an 80% chance the truth
is between A and B." If you are honest, 8 of 10 such intervals should contain the truth.
Most people make them far too narrow.

- Widen the interval until you would be genuinely surprised if the truth fell outside it.
- Say both the point and the range; the range is part of the answer.
- A useful phrase: "roughly X, anywhere from A to B".

---

## 8. Pre-mortem and decision quality

**Pre-mortem** (Klein): "It is a year from now and this decision failed completely. Write the
history of the failure." Generating reasons for a hypothetical past failure (prospective
hindsight) finds more risks than asking "what could go wrong?". Then: for each cause, add a
mitigation or a check.

**Decision quality checklist**:

- **Frame** — is this the right question? Right time horizon?
- **Options** — at least three, including do nothing and a cheap test.
- **Information** — what is missing? What would it cost to find out? What is its value?
- **Values** — what matters, how much, which tradeoffs are acceptable?
- **Reasoning** — evidence, base rates, uncertainty, disconfirming case.
- **Commitment** — decide, act, record the decision and its reasons, schedule a review.

Quick decision tools:

- **Expected value** — sum over outcomes of probability × value. Use ranges; note the
  distribution, not just the mean.
- **Worst case / downside** — what is the worst realistic outcome? Can we survive it?
- **Reversibility** — one-way doors deserve slowness and options; two-way doors deserve a
  quick trial.
- **Value of information** — what would I do differently if I knew X? If nothing, X is not
  worth finding out.
- **Sensitivity** — which assumption, if wrong, flips the decision? Check that one.
- **Asymmetry** — cheap to try, expensive to be wrong → try; expensive to try, expensive to
  be wrong → slow down.
- **Second order** — "and then what?" for each option.

---

## 9. A worked forecast

Question: "Will variant B beat baseline A on the eval this week?"

1. Resolved question: variant B scores above A on the fixed eval by Sunday midnight.
2. Base rate: earlier variants beat the baseline maybe 1 in 5 → prior ~20%.
3. Decompose: (a) the change is a real improvement (maybe 30%) × (b) the eval detects it
   at the planned sample size (maybe 60%) × (c) no regression on the guardrail cases
   (maybe 70%) ≈ 13%.
4. Inside view: this change targets a known weak spot with 10 repeats planned → adjust up
   to ~25%.
5. State: "25%, medium confidence. Would go to 50% if the first 3 repeats favor B;
   would drop to 5% if a guardrail case breaks."
6. Record, resolve, post-mortem.

---

## 10. Keeping score without self-deception

- Record the forecast **before** the outcome; the prediction ledger or a dated note.
- Make it checkable: a date, a source, a definition of the event.
- Resolve every due prediction with evidence (not memory).
- Post-mortem: separate bad luck from bad process. A good process can lose; a bad process can
  win. The Brier score over many forecasts is the signal.
