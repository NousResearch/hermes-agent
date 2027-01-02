---
title: "Critical Thinking — Use when judging a claim or decision"
sidebar_label: "Critical Thinking"
description: "Use when judging a claim or decision"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Critical Thinking

Use when judging a claim or decision. Test the reasoning.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/critical-thinking` |
| Path | `optional-skills/productivity/critical-thinking` |
| Version | `1.0.0` |
| Author | Clarisse (Hermes Agent) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `critical-thinking`, `reasoning`, `argument`, `calibration`, `bias`, `decisions`, `verification` |
| Related skills | [`grill-me`](../../optional/software-development/software-development-grill-me.md), [`grounded-citations`](../../bundled/research/research-grounded-citations.md), [`systematic-debugging`](../../bundled/software-development/software-development-systematic-debugging.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Critical Thinking

Critical thinking is the discipline of checking thinking with a view to improving it: make
the claim clear, find the evidence that would settle it, consider what else could be true,
say how confident you are and what would change your mind, then act or answer.
It is not skepticism-as-tone, not a list of fallacy names, and not a performance. A
well-evidenced claim should be accepted, plainly.

The general part is the procedure below. The specific part is domain knowledge: critical
thinking is domain-bound (Willingham) — the checks do not replace knowing the field, the
data, or the code.

## When to Use

- A claim, number, result, quote, or recommendation is about to be accepted (by you or the
  user).
- A plan or choice with real cost: time, compute, money, a relationship, a deadline.
- A disagreement, a review, an argument, or a reply to reviewers.
- A research finding or a paper claim that will be repeated or built on.
- Before agreeing with the user when the request carries an answer they want to hear.
- Whenever you notice you are unsure whether something is verified.

Not for: casual chat, taste, or a request for a fact already verified this turn. Do not
turn a conversation into a checklist. Match depth to stakes.

## The Core Loop

Six steps, in order. Stop as soon as the answer is settled — most claims need only steps 1–2
and a confidence.

1. **FRAME** — What is the exact claim or question, in one sentence? Is it a fact claim, a
   prediction, a value judgment, or a decision? What would count as an answer? Split compound
   claims. Operationalize terms: numbers and observable outcomes over adjectives.
2. **EVIDENCE** — What do we actually have: tool output, primary source, the user's word,
   memory? How good is the source? What is the base rate? What would count as evidence
   against it? Separate what was observed from what was inferred.
3. **ALTERNATIVES** — What else could be true? Name at least two hypotheses. Steelman the
   strongest opposing position. Consider the opposite of the conclusion.
4. **TEST** — What evidence would discriminate between them? What would change my mind?
   Can a tool check it cheaper than more argument (read the file, run the test, search the
   source, compute the number)?
5. **WEIGH** — How confident are we, as a number or a calibrated word? For a decision:
   expected value, worst case, reversibility, and the value of one more check.
6. **ANSWER & RECORD** — State the claim, confidence, and crux. For a checkable forecast,
   record it so it can be scored later.

## Fast Paths

Most turns use one of these, not the full loop.

- **30-second claim check:** (a) is this stated fact or inference? (b) source or read-back?
  (c) base rate? (d) what would change my mind? (e) confidence.
- **Before agreeing with the user (sycophancy check):** Would you say this if the user had
  said the opposite? What is the strongest reason it is wrong? If there is no reason beyond
  the asking, say so — do not just agree.
- **Before "done" / claiming success:** read-back from the tool: file contents, exit code,
  log line, test output, date and count from a tool — never from memory.
- **Before a recommendation or plan:** options including do-nothing; pre-mortem ("it is a
  year later and this failed — why?"); base rate of similar plans; reversible or not?
- **When disagreeing:** steelman the other view until its defender would accept it; find the
  crux (double crux); aim at the central point (DH5–DH6), not the margins.

## The Standards to Apply to Your Own Reasoning

Paul–Elder's universal intellectual standards: **clarity, accuracy, precision, relevance,
depth, breadth, logic, significance, fairness**. Ask of the current sentence: could you give
an example (clarity)? how could we check (accuracy)? how specific (precision)? does it bear
on the question (relevance)? is it superficial (depth)? another point of view (breadth)?
does it follow (logic)? is it the important factor (significance)? are we fair to the other
side (fairness)? The full question sets are in `references/questions.md`.

## Elements of Thought (checking an argument's structure)

All reasoning has: a **purpose**, a **question at issue**, **information**, **inferences**,
**concepts**, **assumptions**, **implications/consequences**, and a **point of view**.
An argument is only as good as its weakest link. Name the missing premise; a claim with no
warranted inference from evidence is an opinion wearing a fact's clothes.

## Bias and Fallacy Discipline

Fallacy names are labels for a flaw, not refutations: name the flaw, then answer the point.
The presence of a fallacy does not make the conclusion false (fallacy fallacy).

The full catalog — biases with tells and counter-moves, fallacies with forms and counters —
is `references/biases-and-fallacies.md`. The three questions that catch most of it:

1. What would make me change my mind? (if nothing could — that is a belief, not a conclusion)
2. What is the strongest version of the other side? (if you cannot state it — you have not
   understood the disagreement)
3. Would you apply the same standard to a claim you liked? (myside bias check)

## Calibration

Use numbers when probability matters. Calibrated words (ICD 203 style): almost no chance
01–05% · very unlikely 05–20% · unlikely 20–45% · roughly even 45–55% · likely 55–80% ·
very likely 80–95% · almost certain 95–99%.

Rules: give ranges for estimates (80% or 90% intervals), not point guesses; anchor on a
base rate before adjusting; update gradually with new evidence; score forecasts with the
Brier score; post-mortem misses and successes. Details: `references/calibration-and-forecasting.md`.

## Disagreement and Steelmanning

- **Scout mindset, not soldier** (Galef): the goal is the map, not the win.
- **Steelman** first: write the strongest version of the view you oppose, strong enough that
  its defender would accept it. Only then argue.
- **Double crux**: find a sub-claim B that both sides disagree about and that could change
  both minds; aim for a checkable statement ("if B were true, I would drop A").
- **Graham's hierarchy**: answer the central point with reasons and evidence (DH5–DH6); no
  ad hominem (DH0–1), tone-policing (DH2), bare contradiction (DH3), or off-target
  counterargument (DH4). Quote before refuting.
- Ask: "What do you see that I don't?"

## Agent-Specific Application (LLM failure modes)

- Language models are prone to sycophancy and to confident fluency. A plausible sentence is
  not evidence.
- Self-review without external feedback does not reliably fix reasoning errors (Huang et
  al. 2023); use tools — read back, compute, search — not just another think.
- Claims about your own work or status need a tool read-back this turn; otherwise label them
  **unverified**.
- Never invent numbers, citations, file paths, dates, or quotes. If you did not check it,
  say so plainly: "unverified", "I don't know", "not checked".
- State epistemic status: verified / inference / hunch / unverified, with confidence and
  what would change your mind.
- A number from a tool beats an argument from memory. Use the cheapest decisive check.

More, with worked patterns, in `references/agent-application.md`.

## Deep Methods (for hard claims and decisions)

- **Analysis of Competing Hypotheses (ACH)** — list all plausible hypotheses, matrix
  evidence × hypotheses, work across each evidence row, look for diagnostic evidence,
  try to disprove each hypothesis rather than confirm one, list gaps.
- **Key Assumptions Check** — list assumptions; mark justified / needs checking; if false,
  what follows?
- **Pre-mortem** — assume it failed; generate the reasons (prospective hindsight, Klein).
- **Argument mapping** — claims, premises, objections, hidden links; find the weakest link.
- **Reference class forecasting / outside view** — what happened to similar cases?
- **Consider the opposite / devil's advocate / red team** — write the best case against.
- **Fermi decomposition** — split into estimable sub-questions; check the arithmetic.
- **Explain-it test** — explain the mechanism as if teaching it; the gap is the illusion of
  explanatory depth (Rozenblit & Keil).
- **SIFT** for online claims — Stop; Investigate the source; Find better coverage; Trace
  claims/quotes/media to the original context.

Expanded in `references/frameworks.md`.

## Pitfalls

1. **Performing skepticism** — attacking everything or being contrarian to look sharp.
   Critical thinking also accepts the well-evidenced claim, plainly.
2. **Fallacy-mongering** — "that's an appeal to authority" is not an answer; relevant
   expertise is evidence. Name the flaw and then address the argument.
3. **Nitpicking** — pointing at a typo, a minor number, or a side remark instead of the
   central point (DH6).
4. **False balance** — not every question has two equally good sides.
5. **Motivated skepticism** — strict standards for the other side, lenient for one's own.
6. **Analysis paralysis** — beyond the value of information, more thinking does not pay.
7. **Domain blindness** — the general checks do not supply the facts; check the knowledge.
8. **Confusing confidence with probability** — "I'm 90% sure" must be calibrated, not loud.
9. **Outcome bias / hindsight** — a good process can get a bad result; post-mortem process,
   not just the result.
10. **Asking instead of looking** — if a tool or file can answer it, look it up first.
11. **Checklist theatre** — walking the steps without letting them change the answer.
12. **Cynicism** — "everyone has an agenda" is itself a thought-terminating cliché.

## Verification Checklist

- [ ] Claim stated in one sentence; terms clear
- [ ] Evidence: source, read-back or tool output, date; numbers taken from a tool
- [ ] At least one alternative considered, and why it was rejected
- [ ] The biggest assumption named
- [ ] Confidence stated, and what would change my mind
- [ ] No fabricated facts, numbers, quotes; "unverified" where not checked
- [ ] Sycophancy check run: the answer would be the same if the user had said the opposite
- [ ] Depth matched to stakes; no checklist theatre

## References (load by need)

- `references/frameworks.md` — Paul–Elder, Toulmin, Socratic questioning, argument mapping,
  ACH and other structured analytic techniques, SIFT, superforecasting, double crux,
  Graham's hierarchy, Halpern's five dimensions.
- `references/biases-and-fallacies.md` — the bias catalog (tell + counter-move) and the
  fallacy catalog (form + counter).
- `references/calibration-and-forecasting.md` — probability language, Brier score, base
  rates, Fermi, updating, pre-mortem, decision quality.
- `references/questions.md` — the question bank and checklists by situation.
- `references/agent-application.md` — how an agent uses this with tools; LLM-specific
  failure modes and worked patterns.
- `references/exercises.md` — drills that build the skill, and how to measure it.
- `references/evidence-and-sources.md` — what the research says, with sources and caveats.
- `references/worked-examples.md` — six short runs of the loop: a false premise, a paper
  claim, a decision, a disagreement, a status claim, a health headline.
- `templates/worksheet.md` — fill-in worksheet for a claim, a decision, or a disagreement.
