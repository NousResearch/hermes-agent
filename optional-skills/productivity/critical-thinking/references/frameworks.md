# Frameworks and Methods

The main schools and procedures a critical thinker draws on. Use the ones that fit the job;
none of them is a ritual to be performed whole.

---

## 1. Paul–Elder Framework (Foundation for Critical Thinking)

Richard Paul & Linda Elder define critical thinking as *the art of analyzing and evaluating
thinking with a view to improving it*. The framework has three layers: the **elements** of
thought, the **standards** applied to them, and the **traits** of a fair-minded thinker.

### Elements of thought (the parts of any reasoning)

| Element | Question to ask |
|---|---|
| Purpose | What am I trying to accomplish? Is the goal clear and realistic? |
| Question at issue | What exactly is the question? Can it be stated several ways? Broken into sub-questions? |
| Information | What data, facts, observations do I have? Are they accurate, sufficient, relevant? |
| Inferences / interpretations | What am I concluding from the data? Does it follow? What else could it mean? |
| Concepts | What definitions, theories, models am I using? Are they used consistently? |
| Assumptions | What am I taking for granted? Are those presuppositions justified? |
| Implications / consequences | What follows if this is true? What are the negative and positive consequences? |
| Point of view | Whose perspective is this? What would another perspective see? |

### Universal intellectual standards

| Standard | Question |
|---|---|
| Clarity | Could you elaborate? Give an example? Illustrate what you mean? |
| Accuracy | How could we check that? How could we find out if it is true? |
| Precision | Could you be more specific? More details? More exact? |
| Relevance | How does that relate to the problem? How does it bear on the question? |
| Depth | What factors make this difficult? What complexities are being ignored? |
| Breadth | Do we need another point of view? Another way to look at it? |
| Logic | Does all this make sense together? Does it follow from the evidence? |
| Significance | Is this the most important problem? The central idea? Which facts matter most? |
| Fairness | Do I have a vested interest? Am I representing the other view fairly? |

### Intellectual traits (dispositions of a disciplined thinker)

Intellectual humility · courage · empathy · autonomy · integrity · perseverance ·
confidence in reason · fair-mindedness.

### Three kinds of questions

- **Questions of fact** — one correct answer, checkable (e.g. runtime, exit code, p-value).
- **Questions of preference** — subjective, no single right answer (taste, priorities).
- **Questions of judgment** — multiple reasonable positions, requiring evidence and reasoning
  (e.g. "is this design worth the complexity?").

Ask which kind is being asked before arguing. Treating a judgment question as a fact question,
or a fact question as opinion, is a common failure.

### Checklist for reasoning (Paul–Elder condensed)

1. Is the purpose clear and significant?
2. Is the question clear and well-specified?
3. Is the information accurate, relevant, and sufficient? Any data missing?
4. Are the inferences consistent with the data? Are assumptions identified and justified?
5. Are the concepts used precisely and consistently?
6. Does the reasoning lead somewhere — are implications traced?
7. Is the point of view acknowledged? Is the reasoning fair-minded?

---

## 2. Toulmin Model of Argument

Stephen Toulmin's structure, useful for exposing hidden links:

- **Claim** — the conclusion being asserted.
- **Grounds (data)** — the facts the claim rests on.
- **Warrant** — the usually unstated rule that links the grounds to the claim.
- **Backing** — support for the warrant.
- **Qualifier** — how likely / under what conditions the claim holds ("probably", "in most cases").
- **Rebuttal** — conditions under which the claim would not hold.

Example: "This change will speed up the loop (claim) because the profile shows 40% of time in
serialization (grounds); *reducing serialization time speeds the loop proportionally* (warrant,
usually unstated); profiling was done on the same hardware (backing); *probably* (qualifier);
unless the bottleneck moves elsewhere (rebuttal)."

When an argument smells wrong, the warrant is often what is doing the hiding.

---

## 3. Socratic Questioning — Six Types

1. **Clarification** — "What do you mean by…?", "Could you give an example?", "How does this
   relate to what we were saying?"
2. **Probing assumptions** — "What are you assuming here?", "Is that always the case?",
   "What would happen if that were false?"
3. **Probing reasons and evidence** — "What supports that?", "How do you know?", "What would
   count against it?", "Is there a source?"
4. **Viewpoints and perspectives** — "How would someone who disagrees say it?", "What is the
   strongest counterargument?", "What alternative explanations exist?"
5. **Implications and consequences** — "What follows if you are right?", "Then what?",
   "What are the second-order effects?", "What is the worst case?"
6. **Questions about the question** — "Why is this the question?", "What are we really trying
   to find out?", "What would an answer change?"

Useful when the other person is thinking out loud; useful on your own reasoning too.

---

## 4. Argument Mapping

An argument map makes the structure visible: boxes for claims/premises, arrows for support or
objection. Procedure:

1. Write the **main claim** at the top.
2. List the **reasons** (premises) given for it, and connect them.
3. Add **objections** to each premise and to the links.
4. Make hidden premises explicit.
5. Find the **weakest link**: the premise with least support or the link most open to doubt.
6. Decide what would strengthen or refute that link.

Evidence: argument-mapping practice produced some of the largest gains in critical-thinking
instruction studies — Twardy (2004) reports ~0.72–0.8 SD on the CCTST versus ~0.3 SD typical
of other instruction; van Gelder et al. (2004) ~0.8 SD with extensive Reason!Able practice; a
2012 e-learning study using the Halpern test found overall d ≈ 0.60. (See
`evidence-and-sources.md`.)

---

## 5. Structured Analytic Techniques (Intelligence Analysis)

From Richards J. Heuer Jr. and the CIA tradition (Heuer, *Psychology of Intelligence
Analysis*; Heuer & Pherson, *Structured Analytic Techniques*). These are for claims where
being wrong is costly and evidence is incomplete.

### Analysis of Competing Hypotheses (ACH)

1. **Hypotheses** — list *all* plausible hypotheses (ideally brainstormed independently).
   Include a "none of the above" / "something else entirely" option.
2. **Evidence** — list the evidence and arguments for and against each hypothesis.
3. **Diagnostics** — build a matrix evidence × hypotheses. Work **across** the matrix, one
   piece of evidence at a time, asking how it bears on every hypothesis. Look for evidence
   that *discriminates*: it is consistent with few hypotheses.
4. **Refinement** — identify gaps, collect evidence that would refute the surviving
   hypotheses; re-score.
5. **Conclusion** — the leading hypothesis is the one with the least contrary evidence (not
   the one with the most supporting evidence), plus the list of what would change it.

Key idea: disconfirm rather than confirm; most evidence is consistent with several
hypotheses and therefore worthless for discrimination.

### Other structured techniques

- **Key Assumptions Check** — write the assumptions the analysis depends on; mark each as
  well-supported / reasonable / needs checking; ask what changes if it is false.
- **Quality of Information Check** — source reliability and information validity; what is
  the source, how does it know, when was it, could it be fabricated or skewed?
- **Indicators / signposts** — what would we expect to see over time if hypothesis H is true
  versus false? Specify observable predictors in advance.
- **Devil's advocacy / red team / Team A–Team B** — assign a person or subagent to build
  the best case against the leading view.
- **What-if analysis** — low-probability, high-impact events: what would we do?
- **Pre-mortem** — assume the project has failed; write the reasons (Klein, 2007).
- **Outside view / reference class** — how often do things of this sort happen in situations
  of this sort?

---

## 6. SIFT — Evaluating Sources Online

Mike Caulfield's method (2019):

1. **Stop** — before reading or sharing, ask whether you know the source and the claim.
   Also stop when a rabbit hole is eating your purpose.
2. **Investigate the source** — who is it: expertise, agenda, track record? (Do this laterally:
   search what others say about the source, not only its own About page.)
3. **Find better coverage** — look for the best source on the claim, or the expert consensus;
   ignore the source that reached you if a better one exists.
4. **Trace claims, quotes, and media to the original context** — click through to the
   primary source; check the quote is not clipped; check the image is not recycled.

### Source hierarchy for claims

1. **Primary** — the data, the code, the document, the paper, the tool output, the person.
2. **Systematic reviews / standard references / official statistics.**
3. **Reputable reporting** that names its sources.
4. **Expert commentary** (named, accountable).
5. **Anonymous, promotional, social, or aggregator content.**

Questions for any source: what is the date? does it link the primary source? is the claim in
its headline actually in the body? who funded it? what would the source lose if wrong?

---

## 7. Superforecasting — Tetlock's Ten Commandments

From *Superforecasting* (Tetlock & Gardner, 2015), based on the Good Judgment Project:

1. **Triage** — spend effort where it can pay: not clocklike questions (rules of thumb
   suffice) and not cloudlike ones (even models cannot beat a chimp).
2. **Break problems into tractable sub-problems** — Fermi estimation; expose assumptions.
3. **Balance inside and outside views** — find the reference class; ask "how often do things
   of this sort happen in situations of this sort?"
4. **Balance under- and over-reacting to evidence** — update routinely, in small steps.
5. **Look for clashing causal forces** — for every policy there is a counterargument worth
   stating; list signs that would move you toward the other side.
6. **Distinguish as many degrees of doubt as the problem permits** — 60/40 vs 40/60 matters;
   translate hunches into numbers.
7. **Balance under- and overconfidence** — decisive stands without blowhard certainty;
   calibration and resolution both matter.
8. **Look for errors behind mistakes — without hindsight bias** — post-mortem failures *and*
   successes (a lucky success does not prove the reasoning).
9. **Bring out the best in others** — perspective-taking, precision questioning, constructive
   confrontation.
10. **Master the error-balancing bicycle** — it is learned by doing with feedback.

Additional GJP findings: short training (~1 hour) improved accuracy ~10% for a year;
deliberation time, updating more, teams, cognitive reflection, and actively open-minded
thinking all helped; superforecasters maintained status year to year (~70%).

---

## 8. Disagreement Tools

### Graham's hierarchy of disagreement (Paul Graham, 2008)

- **DH0** — Name-calling.
- **DH1** — Ad hominem.
- **DH2** — Responding to tone.
- **DH3** — Contradiction (stating the opposite with no evidence).
- **DH4** — Counterargument (contradiction + reasoning/evidence, possibly aimed slightly off).
- **DH5** — Refutation (quote the claim, explain why it is mistaken).
- **DH6** — Refuting the central point.

Use: aim at DH5–DH6; a DH2-or-lower response is always unconvincing. Quote before refuting.

### Steelman

Write the strongest possible version of the position you oppose — strong enough that its
defender would say "yes, that is my view." Only then criticize. If you cannot state the
other side to its defender's satisfaction, you have not understood it.

### Double crux (CFAR)

When two people disagree about A:

1. Find the disagreement; state both views / confidences.
2. Operationalize it: define terms; use concrete test cases and actions, not abstractions.
3. Seek **double cruxes**: a statement B that both disagree about and that could change both
   minds — "if B were false, would you drop A?" "If B were true, would you drop not-A?"
4. Resonate: inhabit both sides; check it is the real crux and not a side issue.
5. Repeat until you reach something checkable (a fact, a measurement, an experiment).

The victory condition is a shared model: agreement on the if-then statements, even if the
conclusion is still unsettled.

### Scout vs soldier mindset (Julia Galef)

- **Soldier** — motivated reasoning: defends, attacks, treats being wrong as defeat.
- **Scout** — wants an accurate map: gathers evidence to locate the truth, is willing to
  update, treats changing one's mind as a success.

Questions: "What do you see that I don't?" "Do I want to be right, or to see clearly?"

---

## 9. Halpern's Five Dimensions (a coverage map)

Diane Halpern's critical-thinking skills (basis of the HCTA test):

1. **Verbal reasoning** — comprehending and defending arguments in words.
2. **Argument analysis** — identifying premises, conclusions, hidden assumptions, structure.
3. **Thinking as hypothesis testing** — generating alternatives, designing tests, seeking
   disconfirming evidence.
4. **Likelihood and uncertainty** — base rates, probabilities, calibration.
5. **Decision making and problem solving** — alternatives, criteria, tradeoffs, evaluation.

Use as a checklist of what a "critical thinking" pass should cover when the question is large.

---

## 10. Decision Quality (Howard-style)

A good decision is judged by its process, not its outcome:

- **Frame** — the right problem, the right question, the right time horizon.
- **Options** — generate several, including "do nothing" and the unexpected.
- **Information** — what we know; what we could know cheaply; value of information.
- **Values / tradeoffs** — what matters, how much; make tradeoffs explicit.
- **Reasoning** — logic, evidence, uncertainty, base rates.
- **Commitment** — decide, act, and plan the follow-up.

Quick tools: expected value (probability × value), worst-case / maximax, sensitivity (which
assumption changes the answer?), reversible vs irreversible (two-way doors decide fast,
one-way doors slow), and pre-mortem. See `calibration-and-forecasting.md`.
