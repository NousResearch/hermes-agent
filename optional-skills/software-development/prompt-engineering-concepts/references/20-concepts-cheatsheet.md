# Prompt Engineering Concepts — cheatsheet summary

An **original, paraphrased summary** of the prompting-technique landscape,
written in our own words (it is not a transcription of any single source).
It pairs with the selection table in `../SKILL.md`, which is the operational
version: each technique is listed with a one-line idea and the selection cue
that matters. Techniques 1–20 below mirror the widely-taught canonical list
(e.g. the compact cheatsheets from Akhil Meesala / Learn·Build·Grow and the
OpenAI prompting guides — see Sources).

---

1. **Zero-Shot Prompting** — get a result without examples.
   *Cue:* common, unambiguous tasks; clear one-sentence instructions.

2. **Few-Shot Prompting** — show examples for a better result.
   *Cue:* the target format or judgment is easier to show than describe; 1–5
   pairs that match the requested shape exactly.

3. **Chain-of-Thought** — ask for step-by-step reasoning.
   *Cue:* math, logic, planning, multi-step reasoning; break the problem down.

4. **Role Prompting** — assign a role for better tone.
   *Cue:* persona or domain expertise matters; opens with the role.

5. **Instruction Prompting** — give clear, specific instructions.
   *Cue:* output is vague because the ask is vague; state requirements explicitly.

6. **Output Formatting** — request structured output.
   *Cue:* output is parsed or must be consistent; declare shape and give an example.

7. **Temperature Control** — control randomness.
   *Cue:* consistency vs. creativity; not a prompt fix on its own.

8. **Prompt Chaining** — break the task into stages.
   *Cue:* distinct phases with different goals; define each stage's output shape.

9. **Self-Consistency** — sample many, majority-vote.
   *Cue:* one sample is unreliable on reasoning tasks.

10. **Retrieval-Augmented Generation (RAG)** — ground on external documents.
    *Cue:* the answer must come from specific sources.

11. **Prompt Templates** — reuse a proven scaffold.
    *Cue:* the same shape is reused across inputs; only the variable parts change.

12. **Guardrails** — constrain output for safety and alignment.
    *Cue:* user-facing untrusted input, or side effects; rules go before the task.

13. **Dynamic Prompting** — adapt to the audience.
    *Cue:* one prompt must serve beginner/expert/pro, or changing context.

14. **ReAct Prompting** — reason, then act, observing in a loop.
    *Cue:* real tasks that need tools or environment feedback.

15. **Tree-of-Thought** — explore several reasoning paths.
    *Cue:* many plausible paths; one-shot reasoning stalls.

16. **Prompt Compression** — cut tokens.
    *Cue:* long context, repeated calls, token bills.

17. **Multi-Modal Prompts** — combine text and image/audio.
    *Cue:* the answer depends on an image or diagram.

18. **JSON Mode** — force reliable JSON.
    *Cue:* output feeds code; validates shape and types afterward.

19. **Prompt Evaluation** — measure whether a change helped.
    *Cue:* you cannot tell if an edit improved output.

20. **Prompt Optimization** — iterate toward the best result.
    *Cue:* it works but is not good enough; change one variable at a time.

---

## Sources

- Akhil Meesala, *A Compact Cheatsheet with Ideas, Use Cases and
  Visualizations* (Learn · Build · Grow) — structure of the 20-item list.
- OpenAI, *Prompt engineering* guide — canonical technique definitions.

This file is an original summary for reference; it does not reproduce source
text verbatim.