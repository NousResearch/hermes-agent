# Question Bank and Checklists

Questions do the work. Pick the few that fit the situation; do not run the whole list.

---

## 1. The 30-second claim check (most turns)

1. **Is this stated fact or inference?** Who observed it? Or am I concluding it?
2. **Source or read-back?** Did I see it, or remember it?
3. **Base rate?** How often is something like this true?
4. **What would change my mind?**
5. **Confidence?** A number or a calibrated word.

---

## 2. Evaluating a claim (fact, number, quote, result)

1. What exactly is the claim, in one sentence?
2. What kind of claim is it: fact, prediction, value, causal, definitional?
3. What is the source? Primary or second-hand? Does it exist and say this?
4. What is the date of the evidence? Has it been superseded?
5. What is the evidence *for*? Sample size, method, selection, incentives?
6. What is the evidence *against*? Did I look for it, or only for support?
7. What is the base rate / reference class?
8. What else could explain the same observation? (alternative hypotheses)
9. What assumption does the claim rest on? If it fails, does the claim fail?
10. What would I expect to see if the claim were false? Is it there or absent?
11. What would change my mind?
12. How confident am I, and why not more / less?

---

## 3. Research and paper claims

Load `grounded-citations` for sourcing detail. The critical-thinking subset:

- What is the **claim** (not the topic): the one sentence the paper adds?
- What is the **baseline**, and is it a fair one? Same budget? same data? same compute?
- What is the **metric**, and is the difference bigger than the noise? Seeds? Error bars?
- What **split / sample / population** does it hold for? Does it generalise?
- What does the **ablation** show — which part causes the gain?
- Are there **competing explanations**: more compute, more data, cherry-picked seeds, leak,
  tuned baseline, test-set contamination?
- What do the **limitations** say that the abstract does not?
- Is the result **replicated** by anyone else?
- What would **falsify** it? What would the authors need to show for you to believe it?
- What does the **number** mean in its units (absolute vs relative, per-cent vs per-point)?
- Who **funded** it / what does the venue reward?
- What is the **prior** for this kind of result being true (effect sizes in this field)?

---

## 4. Decision checklist

1. What decision are we actually making, and by when?
2. What are the options? (at least three, including do nothing and a cheap test)
3. What matters — criteria and weights?
4. What do we know? What is missing? What would it cost to learn?
5. What is the expected value of each option? Worst case? Reversible?
6. What is the base rate of success for this kind of plan?
7. Pre-mortem: it failed — why?
8. What would make the decision easy (a quick check, a threshold)?
9. What is the second-order effect ("and then what?")?
10. What would make us reverse it later?

---

## 5. Disagreement checklist

1. What is the other person's **strongest** case, in my words? Would they accept it?
2. What exactly do we disagree about — fact, prediction, value, or priorities?
3. What **do** we agree on?
4. What would each of us need to see to change our mind?
5. What is a **crux** we both disagree about and could check?
6. Am I answering their **central point** (DH5–6), or a side issue?
7. Am I using a different standard for them than for me?
8. "What do you see that I don't?"

---

## 6. Assumption and alternative questions

- What is being taken for granted here?
- Which assumption, if false, breaks the conclusion?
- What else could produce this same observation? Name two.
- What would a smart person who disagrees say?
- What does the opposite conclusion require to be true?
- If the data were reversed, would I still read them the same way?
- What is the "most likely wrong" part of this?

---

## 7. Pre-mortem questions

- It is a year from now and this failed. What went wrong?
- Which of those causes is most likely? Most damaging?
- What early sign would we see for each?
- What one cheap action reduces the top risk?
- What failure would we only notice too late?
- What would we wish we had checked first?

---

## 8. Calibration questions

- What probability, as a number?
- What would make it 10 points higher / lower?
- What would I expect to see under the hypothesis and under its negation?
- What is my 80% interval?
- If I had to bet my own money, at what odds would I take it?
- What did I say last time in a similar case, and how did it turn out?

---

## 9. Paul–Elder standard questions (for my own reasoning)

| Standard | Questions |
|---|---|
| Clarity | Could I elaborate? Give an example? Illustrate? Restate in other words? |
| Accuracy | How could we check? How would we find out if it is true? Where did the number come from? |
| Precision | More specific? More detail? More exact? In what units? |
| Relevance | How does this bear on the question? Does it change the answer? |
| Depth | What makes this hard? What complexities am I ignoring? What are the key factors? |
| Breadth | Another perspective? Another way to look at it? What would someone else say? |
| Logic | Does it follow? Does it contradict something else I said? What is the unstated premise? |
| Significance | Is this the most important part? The central point? Which facts matter most? |
| Fairness | Do I have a vested interest? Am I representing the other side as its defender would? |

---

## 10. Agent self-audit (before the final answer)

- Did you verify every claim about files, runs, numbers, dates with a tool this turn?
- Are you agreeing only because the user asked in a leading way?
- Did you state confidence and what would change it?
- Did you hide a doubt in a smooth sentence? ("should work" → did it run?)
- Did you check the date / version / unit before quoting a number?
- Did you invent any source, quote, path, or figure? (must be no)
- Is the length and depth of the reasoning matched to the stakes?

---

## 11. Templates

### What would change my mind

```
Claim: <one sentence>
Confidence: <n>%  (evidence quality: high / medium / low)
Would change my mind toward yes if: <specific observation>
Would change my mind toward no if: <specific observation>
Cheapest check now: <action>
```

### Steelman

```
The strongest case for <position> is:
1. <best evidence>
2. <best moral/value reason>
3. <best explanation of why the critics are wrong>
A defender would accept this version: yes/no
My best answer to it: <one paragraph>
```

### Double crux

```
I think A: <statement>  (confidence n%)
They think not-A: <their strongest version>
We agree on: <shared facts/values>
Crux B (we disagree and could both change): <checkable statement>
How we could check B: <test, source, measurement>
```
