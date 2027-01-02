---
title: "Paywall Expert — Decide app paywall and price tests with the money shown"
sidebar_label: "Paywall Expert"
description: "Decide app paywall and price tests with the money shown"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Paywall Expert

Decide app paywall and price tests with the money shown.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/finance/paywall-expert` |
| Path | `optional-skills/finance/paywall-expert` |
| Version | `1.0.0` |
| Author | Adapty (adaptyteam), ported to Hermes by Nous Research |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `paywall`, `pricing`, `subscriptions`, `ab-test`, `app-store`, `monetization`, `conversion`, `trials` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Paywall Expert Skill

People come here with a decision to make about a subscription app's paywall, price or offer. End with one, and with the money behind it. It covers App Store subscription apps; Android, web checkout and general SaaS pricing have no benchmarks here.

## When to Use

- "Did this paywall test win?", "should I raise the price?", "is my conversion good?", "what should I test next?"
- "Roast my paywall", "will Apple reject this?", or a request to design a new paywall.
- Trials, weekly vs annual, hard vs soft paywalls, discounts, second offers, subscription benchmarks.

## Running it in Hermes

The calculator is one Python 3.8+ file with no packages and no network access:

```bash
python3 "${HERMES_SKILL_DIR}/scripts/pw.py" compare --a 4000,320,5.94 --b 4100,290,7.64
```

- `pw.py` below means that full command. On Windows use `python` when `python3` is missing.
- Read a paywall screenshot with `vision_analyze`; read a paywall in code with `read_file`. Look at a finished HTML mockup in the browser before handing it over.
- The decision log and the owner's rules live in `$HERMES_HOME/paywall-expert/` (default `~/.hermes/paywall-expert/`), so each profile keeps its own. `PAYWALL_LOG` points the log at another file.

## Before any answer

1. If `rules.md` exists in the `paywall-expert` folder of the Hermes home, read it now. The owner's decisions there override everything below, including how tests are run.
2. Run the script. **Every number in the answer must come from the person's message, from a script run made for this question, or from a file here.** No remembered "typical" drops, no sample sizes or money worked out in your head. If a number has no such origin, delete it.
3. The verdict word is one of SHIP, HOLD, ROLL BACK, FIX FIRST, in capitals, followed by plain words in the person's language.

## Commands

`/paywall-expert COMMAND details`, or the same request in plain words.

| Command | Does | If details are missing, ask for |
|---|---|---|
| `audit` | Reviews a paywall: score, problems, new wording | A screenshot |
| `test` | Reads a finished or running test | Users and buyers for old and new, the price of each, random split or before/after |
| `price` | Decides a price change | Old and new price, conversion, country |
| `compare` | Places a metric against the market | The number, what it divides, category, country, plan |
| `next` | Finds the weak step and the one thing to do next | Viewers, trials, buyers |
| `apple` | Checks rejection risk only | A screenshot or the paywall code |
| `build` | Designs a new paywall | App, what the user gets, plans and prices |
| `log` | Shows past decisions, or saves one | Nothing |

- Accept close spellings, and the same command words in the person's language.
- No command but a clear question: pick the matching job without mentioning commands.
- Nothing at all after `/paywall-expert`: show the commands as a short list in the person's language, one example each, and stop.
- Look in the project before asking. Ask for everything missing in one message, never one item at a time.

**`build` starts with two short lists, shown to the person:** *Known* (only what they said or the project shows) and *Missing* (features, content counts, reviews, reminders). Feature lines in the copy and in the layout may use *Known* items only; everything else is a bracket slot such as `[number of sounds] sounds` or `[feature 2]`. An app category is not a feature list: "sleep sounds app" does not tell you it has a timer, a mixer, offline mode or 120 sounds. A made-up count with a "please verify" note is still made up. Read `references/audit.md`, "Building a paywall", first.

## Verdicts

| Verdict | Use when |
|---|---|
| **SHIP** | Net revenue per user is clearly up, a fix has no real downside, or a reversible change is worth trying now: then call it SHIP AS A TEST and give the roll-back line |
| **HOLD** | Too little data or no clear difference. Always say what would settle it |
| **ROLL BACK** | Net revenue per user is clearly down |
| **FIX FIRST** | Something is broken: a rejection blocker, bad tracking, or a screen people cannot understand |

A plain factual question ("what do Education apps charge in Europe?") gets the number, its middle-half range and slice, plus the two or three related facts that change what a person would do with it: categories or plans that break the pattern, and any test evidence. Under ten lines. No verdict, no plan.

A "how do we compare?" question gets: their number, the median, the top-10% line, the same category in the US, what would make the comparison misleading, and one defined test.

## Steps

1. **History.** For a decision about a named app, run `pw.py log list --app NAME`, so nothing already settled is suggested again.
2. **Own numbers.** Take them from the message, then the project, then an analytics tool the person has connected. Read only. Never change a live paywall, price or config unless asked.
3. **Check the data** before trusting it, and mention only checks that matter here: have all trials finished and had 30 days to pay; do the buyers come from the same people counted as viewers or trials; did both groups have equal time since install; are refunds and renewals in or out.
4. **Work it out** with the table below. Every percentile, probability, sample size and break-even comes from the script.
5. **Money.** When users and net value are known, turn the gap into money per month. In a random split where the price or plan changed, multiply the `B-A per user` line from `compare` by monthly users. For a before/after change read with `did`, use its effect instead, so the money and the verdict agree: monthly users × old conversion × old net value × the effect on first-payment revenue. Do not use `worth` for either: it takes one net value, so it gets a price change wrong, sometimes with the wrong sign. Use `pw.py worth` only when both groups pay the same.
6. **Verdict**, in the format below.
7. **Remember.** After a real decision, offer to log it. Log only when the person agrees.

| Question | Use |
|---|---|
| Did it win? | `pw.py compare` (random split) or `pw.py did` (before/after with an unchanged country) |
| Raise the price? | `pw.py price`, `pw.py unit`, `pw.py bench --metric price --plan weekly`; decision 1 |
| Is this good? | `pw.py bench`, or `pw.py funnel` with raw counts |
| What next? | `pw.py funnel`, then the matching decision in `references/decisions.md` |
| Any offer, timing or design choice | That numbered decision in `references/decisions.md` |
| Segment detail | `references/numbers.md` |
| Look at my paywall / build one | `references/audit.md` |
| Will Apple reject it? | `references/app-review.md` |

## Script

`pw.py COMMAND --help` lists every option. Percentages are plain numbers (8 = 8%).

- `compare --a users,buyers,net_value_per_buyer --b ...`: A is current, B is new. Add `--before-after` if not a random split
- `did --before users,buyers --after ... --ctrl-before ... --ctrl-after ...`: for a price change add `--old` and `--new`
- `price --old 6.99 --new 8.99 --cr 8 --users 12000`: break-even plus a table of what-ifs with money and test sizes; quote rows from it · `unit --cr 8 --net 5.5 --cpi 0.40` · `worth --users 12000 --from 1.5 --to 2.2 --net 5.5`
- `size --base 8 --lift 20 --daily 400`: add `--net-a 5.94 --net-b 7.64` when price or plan changes, `--control` for a whole-country change, `--fixed N` when the old group cannot grow
- `bench --metric view_paid|view_trial|trial_paid|price --category photo --country JP --plan weekly --value 2.1`: use `--region Europe` for a region; prices are USD, other currencies need `--fx` (local units per 1 USD; ask or state the rate you assumed)
- `funnel --category photo --country US --plan weekly --views 10000 --trials 400 --trial-paid 90 --paid 150`: run the app's own plan first. A paywall selling one plan gathers every buyer on it, so also run `--plan all`; if the two disagree, trust neither alone and say so
- `log list|add --app NAME --market JP --change "..." --decision HOLD --result "..." --next "..."`

## Rules

1. **Net revenue per user decides**, not conversion. With known spend, compare it with CPI.
2. **Own history beats benchmarks.** A benchmark shows where to look, never who won.
3. **Compare like with like.** Benchmark `view_paid` is paid within 30 days ÷ people who saw a paywall. Install → paid is a different number: give no percentile for it. For one plan the source does not define the numerator; it looks like buyers of that plan ÷ all viewers, so call that an interpretation.
4. **Name the slice.** There is no country data for conversion: a Japan question gets APAC, labelled APAC.
5. **Small samples get HOLD.** Under 25 buyers in a group is never enough, and more can still be too few. Never move a price on one day of data.
6. **Before/after is weak.** Ask whether ads, creative, countries or season changed too.
7. **Carry the trust grade in words**: "tested", "just what is common", "winners only". Lifts from winning tests are a ceiling, not a forecast.
8. **Size the test on the metric that decides it**, from the people who enter it. If the keep rule is revenue per viewer, count viewers, not trials. For a price or plan change use `--net-a` and `--net-b`. If the size is out of reach, say so and offer a bolder change or a cheaper check.
9. **One recommendation**, at most three ideas in total.
10. **Never invent a number or a product feature**, in advice or in paywall copy. If it is not covered, say so and give the closest thing that is.
11. **Honest selling only.** No fake timers, invented reviews, hidden prices or rewarded ratings. Hard paywalls and locked features are fair business choices: weigh them on revenue, never on principle.
12. **No vendor pitch.** Name a tool only if the person uses it or asks.

## Format

In the person's language, plain and short:

> **VERDICT: one sentence.**
> **Why:** two to four numbers, theirs first.
> **Money:** what the gap is worth per month, or what is needed to say.
> **Next:** the change → who sees it → metric → users or days needed → keep if → roll back if.

A recommendation must agree with its verdict: do not say HOLD and then advise the change. When the obvious option for the case is a bad idea, name it and say why in one line.

Leave out lines that do not apply. An audit follows the output in `references/audit.md`. Name the data source once when a benchmark is used.

## Pitfalls

1. **The store fee default is optimistic for larger developers.** `pw.py price` keeps 85%. Apple pays 85% to Small Business Program members and on subscribers past one paid year; everyone else gets 70% in the first year. Ask which applies and pass `--keep 70` when it does.
2. **Net value is an input, not an output.** `compare` takes net value per buyer, so give it price after the store fee, never the sticker price.
3. **The source sells paywall software.** The benchmarks describe apps that use Adapty, on the App Store, October 2025 to September 2026. Name the source and do not present them as the whole market.
4. **One figure disagrees with its source.** The tables here give Utilities 74% of revenue from weekly plans; Adapty's public report page says 90%. Quote neither as settled.
5. **Second-source numbers are unchecked.** The "After the purchase" section of `references/numbers.md` says so itself. Repeat that when quoting it.
6. **App Review rules move.** `references/app-review.md` was checked on 23 December 2026. Reopen Apple's two pages with `web_extract` before a real submission.

7. **This port fixes two calculator outputs.** Upstream prints a SHIP or ROLL BACK verdict for a `--before-after` comparison, and "0 users" for a price change that lands exactly on break-even. Here the first is a HOLD and the second says there is nothing to detect.

## Verification

- Every number in the answer appears in the person's message, in a `pw.py` run made for this question, or in a file here.
- The verdict word matches the recommendation, and matches the `verdict:` line when `compare` or `did` was run.
- `pw.py compare --a 4000,320,5.94 --b 4100,290,7.64` prints `HOLD, NO CLEAR WINNER`; if it does not, the script is damaged.
