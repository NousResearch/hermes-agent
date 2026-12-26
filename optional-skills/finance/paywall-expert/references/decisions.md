# Decision guide

Open only the decision in front of you. Each has a **default** (what to do with no data of your own), the **evidence**, and **what flips it**. Segment tables: numbers.md.

Trust grades are this skill's own: **A** many A/B tests or same-app comparison · **B** large descriptive data: normal, not better · **C** correlation or winners only · **D** screenshot count.

## 1. Raise or lower the price?

**Default:** price by country from the category's middle range; test upward before downward when conversion is above median.
- Typical US price: $6.99 weekly, $9.99 monthly, $39.99 annual. Europe is highest ($8.06 / $11.55 / $40.88, VAT included); LATAM annual is $30.11. Health & Fitness is cheapest ($5.33 weekly, $29.99 annual). [B]
- Price tests raised LTV in 46% of cases and conversion in 28%: a coin flip on money. [A] Winning increases gave +15–25% ARPU. [C]
- **Flips it:** `pw.py price`. If conversion falls by more than the break-even, go back.

## 2. Weekly, monthly or annual?

**Default:** follow how long the need lasts. One-off or bursty need: weekly. Habit over months: annual.
- Revenue share: weekly 62%, annual 21%, monthly 12%. Utilities 74% weekly; Health & Fitness 62% annual. LATAM 76% weekly, Europe 50%. [B]
- Tests of plan duration raised LTV 59% of the time. [A]
- **Flips it:** net revenue per viewer over the same window, renewals included.

## 3. How many plans?

**Default:** one or two, or two plus lifetime when the need is one-time. Do not expect money from adding a third.
- Paywalls with two plan lengths convert 67% better [C], but in 1,022 A/B tests more products won only 53%, median +0.02 pp; 1 vs 2 won 52%, 2 vs 3 won 58%. [A] Believe the tests.
- Changing the number of plans in either direction raised LTV in 57% of tests. [A]

## 4. Which plan is pre-selected?

**Default:** the plan you most want sold; it does not seem to cost conversion.
- Annual is pre-selected on 43% of platform paywalls, weekly on 37% [B]; on top-100 screenshots annual is 67%. [D]
- 90% of buyers keep a pre-selected weekly, 46% a pre-selected annual. Partly built in: many weekly screens have no other plan. [B]
- Annual pre-selected with the trial on annual: +25–40% ARPU among winners. [C]

## 5. Trial or no trial?

**Default:** offer one when value takes time to show. Skip it when the person sees the result before paying and may need it once.
- Trial tests raised LTV 60% of the time, conversion 40%. [A]
- Length: about 3 days on weekly (20.9% → paid vs 14.3% for 4–7 days), about 7 on monthly (33.3 vs 29.6) and annual (21.3 vs 18.9). 79% of trials last 3 days or less. [B]
- 32% cancel within an hour, 44% within a day (Europe 55%). A cancel is not always a lost sale, but the first hour matters most. [B]
- Explaining how the trial works: +12–36% ARPU among winners. [C]

## 6. Close button: none, delayed, visible?

**Default:** no universal winner; decide by whether you sell trials or direct purchases.
- Same app, no close button vs visible: trial starts 4.7% vs 3.2% (+48%), direct purchases 0.50% vs 0.75% (−33%), ahead overall in 57% of apps. [A−, not always randomised]
- 90% of apps have an immediate close button somewhere, 22% a delayed one, 11% none. Delays: half are 3–5 s, 30% are 1–2 s, 13% are 6–10 s. [B] Delay gave +8–15% conversion among winners. [C]
- 57% of no-close views are in onboarding, against 29% for other paywalls. [B]
- **Flips it:** direct purchases falling more than trials gain. Check app-review.md for delays.

## 7. When to show it?

**Default:** first session, right after the person sees their own result or goal. Show it again the same day, at the next moment of need.
- 53% of revenue starts in the first session, 38% later. 93% of first purchases come on day 0. [B]
- 60% of buyers buy on the first view, 15% on the second; in Photo & Video and Health & Fitness a quarter need five or more. 84% of repeat-view buyers buy within 24 hours. [B]
- First-session views convert 0.85% vs 0.23% later, $170 vs $40 per 1,000 views. [B−] Those users are the keenest; moving a paywall will not multiply sales by four.

## 8. A second offer after the close?

**Default:** worth trying; few apps do it (4%).
- It converts at 0.88× the main paywall and beats it in 45% of apps. Typical discount 38%, middle half 23–50%. [A−]
- Of 162 seen: 126 lower price, 20 lower price plus intro offer, 16 offer only. [B]
- Test three groups if traffic allows: nothing after the close, the same offer again at full price, the discount. Otherwise you cannot tell the discount from the second look. With less traffic, test the full-price second look first.
- A first-time discount and a free trial are both introductory offers, and a person gets one per subscription group. Pick one, or use a separate product at the lower price.
- **Flips it:** full-price sales dropping because people learn to close first. Judge total revenue per viewer.

## 9. How deep a discount?

**Default:** up to 30%.
- Six-month revenue per subscriber against full price: up to 30% off keeps 90%, 31–60% keeps 70%, over 60% keeps 46%. [B+] This ignores extra buyers, so check both. Discounted subscribers match or beat full price in 37% of apps (up to 30% off), 8% (31–60%) and 12% (over 60%).
- Win-back is the better use: 56% of returning subscribers on an offer still pay after three months, vs about 1 in 10 new users who start on one. [B]

## 10. Lifetime plan?

**Default:** no for ongoing use. For a one-time need, always weigh it out loud: a one-time price matches how people use the app, and most subscribers there cancel after the first payment anyway.
- Quick check: lifetime wins if its net price × its buyers beats the subscription's first payment plus expected renewals × its buyers. With short lives, a lifetime plan priced above two or three weekly payments is a real candidate; its risk is taking buyers from the plan that would have renewed.
- By category (numbers.md, Lifetime): share of apps, revenue share and price. Utilities: 12.3% of apps sell one, 3.7% of revenue in those apps, median $31.87 ($34.99 US).
- 14% of apps sell one; it is 1% of revenue overall, 5.6% in a typical app that has it. Usually 1.3× annual. [B] Next to annual: +10–15% revenue among winners. [C]

## 11. What should the screen say?

**Default:** headline names the person's result; button says what happens next.
- What is common, not what works [D]: 62% show two plans, 73% cards, 66% a trial, 54% no image, 48% feature list, 41% "Save X%", 27% social proof, 24% of trial screens a timeline. Headlines: 5 words typical, 79% six or fewer; 21% say "free", 2% use anything known about the person. Annual price in full 62%, per month 24%, per week 4%. Buttons: "Start free trial" 36%, "Continue" 23%, "Try free" 10%, "Upgrade/Unlock" 8%, "Subscribe" 6%.
- Also seen: "View all plans" 12%, tiers 16%, monthly/annual switch 13%, lifetime 10%; crossed-out price 16%; cancel line 61%. Number of plans: one 15%, two 62%, three 20%, four or more 2%.
- Visual or copy tests raised LTV 35% of the time, conversion 31%. [A] Among winners: social proof +10–30% conversion, animation +13–27%, personalised onboarding +8–17%. [C]
- Do the offer first, unless the screen fails the five-second test in audit.md.

## 12. Different paywalls for different people?

**Default:** by country first, then by onboarding answer or ad source.
- Localization has the best test record: LTV 62%, conversion 45%. [A]
- 24% of apps personalise (51% of the largest). They split by country 61%, app version 44%, device 43%, subscription status 19%, user attributes 15%, install age 7%, ad source 6%. [B] Among mid-size apps, 69% of top earners personalise vs 42% of the rest. [C]
- US conversion is 2–4× other regions. The top 10% in every region still beat the typical US app (3.30% MEA to 5.71% Europe, vs 2.75%). Compare with local leaders, not the US median. [B]

## 13. How much testing?

**Default:** as many as your buyers allow (`pw.py size`), no more.
- 500K+ monthly views: top quarter run 21+ tests a year, top tenth 55+. 50–500K: 9+ and 24+. [B] Bigger teams do more of everything, so this is no proof that volume causes growth.
- Plan sample size for half the low end of any "winners" range.

# Weakest step → decision to open

| Weak step | Open first |
|---|---|
| Few people reach the paywall | 7 |
| Low view → trial | 5, 12, 11 |
| Low trial → paid | 5 (length, first hour) |
| Low direct purchase | 11 (show their result first), 8 |
| Good conversion, low revenue | 1, 2 |
| Good revenue, poor ROAS | Ad creative and country mix first, then 1 by country |

# Traps

- 0.85% per onboarding view and 1.51% view → paid overall are measured differently. Never compare them.
- The gap with the US is closing partly because the US fell 14%.
- Prices in Europe include VAT. Revenue is after refunds but before the store fee: subtract fee and tax before comparing with ad spend.
- Android, web, single countries and other categories are not covered by the main report.
