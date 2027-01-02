# Paywall audit

Work from what is visible. If something cannot be seen (close-button delay, what follows a close), write "not visible". No image or description: ask for one screenshot. For a paywall in code, read the view and its config, and run it if possible.

## 1. Five-second test

Answer as a stranger: What do I get? What does it cost, and when am I charged? What do I tap? Any unclear answer is the first problem to fix, ahead of anything below.

## 2. Inventory

Headline (exact words) · image · proof · feature list · plans and prices · pre-selected plan · trial and its terms · button text · reassurance line · close button · restore, terms, privacy · use of the person's own data.

## 3. Score, 100 points

| Area | Points | Full marks |
|---|---|---|
| Value | 25 | Headline names the user's result, continues what they just did in the app, and shows that result |
| Offer | 25 | Plan, trial and price fit usage, category and region; default plan is deliberate |
| Clarity | 20 | Price, period, trial end and charge date understood at a glance |
| Trust | 15 | Real proof, cancel line near the button, nothing that looks like a trick |
| Action | 10 | One obvious button whose words match what happens next |
| Craft | 5 | Hierarchy, contrast, small screens, long translations, Dynamic Type |

Leave out areas you cannot see and rescale to 100, naming what was left out. The score is a judgement for comparing versions. Never present it as a conversion forecast.

## 4. Look for mismatches

- "Free" in the headline or button, no trial in the offer.
- Trial offered, but no charge date or cancel line near the button.
- No trial, and no image, feature list or proof carrying the value.
- Weekly plan with a 7-day trial (weekly suits about 3 days).
- Savings badge calculated against a plan nobody would buy.
- Per-week price larger than the amount actually charged (also a rejection risk).
- Translated text with a US price, or the reverse.
- Pre-selected plan differs from the plan the button describes.

## 5. Check against data

Run `pw.py bench` for price, and for conversion when known. Use the screen counts in decisions.md (11) only to say "common" or "rare".

## 6. Rejection check

Run the list in `app-review.md`. Report blockers before growth ideas.

## 7. Output

1. Verdict: SHIP, FIX FIRST or HOLD, one sentence, with the score and the points per area.
2. Blockers, if any.
3. A table of at most six rows: Element | Now | Problem | Change to (exact replacement words).
4. Up to three tests, ranked, each with metric and users needed (`pw.py size`, with `--control` when the change goes to a whole country).

If the description is partial, "not mentioned" is a question, not a Blocker. If you do not know the result the app gives, write the headline as a pattern plus one example.

**Never write a review, rating, user count or award.** For missing proof, write a slot such as "[a real App Store review]", even as an example.

Always write the replacement copy; "improve the headline" is not a finding.

# Building a paywall

Before writing: read the owner's rules file if there is one (its test rules apply to the test plan too) and run `pw.py bench --metric price` for the main plan, which also prints the owner's rules.

1. Settle the offer first: plan, price, trial, default. Then the layout.
2. Write the copy: headline of up to six words naming the result, three benefits, button, reassurance line, legal line.
3. Order on screen: result or image → headline → benefits or proof → plans → charge line → button → restore, terms, privacy.
4. Make two versions that differ in one idea (for example trial vs direct purchase), not in colour.
5. Deliver in the form the project uses. In an app repo, follow its existing paywall views, theme and localisation. Otherwise make one self-contained HTML mockup at 390 × 844 and look at it rendered before handing it over. Use placeholders for prices and reviews you do not have.
6. In code, take prices, periods and trial eligibility from StoreKit; never hard-code them. Hide trial wording from people who are not eligible.
7. Finish with one test: what changes, who sees it, metric, keep and roll-back line. If conversion or traffic is unknown, ask for it. Give no expected lift, no "typical" range and no buyer minimum of your own.

**Claims check, last step before answering.** Go through every line of copy:
- Any feature, content count ("200+ sounds"), offline or ad-free promise, or reminder that the person did not mention becomes a slot: "[number of sounds]", "[only if you send a reminder]".
- An auto-renewing plan is never "one payment", "pay once" or "one-time". Say it renews, at what price and how often.
- The charge line is readable: not grey, not the smallest text.
