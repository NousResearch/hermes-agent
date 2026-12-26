# App Review check for paywalls

Checked 23 December 2026 against Apple's pages. Rules move: for a real submission decision, reopen the two links and confirm.
- Guidelines: https://developer.apple.com/app-store/review/guidelines/
- Subscriptions: https://developer.apple.com/app-store/subscriptions/

## Written by Apple

| Check | Source |
|---|---|
| Amount actually billed is the most prominent price. Per-week or per-month breakdowns and savings are smaller and secondary | Subscriptions, "Billing amount" |
| Full renewal price is clear and in local currency | Subscriptions |
| Subscription name, duration and what is included are on the screen | Subscriptions; 3.1.2(c) |
| Trial: how long it lasts and the price charged afterwards | Subscriptions, "Free trials" |
| Existing subscribers can sign in or restore, on the sign-up screen itself. Missing there is a Blocker | Subscriptions |
| App and store metadata link to Terms of Use and Privacy Policy. On the paywall itself is the safe place; missing there is a Risk, missing from the whole app is a Blocker | Subscriptions |
| Ongoing value; period of at least seven days | 3.1.2(a) |
| No false pretences, bait-and-switch or tricks into buying | 3.1.2(a), 5.6 |
| Access never depends on rating or reviewing the app | 3.2.2(x) |
| No paid, incentivised or filtered reviews; use the system rating prompt, not a custom one | Introduction to section 3; 5.6.1 |

## Reported by developers, not written by Apple

- **Free-trial toggle.** Rejected under 3.1.2 since January 2026 as confusing or misleading, including paywalls delivered remotely. Show the trial as its own plan instead. Grade it Risk; Blocker if the toggle also hides the trial length or the price afterwards. Sources: https://www.revenuecat.com/blog/growth/rip-toggle-paywall and https://adapty.io/blog/your-toggle-paywall-is-about-to-get-rejected/
- **Products that fail to load in review**, leaving no price on screen, get 3.1.2(c) rejections. Give the screen a retry state.

## Judgement calls

No specific Apple rule was found for these; they fall under the general "no tricks" wording.

- Delayed close button: common (22% of apps, usually 3–5 s). Risk rises with the delay and with a nearly invisible button.
- Countdown timer that resets, or an offer that never ends: grade it a high Risk. It is false urgency, close to the "no tricks" wording, and no written rule names it.
- No close button: 11% of apps use one. Keep restore, terms and privacy reachable.

Label every finding **Blocker** (breaks a written rule), **Risk** (reported or judgement) or **OK**, and quote the element. Never promise approval.
