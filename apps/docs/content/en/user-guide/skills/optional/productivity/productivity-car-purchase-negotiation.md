---
title: "Car Purchase Negotiation — Compare car dealer quotes and draft counteroffers"
sidebar_label: "Car Purchase Negotiation"
description: "Compare car dealer quotes and draft counteroffers"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Car Purchase Negotiation

Compare car dealer quotes and draft counteroffers.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/productivity/car-purchase-negotiation` |
| Path | `optional-skills/productivity/car-purchase-negotiation` |
| Version | `0.1.0` |
| Author | IdentityCop, Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `cars`, `shopping`, `negotiation`, `financing` |
| Related skills | [`product-price-monitor`](../../bundled/productivity/productivity-product-price-monitor.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Car purchase negotiation

Compare written offers for the same vehicle before visiting a dealership.
Give the buyer a scorecard, the next question to ask and a draft they can edit.
**Draft only:** do not contact dealers, submit forms, apply for credit, pay deposits or agree to terms.

## When to Use

- Compare dealer quotes, evaluate a rebate against promotional financing, or check a buyer's order.
- For a single quote, audit it directly. Don't require a full shopping interview.
- For listing alerts rather than negotiations, use `product-price-monitor`.

## Prerequisites

Use redacted quotes. Omit addresses, account numbers, signatures and credit identifiers.
For regional estimates ask for the registration jurisdiction, not the buyer's street address.
No mailbox, dealer login or credit report is needed.

## Procedure

1. **Define comparable vehicles.** Ask together for missing essentials: year, trim,
   drivetrain, must-have options, condition, mileage, travel radius and timing.
   Keep the buyer's ceiling private. Separate cash purchase, loan and lease comparisons.
2. **Check the market.** For current offers use `web_search` and `web_extract` on
   regional manufacturer pages and dealer listings. Record source, date, expiration,
   stock number, VIN, availability and eligibility conditions. Verify packages against
   the window sticker; a VIN decoder alone may miss options. Separate advertised
   prices from completed sales. Without sources, mark incentives unverified.
3. **Set a trade benchmark.** Gather independent written cash bids and their expiry.
   Compare the best realizable outside bid with the dealer allowance plus any verified
   local tax saving. Include payoff and selling costs on both paths. Negative equity
   increases the amount due. Never count a tax saving already reflected in the quote twice.
4. **Request written bids.** Load `references/email-templates.md` with `skill_view`
   for individual drafts. Ask several dealers for the same configuration, registration
   location and delivery terms, before discussing a trade or down payment. Ask which
   discounts require financing. No group CC, invented rival bids or promises to buy.
5. **Build the scorecard.** Keep one row per offer and revision. Use `execute_code`
   for arithmetic. Show the calculation, currency and any mismatch with the quoted total.

   | Dealer / date | VIN / trim | Selling price | Rebates | Fees / add-ons | Tax / title / registration | OTD | Conditions / missing items |
   | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |

   Out-the-door (OTD) = negotiated price minus eligible rebates not already deducted,
   plus required add-ons, destination if not included, dealer fees, tax, title and registration.
   Use a common no-trade basis before down payment and loan interest. Ask for local tax
   treatment rather than assuming a rebate reduces the taxable price.
   Rank only complete, comparable written totals. Separate estimates, conditional bids,
   arithmetic discrepancies and missing fees; unknown is not zero. Show the gap between
   the best two qualifying offers, or say why there is no runner-up.
6. **Compare funding separately.** For mutually exclusive rebate and low-rate offers,
   recompute each OTD and amount financed. Compare upfront cash plus all scheduled
   payments and unpaid fees, holding trade and term constant where possible.
   Count a balloon payment once: add it only if excluded from the schedule.
   Don't add principal again. Use the lender's schedule; label modeled payments as estimates.
   For leases compare equal terms and mileage: nonrefundable cash due at signing plus
   remaining payments and return fees. Don't count the first payment twice. Show residual,
   money factor, excess mileage, refundable deposits and optional buyout separately.
7. **Counter in writing.** Load `references/dealer-tactics.md` with `skill_view` when
   an offer changes. Explain the dollar effect, not the seller's motives. Draft a request
   to beat the best verified comparable number without forwarding private documents.
   Stop when bids stop improving or the buyer wants to walk away.
8. **Check before signing.** Reconcile VIN, options, each fee, rebates, trade, payoff,
   down payment, APR, term, total payments, prepayment terms and final financing approval
   against the written agreement. Flag any change for written clarification before signing.
   After purchase, offer closing drafts and a checklist for insurance, registration,
   warranty, applicable credit deadlines and first service.

## Pitfalls

- A lower monthly payment can just mean a longer term. Ask for the full breakdown.
- A mandatory fee may be offset by a lower price. Keep it in the total until removed in writing.
- Don't assume a tax credit, incentive or right to cancel applies across jurisdictions.

## Verification

Re-add the line items independently. For example, a 30,000 selling price plus 400 fees
and 2,100 tax and tags totals 32,500. A 31,900 quote excluding tax is **not** a winner.
Return the missing-item request alongside the table, and label every message as an unsent draft.

Adapted from [IdentityCop's car negotiation skill](https://github.com/IdentityCop/car-negotiation-skill/tree/66a30c6b23715244592746df96bc75d5f5b5a4fd) under MIT. See LICENSE.
