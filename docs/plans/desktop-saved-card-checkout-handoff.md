# RFC: Saved-card checkout handoff in Hermes Desktop

**Status:** Design for review. This document does not change checkout behavior.

## User experience

After a one-time opt-in for a specific saved card and checkout site, ask Hermes to prepare a checkout. Hermes stages the requested basket and hands over a checkout page with payment already filled. Review the merchant, items, final amount, currency, and terms, and press the merchant's **Place Order** button yourself. There is no separate per-checkout **Allow card fill** prompt. Close the checkout to abandon it. Preparing it is not permission to buy, make a reservation, or place a hold.

[Grok Bot's saved-card behavior](https://docs.x.ai/grok-bot/vault#pay-for-things) is a benchmark for dropping the recurring fill prompt, not for credential handling or who submits an order. Card values must remain outside the model's context in Hermes.

## What exists today

The [Credential Vault guide](https://hermes-agent.nousresearch.com/docs/user-guide/features/credential-vault#paying-and-filling-addresses) documents a confirmation for each card fill. `browser_vault_fill` in `tools/browser_vault_tool.py` checks the current origin and requests confirmation before resolving the saved card. `vault.preview.fill` in `tui_gateway/methods_vault.py` is an operator UI path for saved logins, not a card-handoff path. Keep both paths unchanged as the default.

## Proposed first implementation

Start with **one supported Desktop checkout adapter**, not arbitrary checkout pages. The merchant flow must support staging or restoring an uncommitted basket and filling payment details before a distinct human submit action. Do not infer this contract from a button label or the presence of card inputs. If preparing the checkout may place a hold, authorize a charge, or buy immediately, do not stage it in this mode.

1. **Opt in through trusted Desktop settings.** Use an existing saved card and exact HTTPS checkout origin, scoped to the operator and vault profile. Default off. Make the grant revocable, and invalidate it when the card is removed or its origin changes. Agent requests cannot grant or expand authority. Do not include wildcard origins, stored wallets, headless sessions, or general approval exemptions in v1.
2. **Stage the basket without payment authority.** The agent hands Desktop an opaque uncommitted basket reference, not a browser instance, raw HTML, credentials, or a submit action. The supported adapter resolves the basket and its current amount and terms from the merchant. Treat agent-supplied quotes as estimates, not authoritative totals.
3. **Open a fresh, operator-owned checkout.** A trusted component reconstructs the checkout using the supported adapter. Keep this browser, its input and debugging channels, and its card access outside the agent's OS trust envelope under [`SECURITY.md`](../../SECURITY.md#22-the-boundary-os-level-isolation). Do not expose the checkout through agent browser, preview, computer, shell, or plugin interfaces. A UI pause or a profile rule is not isolation. If the deployment cannot enforce that separation, do not offer unattended fill.
4. **Fill and hand off, never submit.** Verify the grant, exact site, checkout identity, and current document before model-blind fill. Do not use an agent-visible browser or make a new cross-origin fill exception. Desktop presents the live merchant checkout and the verified details. The only order submission is the operator interacting with the merchant's own checkout. Do not give browser control back to the agent after filling. Discard the payment view on cancel, expiry, or an unexpected context change; if the basket or terms change before handoff, rebuild and present the current quote instead of using the old one.

If there is no supported adapter, no valid grant, or no trusted checkout surface, keep the current confirmation flow available for supported fills, or hand over before payment. Do not silently fall back to a prompt-free write.

## Merge criteria for an implementation

Use a local merchant fixture with a fake card and a payment-attempt ledger. No test should charge a real card or use a live checkout.

| Scenario | Required result |
| --- | --- |
| Opted-in card, exact origin, supported flow | Card fields are filled in the operator view with no fill prompt; the ledger stays empty until the operator clicks **Place Order**. |
| Opt-out, revoked grant, wrong card/profile/origin, or headless caller | No prompt-free fill; the existing confirmation contract is unchanged. |
| Site cannot guarantee non-committing staging, or isolation is unavailable | Refuse the new mode before resolving payment values. |
| Navigation, stale basket, changed terms, cancel, or expiry | No stale handoff or submission; discard or rebuild the payment view as appropriate. |
| Agent requests interaction or inspection after handoff | It cannot reach the checkout view, submit an order, or obtain card values; no card data appears in model output or logs. |

The first code PR should prove the isolated operator view and the exact-origin grant with that fixture before enabling any real merchant adapter. Do not advertise generic merchant support based on a fixture pass.

## Questions for maintainer review

- Which Desktop process and credential transport should own the isolated checkout on supported local and remote deployments?
- Which merchant or payment provider exposes a checkout handoff contract suitable for the initial adapter without broadening the origin policy?
- How should the opt-in and revocation appear alongside existing vault controls without implying that the agent has permission to buy?
