# Reconciling invoices and expense claims

Load this before matching invoices to purchase orders or auditing expense claims against receipts and a policy. Both helpers are read-only: they never approve a payment, submit a reimbursement or send a message. They write a cited exception worksheet and unsent drafts, and print a JSON summary.

## Building the input

Extract with the `pdf` skill (OCR for scans) and `microsoft-office` for spreadsheets, then write one UTF-8 JSON file with `write_file`. Every money or quantity value is a **string** (`"240.00"`): the helpers use exact decimals and refuse floats. Every document row carries a `source` citation the worksheet copies through, such as `inbox/LOS-1201.pdf#p1` or `ap-ledger.xlsx#Paid!B14`. Values come from the documents, never from inference. If a field is unreadable, leave it out and report it instead of guessing.

### Invoices (`scripts/reconcile_invoices.py`)

| Key | Rows |
|---|---|
| `purchase_orders` | `po`, `vendor`, `currency`, `owner` (buyer to draft to, optional), `source`, `lines: [{line, description, qty, unit_price}]` |
| `prior_billing` | invoices already paid or booked: `po`, `line`, `qty`, `invoice_id`, `source` |
| `invoices` | `invoice_id`, `vendor`, `po` (as printed, blank if none), `currency`, `date`, `source`, `total`, `tax` (optional), `lines: [{po_line, qty, unit_price, amount}]` |

Flags: `--price-tolerance-pct` (default `0`), `--amount-tolerance` (default `0.00`, absolute rounding slack for line and invoice totals) and `--xlsx`. Always tell the user which tolerances were used: they are printed in the summary and in the workbook's Summary sheet.

An invoice is `matched` only when all of these hold. Otherwise it is an `exception` with one row per finding:

| Code | Meaning |
|---|---|
| `DUPLICATE_INVOICE` | same vendor + normalised invoice number (`LOS-1201` = `los 1201`) already seen, prior billing included; does not consume the PO |
| `MISSING_PO` | no PO reference, or the PO is unknown; same-vendor POs are listed as candidates but **never matched by vendor name** |
| `VENDOR_MISMATCH` | normalised vendor (case, punctuation, Inc/LLC/GmbH dropped) differs from the PO's |
| `CURRENCY_MISMATCH` | invoice and PO currencies differ; nothing is converted |
| `UNKNOWN_PO_LINE` | the invoice line names a PO line that does not exist |
| `PRICE_VARIANCE` | unit price outside the price tolerance |
| `OVER_BILLED` | quantity exceeds the PO line's remaining balance (ordered - prior billing - matched invoices) |
| `LINE_TOTAL_MISMATCH` / `TOTAL_MISMATCH` | line amount or invoice total off by more than the amount tolerance |

Several partial invoices against one PO line each consume their quantity in input order, so `po_balance.csv` shows what is left to bill.

Outputs: `invoices.csv`, `matches.csv`, `exceptions.csv`, `po_balance.csv`, `drafts/<owner>.md` (one per PO owner, or per vendor when the PO is unknown) and `exceptions.xlsx` with `--xlsx`.

### Expense claims (`scripts/audit_expenses.py`)

| Key | Rows |
|---|---|
| `policy.rules` | `id`, `category` (`*` = every category), `citation` (section of the policy text), and any of `max_per_person`, `max_per_claim`, `receipt_required_over`, `ambiguous: true` |
| `receipts` | `receipt_id`, `source`, `date`, `merchant`, `total`, `currency`, `ocr_confidence` (0-1 from the OCR pass), `card` (optional) |
| `transactions` | card statement rows: `txn_id`, `date`, `merchant`, `amount` (refunds negative, with `refund_of: <txn_id>`) |
| `claims` | `claim_id`, `owner`, `date`, `category`, `amount`, `currency`, `receipt_ref`, `txn_ref`, `attendees`, `notes` |

Flags: `--ocr-min-confidence` (default `0.85`), `--date-window-days` (default `3`) and `--xlsx`.

Mark a rule `ambiguous` when the policy wording does not settle the case ("reasonable", "at manager discretion"); the helper then leaves the claim `unresolved` instead of guessing. Statuses, most cautious first: `needs-inspection` (low OCR confidence: amount rules are skipped until a human checks the image), `unresolved` (ambiguous policy), `exception` and `compliant` (no finding; still not approved).

| Code | Meaning |
|---|---|
| `LOW_OCR_CONFIDENCE` | receipt read below the threshold; inspect it with `vision_analyze` or ask the user |
| `POLICY_AMBIGUOUS` | the matching rule is marked ambiguous; needs the policy owner's ruling |
| `MISSING_RECEIPT` | no receipt above a `receipt_required_over` limit |
| `OVER_CLAIMED` | claims sharing one receipt add up to more than it (a split meal is fine; the same receipt claimed twice is not) |
| `REFUNDED` | the claimed card charge was refunded, fully or in part |
| `OVER_LIMIT` | per-person (amount / attendees) or per-claim limit exceeded |
| `CURRENCY_MISMATCH` / `DATE_MISMATCH` | claim vs receipt currency, or dates further apart than the window |

Totals count each receipt once (`receipts_counted`), and `net_card_spend` nets refunds against their charges. Drafts are grouped per claim owner, and card and account numbers are masked to the last four digits.

## Presenting the result

Lead with counts by status and code, then the exception rows with their citations, then the draft paths. Say plainly that nothing was approved, paid, reimbursed or sent. Sending a draft or recording a decision in an accounting system is a separate step that needs the user's explicit go-ahead (SKILL.md steps 6-7).
