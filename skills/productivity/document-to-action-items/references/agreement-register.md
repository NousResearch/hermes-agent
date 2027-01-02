# Agreement Register

`scripts/agreement_register.py` builds a review queue keyed by agreement and revision from
records you extracted (steps 1–3). It never decides which text is legally binding: it reports
what the documents say about themselves and sends every unclear case to a human.

## Record shape

One JSON object per document (a list, or `{"documents": [...]}`):

| Field | Required | Meaning |
|---|---|---|
| `doc_id` | yes | Stable ID for this file/revision |
| `agreement` | yes | Agreement family ID shared by the original, amendments and drafts. Do not infer it from the counterparty alone; leave it out when unsure (the record then gets its own `unassigned:` group) |
| `counterparty` | no | Party name as written; differing names inside one agreement are flagged |
| `kind` | no | `original`, `amendment`, `restatement`, `side_letter`, ... |
| `revision` | no | Label as written (`v3 draft`, `Amendment 1`) |
| `status` | yes | `draft`, `redline`, `in_review`, `out_for_signature`, `signed`, `executed`, `countersigned` |
| `signed_date` / `date` | no | ISO dates; `signed_date` wins for ordering |
| `amends` / `supersedes` | no | `doc_id` the document states it amends or replaces. `supersedes` removes the target from the executed set; `amends` layers on it |
| `stage` | no | Your queue stage; defaults from `status` |
| `reviewer` | no | Responsible reviewer named by the user or the document |
| `open_questions` | no | Questions that block review |
| `citation` | no | File + page/section for the document as a whole |
| `obligations` | no | List of `{clause, text, due, modality, citation}` |

Give each obligation a `clause` reference whenever the document numbers it: obligations merge by
clause, and only fall back to normalized text when no clause exists.

## Output

Per agreement: `stage`, `owners`, `revisions` (every input document, never dropped),
`operative_candidates` (signed revisions not superseded by another signed revision),
`precedence` (`single`, `chain`, or `needs_human_review`), merged `obligations`,
`next_obligation` (earliest due date on or after `--as-of` from a signed revision), and
`review_flags`. `blocked` is true when anything is open.

## Review flags

| Flag | Raised when |
|---|---|
| `precedence` | No signed revision; a signed amendment names a base missing from the set; several signed bases with no stated supersession; an unsigned revision is dated on or after the latest signed one (or is undated) |
| `due_conflict` | Signed revisions give the same clause different due dates. `due` is left empty and the dates are listed in `due_candidates` instead of becoming two deadlines |
| `modality_conflict` | Revisions disagree on may/should/must for one clause |
| `counterparty_mismatch` | Revisions in one agreement name different counterparties after suffix normalization |

A due date that only an unsigned revision carries or changes is listed in `proposed_due`, never in `due`; it is not a deadline.

## Example

An unsigned v3 draft and a signed Amendment 1 for the same counterparty both carry clause 5.1
due 2027-03-31. The register keeps both revisions, lists one 5.1 deadline citing both files,
presents only Amendment 1 as executed, and flags that the original agreement it amends is missing
and that the newer draft may be intended to replace it.
