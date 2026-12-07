# V4A hunk targeting contract

Scope: choosing hunk sites and refusing a patch before any write. This is not
permission to change production behavior or publish. Executable examples live in
`tests/tools/test_patch_planner_targeting_matrix.py`.

## Rules and rationale

1. For each search hunk enumerate every physical candidate in the current planned content, preserving provenance to the original. Remove sites whose edited source is already consumed or whose deletion would re-edit inserted bytes. Read-only context, including context written by an earlier hunk, may anchor a later hunk. Rationale: an earlier edit must not be silently repeated and contextual overlap is not a second edit.
2. Consider tiers globally over eligible sites before hint filtering: exact whole-line, whitespace/tab-normalized whole-line, then raw substring. A site matching multiple representations is one site. Use the strictest nonempty tier; lower tiers cannot override it. Normalization must at least handle internal runs of spaces and tabs; preserve surrounding unchanged bytes. Rationale: `value = 10` must not beat the line `value = 1`, even if the latter uses tabs or lies outside a hint window.
3. Within that tier require exactly one candidate, or a hint that narrows that tier to exactly one; otherwise refuse. Cursor or hunk ordering alone is not proof that one of several identical targets is intended. A hint that identifies no site in the chosen tier cannot fall back to a lower tier. Rationale: a later footer or a cursor must not turn ambiguity into a first-match write. If an explicit hint and the sole strict-tier site are inconsistent, refuse rather than write outside the indicated region.
4. If an original search was consumed, do not claim success solely because the replacement already exists elsewhere; do not use a substring or similarity of another identifier as a stand-in. Another genuinely eligible whole-line copy may still be selected if unambiguous under rule 3. Rationale: no-op detection is not proof that the requested change happened.
5. Plan and validate all operations before any write. Any hunk selection refusal means zero writes anywhere in the patch and all original file bytes remain unchanged. Do not leak source or hint text in diagnostics. This specifies selection/validation refusal, not recovery from an independent I/O failure after a write; true transactional rollback for arbitrary I/O failures is a separate unresolved concern. Rationale: a later refusal must never leave an earlier hunk or file partially applied.
6. Preserve successful unambiguous partial-line edits, hint-selected partial edits, addition-only EOF insertion, empty context anchors, written-context hints, and hints with context spanning the cursor. Preserve ordinary distinct ordered hunks. Rationale: fail-closed matching should not make valid unique edits impossible.

## Boundaries of this contract

* Normalization equivalence and hint-window boundaries are not exhaustive here.
  The executable examples establish spaces and tabs; any expansion beyond
  established normalization or arbitrary fuzzy similarity requires evidence and
  must never defeat the tiers. Hints select only; they do not create candidates.
  Fail closed when a descriptive hint is necessary to resolve a collision.
* `empty-anchor` is one tested behavior, not a mandate that every possible
  empty-line replacement succeeds. Addition-only no-hint insertion appends at
  EOF; hint-based insertion remains subject to unambiguous selection.
