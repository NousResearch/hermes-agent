# Handover — hermes compression title lineage fix, PR open

**Date:** 2026-11-28 (session) / 2026-11-29 (wrap-up) · **Agent:** Hermes (qwen3.8-27b-735-turbo) on `framework`
**Session:** hermes compression title lineage fix
**Reading order:** this file → `journals/2026_11_29.md` § hermes compression title lineage fix session block → plan at `~/.hermes/hermes-agent/.hermes/plans/2026-11-28_hermes-compression-title-lineage.md`

## The headline

Regression fixed: session titles were lost after context compaction because the compression writer stored the new row with a hardcoded empty `title`. The fix propagates `title` and `title_source` from the source session to the compressed row.

**PR:** https://github.com/NousResearch/hermes-agent/pull/161214 (open, needs review/merge)
**Branch:** `fix/compression-title-lineage` on arnaudlb/hermes-agent fork
**Commits:** a428f5344f (patch) + fe15f2dacb (test contract)

## What was delivered

| Artefact | Location | Status |
|----------|----------|--------|
| Patch | `persistence/sqlite/conversation/sessions.py` (in PR) | pushed to fork |
| Test contract | `tests/contracts/conversation/test_session_title_propagation_after_compaction.py` (in PR) | pushed to fork |
| Plan | `~/.hermes/hermes-agent/.hermes/plans/2026-11-28_hermes-compression-title-lineage.md` | committed locally |
| Journal | `journals/2026_11_29.md` (KB) | committed + pushed |
| TODO line | `~/TODO.md` | added |

## What is proven vs not

**Proven (Gate A0):** Compression still works with title propagation. Compacted a real session, verified the title propagated to the new row.

**Not proven (Gate A1):** Title survives in UI after compaction. Requires operator's manual verification in a new session — compact a session with a set title and confirm the title persists. This is the final validation before merging.

## State at hand-off

- Fork `arnaudlb/hermes-agent` has branch `fix/compression-title-lineage` with the patch and test
- PR #161214 is open against `NousResearch/hermes-agent`
- Local checkout at `~/.hermes/hermes-agent` is on the fix branch with plan file committed
- All relevant test contracts pass on the local install

## What to do first, next session

1. Verify Gate A1: in a fresh Hermes TUI session, set a title (`/title <name>`), trigger compaction, and confirm the title persists in the UI
2. If Gate A1 passes, review PR #161214 and merge it upstream
3. Update the TODO line to reflect the merged state

## Traps

- The compression title bug manifests as the `/title` snapback: the TUI shows an empty title after compaction because the new session row has no title. This is the same root cause that led to the original PR being reverted.
- The `save_session()` call in the compression path already copies the title — this fix was for the second half of the path (`save_compressed_session()`), which was the source of the regression.
