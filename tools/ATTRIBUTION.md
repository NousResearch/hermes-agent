# ATTRIBUTION — oh-my-hermes DAG port (dag-ulw)

Source project: **oh-my-hermes** by rlaope — https://github.com/rlaope/oh-my-hermes
Pinned commit: `1a7c861182e8e377a1ce1b8a6e18afd08914682e` (branch `main`, 2026-11-21)
License: **MIT** — verbatim copying and adaptation permitted with attribution (this file).

## Files ported verbatim

| Upstream path (at pin) | Ported to | Notes |
| --- | --- | --- |
| `src/plugin_bundle/omh/dag_core.py` | `tools/dag_core.py` | Verbatim except module docstring header (MIT + attribution). Topology, layers, critical path, bottlenecks, shared-scope pairs. |

## Files adapted (logic preserved, harness rewired to Hermes core)

| Upstream path (at pin) | Ported to | Adaptations |
| --- | --- | --- |
| `src/plugin_bundle/omh/dag_scope_guard.py` | `tools/dag_scope_guard.py` | OMH's delegation-ledger lookup replaced by `tools/dag_store.child_binding` (binding written by `delegate_task` when a task carries `"dag": "<run>/<node>"`). Hook entrypoint changed from OMH's `pre_tool_call` directive to Hermes' `check_write_scope(...) -> str | None`, called from `tools/file_tools.py` (`write_file_tool`, `patch_tool`). Scope semantics identical: workspace-root-relative entries, directory prefixes, fnmatch globs with literal brackets, read_only nodes blocked except their handoff report, settled node / cancelled run lift the guard, unresolvable lookups fail open with one warning. |
| (run storage in `src/plugin_bundle/omh/dag_run.py`) | `tools/dag_store.py` | Run records under `$HERMES_HOME/dag/runs/<owner>/<run>.json` (Hermes' `get_hermes_home()` instead of OMH home), handoffs under `$HERMES_HOME/dag/handoffs/...`, child bindings under `$HERMES_HOME/dag/bindings/<session>.json`. Atomic tmp+rename writes and a stale-safe lock file. |
| `src/plugin_bundle/omh/tools/dag_tool.py` | `tools/dag_tool.py` | Registered as Hermes tool `dag` in toolset `delegation`. Actions: `define`, `ready`, `settle`, `status`, `cancel` (upstream also had TUI/export views — not ported). `define` enforces: unknown/self parents, cycles, read_only+write_scope conflict, and shared write scope without a dependency edge. `ready` claims nodes with an open attempt and never hands out a node sharing a write scope with a busy one; each handed-out node carries `"dag": "<run>/<node>"` to pass to `delegate_task`. |

## Hermes-side integration (new code, no upstream equivalent)

- `tools/file_tools.py`: `_dag_scope_guard_error()` helper + calls in `write_file_tool` and `patch_tool` prechecks (lazy import, fail-open with debug log).
- `tools/delegate_tool.py`: optional `dag` field on each `tasks[]` item; `_bind_child_to_dag()` in `_build_children` writes the child's binding via `dag_store.bind_child`.

## Tests

- `tests/test_dag_port.py` — 19 tests: dag_core invariants (edge kinds, layers, cycles, ready, critical path, bottlenecks, shared-scope pairs incl. glob/as_paths), plus an end-to-end run lifecycle (define → ready → settle → status → cancel) and the write-scope guard against an isolated `HERMES_HOME` (inside/outside scope, sibling scope, directory boundary, globs, read_only + handoff exemption, settled/cancelled lift, parent and unbound sessions not judged, V4A patch headers, reads/shell not judged).
- Result on 2026-11-21: `19 passed`. Regression subset (file_tools + delegate tests): identical failures before/after the port (37 pre-existing environment failures in both runs; +19 new passing, 0 new failures). Tool registration smoke-tested: `dag` appears in `registry.get_definitions(['dag','delegate_task'])` with the five actions, and `delegate_task` tasks expose the `dag` field.

## Not ported (deliberately)

OMH's CLI/TUI/Tauri surfaces, `omh_dag` TUI views/pagers, codegraph, LSP, and the `omh runtime record` harness blocks — Hermes already has delegate_task parallelism, desktop app, memory and skill retrieval; see `Desktop/programa-analisis-repos.md` (Ronda 11) for the full portability verdicts.


# ATTRIBUTION — fix-storage deletion-safety guards (F1-F4)

Source project: **fix-storage** by govijr — https://github.com/govijr/fix-storage
Pinned commit: `c5911bb2b0f7354d1bca5acc725631c0ef8234a2` (branch `main`, 2026-11-22)
License: **MIT** — adaptation permitted with attribution (this file).

## Mechanisms ported (logic adapted, not verbatim: TypeScript CLI -> Hermes Python tools)

| Upstream (at pin) | Ported to | Adaptation |
| --- | --- | --- |
| `SYSTEM_REASONS` per-OS regex in `classify.ts` | `tools/protected_paths.py` `DEFAULT_PROTECTED_PATH_PATTERNS` | Regex set ported; config `protected_paths.patterns` override; fail-closed on internal error |
| `cannotRemove`/`protectedPaths` check in `browse.ts` | F1 wiring in `tools/approval.py` (`_floor_block`), `tools/file_tools.py`, `tools/code_execution_tool.py` | Deny-level floor before yolo/allowlist/LLM judge |
| dry-run flag in `clean.ts` | `tools/dry_run.py` + wiring in `approval.py`/`code_execution_tool.py` | Opt-in (`dry_run_destructive` / `HERMES_DRY_RUN_DESTRUCTIVE=1`), default OFF; escape hatches `HERMES_FORCE_RUN=1` and `# hermes-force-run` |
| trash with `.trashinfo` in `clean.ts` | `tools/trash.py` + `ShellFileOperations.delete_file` | freedesktop `.trashinfo` sidecar; fail-closed (failed move = error); default ON, `trash_on_delete: false` / `HERMES_TRASH_ON_DELETE=0` to disable |
| double-press confirmation | `tools/delete_confirm.py` + `# confirm=<nonce>` suffix on V4A `*** Delete File:` | Single-use nonce per path, TTL 120s, in-memory store; required only when trash is off (irreversible) |

## Deliberately NOT ported

- `lookOnly` for foreign disks, `browse.ts` TUI, layout.ts ordering — UI concerns with no Hermes equivalent.
- fix-storage's interactive double-press UI gesture -> replaced by the nonce echo an agent can actually perform.
