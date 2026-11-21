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
