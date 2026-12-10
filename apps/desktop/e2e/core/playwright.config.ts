import '../run-tmp'
import '../fix-electron-tracing'

import { defineConfig } from '@playwright/test'

import { buildCoreConfig } from './core-config'

/**
 * The core Desktop suite: a small, deterministic, REQUIRED lane.
 *
 * Deliberately different from ../../playwright.config.ts:
 *  - retries: 0 on PRs, manual non-release dispatches, and local runs so
 *    authors catch flakes before merge; 1 in-job test-level retry on release
 *    and `main`-push runs (`HERMES_E2E_CORE_RETRIES=1`, see `./core-config.ts`),
 *    paired with loud `FLAKY` warnings, step summary tables, and retained
 *    attempt-1 traces/screenshots so flakes are never hidden.
 *  - no visual baselines / always-on screenshots; artifacts only on failure
 *    (and on flaky retries, where attempt-1 failure artifacts are retained).
 *  - one worker: every spec owns a real Electron + `hermes serve`; running
 *    them concurrently on a loaded runner is the timing margin we refuse.
 *  - 180 s per test (green runs take 6-36 s): a stalled stream fails the one
 *    test fast instead of the job timeout cancelling the whole lane before it
 *    reports.
 *  - in CI the run stops after 5 final failures, and each failure's errors
 *    print as it happens: one broken shared helper fails every spec the same
 *    way, 38 s each, and used to run the lane into its job timeout with no
 *    error shown.
 */
export default defineConfig(buildCoreConfig(process.env))
