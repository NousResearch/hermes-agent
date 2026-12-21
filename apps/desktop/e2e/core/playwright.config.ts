import '../run-tmp'
import '../fix-electron-tracing'

import { defineConfig } from '@playwright/test'

/**
 * The core Desktop suite: a small, deterministic, REQUIRED lane.
 *
 * Deliberately different from ../../playwright.config.ts:
 *  - retries: 0 — a required job that retries hides exactly the flake it
 *    should expose (the old lane retried and still went red for weeks).
 *  - no visual baselines / always-on screenshots; artifacts only on failure.
 *  - one worker: every spec owns a real Electron + `hermes serve`; running
 *    them concurrently on a loaded runner is the timing margin we refuse.
 *  - 180 s per test (green runs take 6-36 s): a stalled stream fails the one
 *    test fast instead of the job timeout cancelling the whole lane before it
 *    reports.
 *  - in CI the run stops after 5 failures, and each failure's errors print as
 *    it happens: one broken shared helper fails every spec the same way, 38 s
 *    each, and used to run the lane into its job timeout with no error shown.
 */
export default defineConfig({
  testDir: '.',
  testMatch: '*.spec.ts',
  timeout: 180_000,
  expect: { timeout: 60_000 },
  retries: 0,
  /* A required lane must also refuse a stray `.only`, not just stop
   * retrying it: `forbidOnly: true` unconditionally — locally and in CI —
   * because a focused test here would silently shrink a required job. */
  forbidOnly: true,
  workers: 1,
  fullyParallel: false,
  maxFailures: process.env.CI ? 5 : 0,
  reporter: [['list'], ['../fail-now-reporter.ts'], ['html', { open: 'never', outputFolder: '../../playwright-report/core' }]],
  outputDir: '../../test-results/core',
  use: {
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure'
  }
})
