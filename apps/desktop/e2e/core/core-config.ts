/**
 * Config builder and retry-gating policy for the Desktop core E2E suite.
 *
 * Kept separate from `./playwright.config.ts` so unit tests can verify the
 * config and retry policy without executing `../run-tmp` or
 * `../fix-electron-tracing` import side effects.
 */
import type { PlaywrightTestConfig } from '@playwright/test'

export const CORE_OUTPUT_DIR = '../../test-results/core'
export const CORE_RESULTS_JSON = '../../test-results/core/results.json'
export const CORE_HTML_REPORT_DIR = '../../playwright-report/core'

/**
 * Resolve the core suite's test-level retry count:
 *  - PRs, manual non-release dispatches, and local runs stay strict (`0`) so
 *    authors catch flakes before merge and local repros never mask them.
 *  - Release runs (via `HERMES_E2E_CORE_RETRIES=1` from `e2e-desktop-core.yml`)
 *    and `main` pushes (`CI` + `push` on `refs/heads/main`, or explicit `=1`)
 *    get 1 in-job test-level retry paired with loud `FLAKY` warnings, step
 *    summaries, and retained attempt-1 traces/screenshots.
 *  - Any explicit `HERMES_E2E_CORE_RETRIES` value other than `"0"` or `"1"`
 *    throws so a misconfigured workflow fails loudly instead of weakening or
 *    silently changing the gate.
 */
export function resolveCoreRetries(env: NodeJS.ProcessEnv = process.env): 0 | 1 {
  const raw = env.HERMES_E2E_CORE_RETRIES?.trim()

  if (raw !== undefined && raw !== '') {
    if (raw === '0') {
      return 0
    }

    if (raw === '1') {
      return 1
    }

    throw new RangeError(`Invalid HERMES_E2E_CORE_RETRIES=${JSON.stringify(raw)}: expected "0" or "1"`)
  }

  if (env.CI && env.GITHUB_EVENT_NAME === 'push' && env.GITHUB_REF === 'refs/heads/main') {
    return 1
  }

  return 0
}

/** Build the Playwright config for `apps/desktop/e2e/core/`. */
export function buildCoreConfig(env: NodeJS.ProcessEnv = process.env): PlaywrightTestConfig {
  return {
    testDir: '.',
    testMatch: '*.spec.ts',
    timeout: 180_000,
    expect: { timeout: 60_000 },
    retries: resolveCoreRetries(env),
    /* A required lane must also refuse a stray `.only`, not just stop
     * retrying it: `forbidOnly: true` unconditionally — locally and in CI —
     * because a focused test here would silently shrink a required job. */
    forbidOnly: true,
    workers: 1,
    fullyParallel: false,
    maxFailures: env.CI ? 5 : 0,
    reporter: [
      ['list'],
      ['../fail-now-reporter.ts'],
      ['./flake-reporter.ts'],
      // Keep structured JSON results in `test-results/core` (not `playwright-report/core`,
      // which the HTML reporter wipes during `onEnd`) so failed and flaky-shard artifacts
      // retain machine-readable results alongside traces and screenshots.
      ['json', { outputFile: CORE_RESULTS_JSON }],
      ['html', { open: 'never', outputFolder: CORE_HTML_REPORT_DIR }]
    ],
    outputDir: CORE_OUTPUT_DIR,
    use: {
      screenshot: 'only-on-failure',
      trace: 'retain-on-failure'
    }
  }
}
