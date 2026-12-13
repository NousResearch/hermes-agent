import '../run-tmp'

import { defineConfig } from '@playwright/test'

/**
 * The zero-Electron UI fixture lane: layout specs that paint a real Chromium
 * against an inline Vite dev server.
 *
 * None of these specs imports Electron, builds `dist/`, starts `hermes serve`
 * or reads a gateway config: each one starts its own `vite.createServer()` and
 * `chromium.launch()`, so the lane needs only the installed node_modules and
 * Playwright's Chromium. The rest of ../core drives a real Electron app and a
 * real backend, and belongs to the core lane.
 *
 * Deliberately different from ../core/playwright.config.ts:
 *  - two workers on CI: a fixture has no app boot to serialize, and each spec
 *    owns its own Vite server and browser, so wall time is the only cost;
 *  - 90 s per test and 20 s per expectation: a fixture that never settles fails
 *    its own test instead of running the lane into its job timeout;
 *  - no html report: a failure uploads the trace and screenshot from outputDir.
 */
export default defineConfig({
  testDir: '../core',
  /* Exactly the specs this lane owns. A new fixture spec must be added here;
     a stray core spec needs a real Electron app and would fail here. */
  testMatch: [
    'portal-wco-right-panel-toggle.spec.ts',
    'statusbar-viewport.spec.ts',
    'tool-group-grid-containment.spec.ts',
    'transcript-text-scale.spec.ts',
    'webapp-composer-single-row-alignment.spec.ts',
    'webapp-scaled-chat.spec.ts',
    'webapp-scaled-poppers.spec.ts',
    'webapp-scaled-screen.spec.ts',
    'webapp-scaled-terminal.spec.ts'
  ],
  timeout: 90_000,
  expect: { timeout: 20_000 },
  /* A required lane must expose flake instead of retrying it, and must never
   * be quietly shrunk by a stray `.only`. */
  retries: 0,
  forbidOnly: true,
  workers: process.env.CI ? 2 : 1,
  fullyParallel: false,
  maxFailures: process.env.CI ? 5 : 0,
  reporter: [['list'], ['../fail-now-reporter.ts']],
  outputDir: '../../test-results/ui-fixtures',
  use: {
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure'
  }
})
