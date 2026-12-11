import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import { createRequire } from 'node:module'
import * as os from 'node:os'
import * as path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { formatFailure, formatFlakyPass } from './fail-now-reporter'

const DESKTOP = path.resolve(__dirname, '..')
const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('formatFailure', () => {
  it('names the test and its location, then every error with where it was raised', () => {
    const block = formatFailure({
      title: 'core › switch-back-race.spec.ts › switch back while away session completes',
      file: 'e2e/core/switch-back-race.spec.ts',
      line: 59,
      status: 'failed',
      durationMs: 38_200,
      errors: [
        {
          message: 'Error: locator.click: Timeout 30000ms exceeded.\nCall log:\n  - waiting for composer',
          location: { file: 'e2e/core/harness.ts', line: 669, column: 13 }
        },
        { value: 'thrown string' }
      ]
    })

    expect(block.split('\n')).toEqual([
      '✘ failed now: core › switch-back-race.spec.ts › switch back while away session completes (e2e/core/switch-back-race.spec.ts:59) failed after 38.2s',
      '    Error: locator.click: Timeout 30000ms exceeded.',
      '    Call log:',
      '      - waiting for composer',
      '    at e2e/core/harness.ts:669:13',
      '    thrown string'
    ])
  })

  it('cuts an oversized error so one failure cannot flood the job log', () => {
    const block = formatFailure({
      title: 't',
      file: 'f.spec.ts',
      line: 1,
      status: 'timedOut',
      durationMs: 180_000,
      errors: [{ message: 'x'.repeat(10_000) }]
    })

    expect(block.length).toBeLessThan(3_200)
    expect(block).toContain('timedOut after 180.0s')
    expect(block.endsWith('…')).toBe(true)
  })

  it('annotates retry attempts when retries are enabled and formats flaky passes loudly', () => {
    const first = formatFailure({
      title: 'probe',
      file: 'e2e/core/probe.spec.ts',
      line: 12,
      status: 'failed',
      durationMs: 4_500,
      errors: [{ message: 'transient error' }],
      attempt: 1,
      maxAttempts: 2
    })
    const final = formatFailure({
      title: 'probe',
      file: 'e2e/core/probe.spec.ts',
      line: 12,
      status: 'failed',
      durationMs: 5_000,
      errors: [{ message: 'persistent error' }],
      attempt: 2,
      maxAttempts: 2
    })
    const flaky = formatFlakyPass({
      title: 'probe',
      file: 'e2e/core/probe.spec.ts',
      line: 12,
      durationMs: 3_200,
      attempt: 2,
      maxAttempts: 2
    })

    expect(first.split('\n')[0]).toBe(
      '✘ failed now: probe (e2e/core/probe.spec.ts:12) failed after 4.5s [attempt 1/2, retrying]'
    )
    expect(final.split('\n')[0]).toBe('✘ failed now: probe (e2e/core/probe.spec.ts:12) failed after 5.0s [attempt 2/2]')
    expect(flaky).toBe('⚠ FLAKY: probe (e2e/core/probe.spec.ts:12) passed on retry after 3.2s [attempt 2/2]')
  })
})

describe('FailNowReporter under Playwright', () => {
  it("prints a failure's error block before the run moves on to the next test", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fail-now-reporter-'))
    dirs.push(dir)
    const reporter = path.join(DESKTOP, 'e2e', 'fail-now-reporter.ts')
    fs.writeFileSync(
      path.join(dir, 'playwright.config.ts'),
      `import { defineConfig } from '@playwright/test'\n` +
        `export default defineConfig({ testDir: '.', retries: 0, workers: 1, outputDir: ${JSON.stringify(path.join(dir, 'out'))},\n` +
        `  reporter: [['list'], [${JSON.stringify(reporter)}]] })\n`
    )
    fs.writeFileSync(
      path.join(dir, 'probe.spec.ts'),
      `import { expect, test } from '@playwright/test'\n` +
        `test('a failing probe', async () => { expect(1, 'probe value').toBe(2) })\n` +
        `test('a later probe', async () => {})\n`
    )

    // The CLI's JS entry under this Node: the .bin shim is a shell script Windows cannot spawn.
    const cli = createRequire(path.join(DESKTOP, 'package.json')).resolve('@playwright/test/cli')

    const run = spawnSync(process.execPath, [cli, 'test', '-c', path.join(dir, 'playwright.config.ts')], {
      cwd: DESKTOP,
      // The probe's imports resolve from the desktop's own dependencies.
      env: { ...process.env, CI: '', NODE_PATH: path.join(DESKTOP, 'node_modules'), FORCE_COLOR: '0' },
      encoding: 'utf8',
      timeout: 120_000
    })

    const out = run.stdout

    expect(run.status, out + run.stderr).toBe(1)
    const block = out.indexOf('✘ failed now: probe.spec.ts › a failing probe')
    expect(block, out).toBeGreaterThanOrEqual(0)
    expect(out.slice(block, out.indexOf('a later probe'))).toContain('Error: probe value')
    // As it happens: before the list reporter reports the next test, not in the end summary.
    expect(block, out).toBeLessThan(out.indexOf('a later probe'))
  }, 150_000)
})
