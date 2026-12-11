import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import { createRequire } from 'node:module'
import * as os from 'node:os'
import * as path from 'node:path'

import type { FullConfig, FullResult, Suite, TestCase, TestResult } from '@playwright/test/reporter'
import { afterEach, describe, expect, it } from 'vitest'

import FlakeReporter, {
  collectFlakyTests,
  formatFlakyAnnotation,
  formatFlakyGithubOutputs,
  formatFlakyStepSummary,
  formatInitialError
} from './flake-reporter'

const DESKTOP = path.resolve(import.meta.dirname, '..', '..')
const REPO = path.resolve(DESKTOP, '..', '..')
const CORE_ROOT = path.join(DESKTOP, 'e2e', 'core')
const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function makeTempDir(prefix: string): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix))
  dirs.push(dir)

  return dir
}

function fakeTestCase(spec: {
  file: string
  line: number
  titlePath: string[]
  outcome: ReturnType<TestCase['outcome']>
  expectedStatus?: TestCase['expectedStatus']
  results: Partial<TestResult>[]
}): TestCase {
  const title = spec.titlePath[spec.titlePath.length - 1] ?? ''

  return {
    title,
    location: { file: spec.file, line: spec.line, column: 1 },
    expectedStatus: spec.expectedStatus ?? 'passed',
    results: spec.results as TestResult[],
    titlePath: () => spec.titlePath,
    outcome: () => spec.outcome
  } as unknown as TestCase
}

describe('collectFlakyTests', () => {
  it('extracts flaky tests across top-level and nested suites while ignoring expected, failed, and skipped tests', () => {
    const file = path.join(CORE_ROOT, 'webapp-browser-local-models.spec.ts')
    const tests: TestCase[] = [
      fakeTestCase({
        file,
        line: 11,
        titlePath: ['', '', 'webapp-browser-local-models.spec.ts', 'Webapp shows configured Local models'],
        outcome: 'flaky',
        results: [
          {
            retry: 0,
            status: 'failed',
            duration: 12_340,
            errors: [
              {
                message:
                  '\u001b[31mError: page.goto: net::ERR_NETWORK_CHANGED\u001b[39m\nCall log:\n  - navigating to http://127.0.0.1:41234'
              }
            ],
            attachments: [
              { name: 'screenshot', contentType: 'image/png', path: '/tmp/shot.png' },
              { name: 'trace', contentType: 'application/zip', path: '/tmp/trace.zip' }
            ]
          },
          { retry: 1, status: 'passed', duration: 8_500, errors: [], attachments: [] }
        ]
      }),
      fakeTestCase({
        file,
        line: 90,
        titlePath: ['', '', 'webapp-browser-local-models.spec.ts', 'a clean pass'],
        outcome: 'expected',
        results: [{ retry: 0, status: 'passed', duration: 1000, errors: [], attachments: [] }]
      }),
      fakeTestCase({
        file,
        line: 120,
        titlePath: ['', '', 'webapp-browser-local-models.spec.ts', 'nested group', 'recovers on retry'],
        outcome: 'flaky',
        results: [
          {
            retry: 0,
            status: 'timedOut',
            duration: 180_000,
            error: { message: 'Test timeout of 180000ms exceeded.' },
            errors: [],
            attachments: [{ name: 'trace', contentType: 'application/zip' }]
          },
          { retry: 1, status: 'passed', duration: 14_000, errors: [], attachments: [] }
        ]
      }),
      fakeTestCase({
        file,
        line: 150,
        titlePath: ['', '', 'webapp-browser-local-models.spec.ts', 'nested group', 'deterministic failure'],
        outcome: 'unexpected',
        results: [
          { retry: 0, status: 'failed', duration: 5000, errors: [{ message: 'still broken' }], attachments: [] },
          { retry: 1, status: 'failed', duration: 5000, errors: [{ message: 'still broken' }], attachments: [] }
        ]
      }),
      fakeTestCase({
        file,
        line: 170,
        titlePath: ['', '', 'webapp-browser-local-models.spec.ts', 'nested group', 'skipped test'],
        outcome: 'skipped',
        expectedStatus: 'skipped',
        results: [{ retry: 0, status: 'skipped', duration: 0, errors: [], attachments: [] }]
      })
    ]

    expect(collectFlakyTests(tests, CORE_ROOT, REPO)).toEqual([
      {
        repoFile: 'apps/desktop/e2e/core/webapp-browser-local-models.spec.ts',
        specFile: 'webapp-browser-local-models.spec.ts',
        line: 11,
        title: 'Webapp shows configured Local models',
        attempts: 2,
        initialStatus: 'failed',
        initialDurationMs: 12_340,
        retryDurationMs: 8_500,
        initialError: 'Error: page.goto: net::ERR_NETWORK_CHANGED | Call log: | - navigating to http://127.0.0.1:41234',
        retainedArtifacts: ['screenshot', 'trace']
      },
      {
        repoFile: 'apps/desktop/e2e/core/webapp-browser-local-models.spec.ts',
        specFile: 'webapp-browser-local-models.spec.ts',
        line: 120,
        title: 'nested group › recovers on retry',
        attempts: 2,
        initialStatus: 'timedOut',
        initialDurationMs: 180_000,
        retryDurationMs: 14_000,
        initialError: 'Test timeout of 180000ms exceeded.',
        retainedArtifacts: ['trace']
      }
    ])
  })

  it('records the attempt-1 error as the JSON report does: message, snippet, stack frames, then each [cause]', () => {
    const [record] = collectFlakyTests(
      [
        fakeTestCase({
          file: path.join(CORE_ROOT, 'fetch.spec.ts'),
          line: 7,
          titlePath: ['', '', 'fetch.spec.ts', 'reaches the gateway'],
          outcome: 'flaky',
          results: [
            {
              retry: 0,
              status: 'failed',
              duration: 900,
              errors: [
                {
                  message: 'TypeError: fetch failed',
                  stack: 'TypeError: fetch failed\n    at fetch.spec.ts:7:11',
                  snippet: '  6 | test(\'reaches the gateway\', async () => {\n> 7 |   await fetch(url)\n    |         ^',
                  cause: {
                    message: 'Error: connect ECONNREFUSED 127.0.0.1:41234',
                    stack: 'Error: connect ECONNREFUSED 127.0.0.1:41234\n    at net.js:1:1',
                    cause: { message: 'Error: socket hang up' }
                  }
                }
              ],
              attachments: []
            },
            { retry: 1, status: 'passed', duration: 800, errors: [], attachments: [] }
          ]
        })
      ],
      CORE_ROOT,
      REPO
    )

    expect(record.initialError).toBe(
      "TypeError: fetch failed | 6 | test('reaches the gateway', async () => { | > 7 |   await fetch(url) | |         ^ | " +
        'at fetch.spec.ts:7:11 | [cause]: Error: connect ECONNREFUSED 127.0.0.1:41234 | at net.js:1:1 | ' +
        '[cause]: Error: socket hang up'
    )
  })
})

describe('formatters', () => {
  it('formats escaped GitHub Actions ::warning:: annotations and Markdown FLAKY step summary tables', () => {
    const record = {
      repoFile: 'apps/desktop/e2e/core/webapp-compact-sticky-prompt.spec.ts',
      specFile: 'webapp-compact-sticky-prompt.spec.ts',
      line: 62,
      title: 'sticky prompt | 100% check',
      attempts: 2,
      initialStatus: 'failed' as const,
      initialDurationMs: 42_100,
      retryDurationMs: 19_200,
      initialError: 'expect(received).toBe(expected) | `edgeActive` failed 100%\nline 2',
      retainedArtifacts: ['screenshot', 'trace']
    }

    expect(formatFlakyAnnotation(record, { shard: '4/6' })).toBe(
      '::warning file=apps/desktop/e2e/core/webapp-compact-sticky-prompt.spec.ts,line=62,title=FLAKY Desktop core E2E (shard 4/6)::' +
        'webapp-compact-sticky-prompt.spec.ts › sticky prompt | 100%25 check failed on attempt 1 (failed, 42.1s) and passed on retry (attempt 2/2). ' +
        'Initial error: expect(received).toBe(expected) | `edgeActive` failed 100%25%0Aline 2'
    )

    const summary = formatFlakyStepSummary([record], {
      shard: '4/6',
      artifactName: 'desktop-core-e2e-deadbeef-shard-4'
    })
    expect(summary).toContain('### FLAKY: Desktop core E2E (shard 4/6) — 1 test passed on retry')
    expect(summary).toContain('`desktop-core-e2e-deadbeef-shard-4`')
    expect(summary).toContain(
      '| `webapp-compact-sticky-prompt.spec.ts:62` | sticky prompt \\| 100% check | 2 | failed (42.1s) | ``expect(received).toBe(expected) \\| `edgeActive` failed 100% line 2`` | screenshot, trace |'
    )
    expect(formatFlakyStepSummary([])).toBe('')
    expect(formatFlakyGithubOutputs([record])).toBe('flaky_count=1\nhas_flaky=true\n')
    expect(formatFlakyGithubOutputs([])).toBe('flaky_count=0\nhas_flaky=false\n')
  })
})

describe('FlakeReporter', () => {
  it('writes has_flaky=false and skips step summary on a clean run or when onEnd runs without onBegin', () => {
    const dir = makeTempDir('flake-reporter-clean-')
    const cleanSummary = path.join(dir, 'clean-summary.md')
    const cleanOutput = path.join(dir, 'clean-output.txt')
    let captured = ''
    const reporter = new FlakeReporter({
      repoRoot: REPO,
      stepSummaryPath: cleanSummary,
      githubOutputPath: cleanOutput,
      stdout: {
        write: (chunk: string) => {
          captured += chunk
          return true
        }
      }
    })

    expect(reporter.printsToStdio()).toBe(false)
    reporter.onBegin(
      { rootDir: CORE_ROOT, shard: { current: 4, total: 6 } } as FullConfig,
      {
        allTests: () => [
          fakeTestCase({
            file: path.join(CORE_ROOT, 'steady.spec.ts'),
            line: 5,
            titlePath: ['', '', 'steady.spec.ts', 'passes first try'],
            outcome: 'expected',
            results: [{ retry: 0, status: 'passed', duration: 100, errors: [], attachments: [] }]
          })
        ]
      } as Suite
    )
    reporter.onEnd({ status: 'passed' } as FullResult)

    expect(captured).toBe('')
    expect(fs.existsSync(cleanSummary)).toBe(false)
    expect(fs.readFileSync(cleanOutput, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')

    const startupOutput = path.join(dir, 'startup-output.txt')
    const noBeginReporter = new FlakeReporter({
      githubOutputPath: startupOutput,
      stdout: { write: () => true }
    })
    noBeginReporter.onEnd({ status: 'failed' } as FullResult)
    expect(fs.readFileSync(startupOutput, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')
  })

  it('integrates end-to-end with Playwright: strict fails at retries=0, retries=1 emits FLAKY warnings/summary/outputs on pass and on maxFailures', () => {
    const dir = makeTempDir('flake-reporter-pw-')
    const resultsDir = path.join(dir, 'results')
    const resultsJson = path.join(resultsDir, 'results.json')
    const htmlDir = path.join(dir, 'html')
    const markerFile = path.join(dir, 'attempt-marker')
    const coreConfigPath = path.join(DESKTOP, 'e2e', 'core', 'core-config.ts')
    const failNowPath = path.join(DESKTOP, 'e2e', 'fail-now-reporter.ts')
    const flakeReporterPath = path.join(DESKTOP, 'e2e', 'core', 'flake-reporter.ts')

    fs.writeFileSync(
      path.join(dir, 'playwright.config.ts'),
      `import { defineConfig } from '@playwright/test'\n` +
        `import { buildCoreConfig } from ${JSON.stringify(coreConfigPath)}\n` +
        `const base = buildCoreConfig(process.env)\n` +
        `export default defineConfig({\n` +
        `  ...base,\n` +
        `  testDir: '.',\n` +
        `  maxFailures: process.env.TEST_MAX_FAILURES ? Number(process.env.TEST_MAX_FAILURES) : base.maxFailures,\n` +
        `  outputDir: ${JSON.stringify(resultsDir)},\n` +
        `  reporter: [\n` +
        `    ['list'],\n` +
        `    [${JSON.stringify(failNowPath)}],\n` +
        `    [${JSON.stringify(flakeReporterPath)}],\n` +
        `    ['json', { outputFile: ${JSON.stringify(resultsJson)} }],\n` +
        `    ['html', { open: 'never', outputFolder: ${JSON.stringify(htmlDir)} }]\n` +
        `  ]\n` +
        `})\n`
    )

    fs.writeFileSync(
      path.join(dir, 'flaky-probe.spec.ts'),
      `import * as fs from 'node:fs'\n` +
        `import { expect, test } from '@playwright/test'\n` +
        `test('flaky network probe', async ({}, testInfo) => {\n` +
        `  if (!fs.existsSync(${JSON.stringify(markerFile)})) {\n` +
        `    fs.writeFileSync(${JSON.stringify(markerFile)}, 'attempt-1-failed')\n` +
        `    const tracePath = testInfo.outputPath('attempt-1-trace.txt')\n` +
        `    fs.writeFileSync(tracePath, 'attempt-1 failure evidence')\n` +
        `    await testInfo.attach('trace', { path: tracePath, contentType: 'text/plain' })\n` +
        `    expect(false, 'page.goto: net::ERR_NETWORK_CHANGED').toBe(true)\n` +
        `  }\n` +
        `  expect(true).toBe(true)\n` +
        `})\n` +
        `test('steady probe', async () => {\n` +
        `  if (process.env.FAIL_STEADY === '1') {\n` +
        `    expect(1, 'hard failure').toBe(2)\n` +
        `  }\n` +
        `  expect(1).toBe(1)\n` +
        `})\n` +
        `test('tail probe', async () => {\n` +
        `  expect(1).toBe(1)\n` +
        `})\n`
    )

    const cli = createRequire(path.join(DESKTOP, 'package.json')).resolve('@playwright/test/cli')
    const baseEnv = {
      ...process.env,
      CI: 'true',
      NODE_PATH: path.join(DESKTOP, 'node_modules'),
      FORCE_COLOR: '0',
      HERMES_E2E_CORE_ARTIFACT: 'desktop-core-e2e-deadbeef-shard-1'
    }

    // 1. Strict mode (PR / local): retries=0 fails on attempt 1 without retrying or reporting flaky.
    const strictSummary = path.join(dir, 'strict-summary.md')
    const strictOutput = path.join(dir, 'strict-output.txt')
    const strictRun = spawnSync(
      process.execPath,
      [cli, 'test', '-c', path.join(dir, 'playwright.config.ts'), '--shard=1/1'],
      {
        cwd: DESKTOP,
        env: {
          ...baseEnv,
          HERMES_E2E_CORE_RETRIES: '0',
          GITHUB_STEP_SUMMARY: strictSummary,
          GITHUB_OUTPUT: strictOutput
        },
        encoding: 'utf8',
        timeout: 120_000
      }
    )
    expect(strictRun.status, strictRun.stdout + strictRun.stderr).toBe(1)
    expect(strictRun.stdout).not.toContain('::warning')
    expect(fs.existsSync(strictSummary)).toBe(false)
    expect(fs.readFileSync(strictOutput, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')

    // 2. Release / main mode: retries=1 passes on attempt 2, retains attempt-1 evidence, and writes
    // warnings, step summary, GITHUB_OUTPUT, and results.json directly from FlakeReporter.
    fs.rmSync(markerFile, { force: true })
    const retrySummary = path.join(dir, 'retry-summary.md')
    const retryOutput = path.join(dir, 'retry-output.txt')
    const retryRun = spawnSync(
      process.execPath,
      [cli, 'test', '-c', path.join(dir, 'playwright.config.ts'), '--shard=1/1'],
      {
        cwd: DESKTOP,
        env: {
          ...baseEnv,
          HERMES_E2E_CORE_RETRIES: '1',
          GITHUB_STEP_SUMMARY: retrySummary,
          GITHUB_OUTPUT: retryOutput
        },
        encoding: 'utf8',
        timeout: 120_000
      }
    )
    expect(retryRun.status, retryRun.stdout + retryRun.stderr).toBe(0)
    expect(retryRun.stdout).toContain('[attempt 1/2, retrying]')
    expect(retryRun.stdout).toContain('⚠ FLAKY: flaky-probe.spec.ts › flaky network probe')
    expect(retryRun.stdout).toContain('::warning file=flaky-probe.spec.ts,line=3,title=FLAKY Desktop core E2E (shard 1/1)::')
    expect(retryRun.stdout).toContain('page.goto: net::ERR_NETWORK_CHANGED')
    expect(fs.existsSync(resultsJson)).toBe(true)

    // The warning's initial error is the attempt-1 error text this run's results.json recorded
    // (message, source snippet, stack frames), as the JSON-parsing CLI reported it.
    const report = JSON.parse(fs.readFileSync(resultsJson, 'utf8'))
    const attempt1 = report.suites[0].specs[0].tests[0].results[0]
    const initialError = formatInitialError(attempt1.errors[0].message)
    expect(initialError).toMatch(/ \| \d+ \| /) // a source-snippet line follows the message
    expect(retryRun.stdout).toContain(`Initial error: ${initialError}\n`)

    // Attempt-1 failure artifact stays on disk even though attempt 2 passed.
    const traceFiles = fs
      .readdirSync(resultsDir, { recursive: true })
      .map(String)
      .filter(p => p.endsWith('attempt-1-trace.txt'))
    expect(traceFiles).toHaveLength(1)

    const summary = fs.readFileSync(retrySummary, 'utf8')
    expect(summary).toContain('### FLAKY: Desktop core E2E (shard 1/1) — 1 test passed on retry')
    expect(summary).toContain('flaky-probe.spec.ts:3')
    expect(summary).toContain('page.goto: net::ERR_NETWORK_CHANGED')
    expect(summary).toContain(initialError.replaceAll('|', '\\|'))
    expect(summary).toContain('desktop-core-e2e-deadbeef-shard-1')
    expect(fs.readFileSync(retryOutput, 'utf8')).toBe('flaky_count=1\nhas_flaky=true\n')

    // 3. Non-zero exit with maxFailures early stop still runs onEnd and reports earlier flakes.
    fs.rmSync(markerFile, { force: true })
    const maxFailSummary = path.join(dir, 'maxfail-summary.md')
    const maxFailOutput = path.join(dir, 'maxfail-output.txt')
    const maxFailRun = spawnSync(
      process.execPath,
      [cli, 'test', '-c', path.join(dir, 'playwright.config.ts'), '--shard=1/1'],
      {
        cwd: DESKTOP,
        env: {
          ...baseEnv,
          HERMES_E2E_CORE_RETRIES: '1',
          FAIL_STEADY: '1',
          TEST_MAX_FAILURES: '1',
          GITHUB_STEP_SUMMARY: maxFailSummary,
          GITHUB_OUTPUT: maxFailOutput
        },
        encoding: 'utf8',
        timeout: 120_000
      }
    )
    expect(maxFailRun.status, maxFailRun.stdout + maxFailRun.stderr).toBe(1)
    expect(maxFailRun.stdout).toContain('::warning file=flaky-probe.spec.ts,line=3,title=FLAKY Desktop core E2E (shard 1/1)::')
    const maxFailSummaryText = fs.readFileSync(maxFailSummary, 'utf8')
    expect(maxFailSummaryText).toContain('flaky-probe.spec.ts:3')
    // The shard failed: the summary must describe the flaky tests, not claim the shard passed.
    expect(maxFailSummaryText).not.toMatch(/shard passed/i)
    expect(fs.readFileSync(maxFailOutput, 'utf8')).toBe('flaky_count=1\nhas_flaky=true\n')
  }, 180_000)
})
