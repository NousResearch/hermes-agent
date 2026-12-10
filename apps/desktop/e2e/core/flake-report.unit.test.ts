import { spawnSync } from 'node:child_process'
import * as fs from 'node:fs'
import { createRequire } from 'node:module'
import * as os from 'node:os'
import * as path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  collectFlakyTests,
  formatFlakyAnnotation,
  formatFlakyGithubOutputs,
  formatFlakyStepSummary,
  type PlaywrightJsonReport,
  runFlakeReport
} from './flake-report'

const DESKTOP = path.resolve(import.meta.dirname, '..', '..')
const REPO = path.resolve(DESKTOP, '..', '..')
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

describe('collectFlakyTests', () => {
  it('extracts flaky tests across top-level and nested suites while ignoring expected, failed, and skipped tests', () => {
    const report: PlaywrightJsonReport = {
      config: { rootDir: path.join(REPO, 'apps/desktop/e2e/core') },
      suites: [
        {
          title: 'webapp-browser-local-models.spec.ts',
          file: 'webapp-browser-local-models.spec.ts',
          specs: [
            {
              title: 'Webapp shows configured Local models',
              file: 'webapp-browser-local-models.spec.ts',
              line: 11,
              ok: true,
              tests: [
                {
                  status: 'flaky',
                  expectedStatus: 'passed',
                  results: [
                    {
                      retry: 0,
                      status: 'failed',
                      duration: 12_340,
                      errors: [
                        {
                          message: '\u001b[31mError: page.goto: net::ERR_NETWORK_CHANGED\u001b[39m\nCall log:\n  - navigating to http://127.0.0.1:41234'
                        }
                      ],
                      attachments: [
                        { name: 'screenshot', contentType: 'image/png', path: '/tmp/shot.png' },
                        { name: 'trace', contentType: 'application/zip', path: '/tmp/trace.zip' }
                      ]
                    },
                    {
                      retry: 1,
                      status: 'passed',
                      duration: 8_500,
                      errors: [],
                      attachments: []
                    }
                  ]
                }
              ]
            },
            {
              title: 'a clean pass',
              file: 'webapp-browser-local-models.spec.ts',
              line: 90,
              ok: true,
              tests: [{ status: 'expected', expectedStatus: 'passed', results: [{ retry: 0, status: 'passed', duration: 1000 }] }]
            }
          ],
          suites: [
            {
              title: 'nested group',
              file: 'webapp-browser-local-models.spec.ts',
              specs: [
                {
                  title: 'recovers on retry',
                  file: 'webapp-browser-local-models.spec.ts',
                  line: 120,
                  ok: true,
                  tests: [
                    {
                      status: 'flaky',
                      expectedStatus: 'passed',
                      results: [
                        {
                          retry: 0,
                          status: 'timedOut',
                          duration: 180_000,
                          error: { message: 'Test timeout of 180000ms exceeded.' },
                          attachments: [{ name: 'trace', contentType: 'application/zip' }]
                        },
                        { retry: 1, status: 'passed', duration: 14_000 }
                      ]
                    }
                  ]
                },
                {
                  title: 'deterministic failure',
                  file: 'webapp-browser-local-models.spec.ts',
                  line: 150,
                  ok: false,
                  tests: [
                    {
                      status: 'unexpected',
                      expectedStatus: 'passed',
                      results: [
                        { retry: 0, status: 'failed', duration: 5000, errors: [{ message: 'still broken' }] },
                        { retry: 1, status: 'failed', duration: 5000, errors: [{ message: 'still broken' }] }
                      ]
                    }
                  ]
                },
                {
                  title: 'skipped test',
                  file: 'webapp-browser-local-models.spec.ts',
                  line: 170,
                  ok: true,
                  tests: [{ status: 'skipped', expectedStatus: 'skipped', results: [{ retry: 0, status: 'skipped', duration: 0 }] }]
                }
              ]
            }
          ]
        }
      ]
    }

    const flaky = collectFlakyTests(report, { repoRoot: REPO })

    expect(flaky).toEqual([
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
})

describe('formatters', () => {
  it('formats escaped GitHub Actions ::warning:: annotations and Markdown FLAKY step summary tables', () => {
    const record = {
      repoFile: 'apps/desktop/e2e/core/webapp-compact-sticky-prompt.spec.ts',
      specFile: 'webapp-compact-sticky-prompt.spec.ts',
      line: 62,
      title: 'sticky prompt | 100% check',
      attempts: 2,
      initialStatus: 'failed',
      initialDurationMs: 42_100,
      retryDurationMs: 19_200,
      initialError: 'expect(received).toBe(expected) | `edgeActive` failed 100%\nline 2',
      retainedArtifacts: ['screenshot', 'trace']
    }

    const annotation = formatFlakyAnnotation(record, { shard: '4/6' })
    expect(annotation).toBe(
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
    expect(summary).toContain('| `webapp-compact-sticky-prompt.spec.ts:62` | sticky prompt \\| 100% check | 2 | failed (42.1s) | ``expect(received).toBe(expected) \\| `edgeActive` failed 100% line 2`` | screenshot, trace |')
    expect(formatFlakyStepSummary([])).toBe('')
    expect(formatFlakyGithubOutputs([record])).toBe('flaky_count=1\nhas_flaky=true\n')
    expect(formatFlakyGithubOutputs([])).toBe('flaky_count=0\nhas_flaky=false\n')
  })
})

describe('runFlakeReport', () => {
  it('writes has_flaky=false and skips step summary on a clean zero-flake report', () => {
    const dir = makeTempDir('flake-report-clean-')
    const resultsPath = path.join(dir, 'results.json')
    const summaryPath = path.join(dir, 'summary.md')
    const outputPath = path.join(dir, 'output.txt')
    fs.writeFileSync(
      resultsPath,
      JSON.stringify({
        suites: [
          {
            title: 'steady.spec.ts',
            file: 'steady.spec.ts',
            specs: [
              {
                title: 'passes first try',
                file: 'steady.spec.ts',
                line: 5,
                tests: [{ status: 'expected', expectedStatus: 'passed', results: [{ retry: 0, status: 'passed', duration: 100 }] }]
              }
            ]
          }
        ]
      }),
      'utf8'
    )

    let captured = ''
    const result = runFlakeReport({
      resultsPath,
      stepSummaryPath: summaryPath,
      githubOutputPath: outputPath,
      stdout: {
        write: (chunk: string) => {
          captured += chunk
          return true
        }
      }
    })

    expect(result).toEqual({ flakyTests: [], missingReport: false })
    expect(captured).toBe('')
    expect(fs.existsSync(summaryPath)).toBe(false)
    expect(fs.readFileSync(outputPath, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')
  })

  it('handles missing and malformed reports without throwing while outputting has_flaky=false', () => {
    const dir = makeTempDir('flake-report-edge-')
    const outMissing = path.join(dir, 'out-missing.txt')
    const missing = runFlakeReport({
      resultsPath: path.join(dir, 'absent.json'),
      githubOutputPath: outMissing
    })
    expect(missing).toEqual({ flakyTests: [], missingReport: true })
    expect(fs.readFileSync(outMissing, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')

    const brokenPath = path.join(dir, 'broken.json')
    const outBroken = path.join(dir, 'out-broken.txt')
    fs.writeFileSync(brokenPath, '{not json', 'utf8')
    let captured = ''
    const broken = runFlakeReport({
      resultsPath: brokenPath,
      shard: '2/6',
      githubOutputPath: outBroken,
      stdout: {
        write: (chunk: string) => {
          captured += chunk
          return true
        }
      }
    })
    expect(broken.missingReport).toBe(false)
    expect(broken.parseError).toBeTruthy()
    expect(captured).toContain('::warning title=Desktop core E2E flake report (shard 2/6)::Could not parse')
    expect(fs.readFileSync(outBroken, 'utf8')).toBe('flaky_count=0\nhas_flaky=false\n')
  })

  it('integrates end-to-end with Playwright retries: strict fails at retries=0, retry retains attempt-1 evidence and emits loud FLAKY telemetry at retries=1', () => {
    const dir = makeTempDir('flake-report-pw-')
    const resultsDir = path.join(dir, 'results')
    const resultsJson = path.join(resultsDir, 'results.json')
    const htmlDir = path.join(dir, 'html')
    const markerFile = path.join(dir, 'attempt-marker')
    const coreConfigPath = path.join(DESKTOP, 'e2e', 'core', 'core-config.ts')
    const failNowPath = path.join(DESKTOP, 'e2e', 'fail-now-reporter.ts')
    const flakeReportCli = path.join(DESKTOP, 'e2e', 'core', 'flake-report.ts')

    fs.writeFileSync(
      path.join(dir, 'playwright.config.ts'),
      `import { defineConfig } from '@playwright/test'\n` +
        `import { buildCoreConfig } from ${JSON.stringify(coreConfigPath)}\n` +
        `const base = buildCoreConfig(process.env)\n` +
        `export default defineConfig({\n` +
        `  ...base,\n` +
        `  testDir: '.',\n` +
        `  outputDir: ${JSON.stringify(resultsDir)},\n` +
        `  reporter: [\n` +
        `    ['list'],\n` +
        `    [${JSON.stringify(failNowPath)}],\n` +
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
        `  expect(1).toBe(1)\n` +
        `})\n`
    )

    const cli = createRequire(path.join(DESKTOP, 'package.json')).resolve('@playwright/test/cli')
    const baseEnv = {
      ...process.env,
      CI: 'true',
      NODE_PATH: path.join(DESKTOP, 'node_modules'),
      FORCE_COLOR: '0'
    }

    // 1. Strict mode (PR / local): retries=0 fails on attempt 1 without retrying.
    const strictRun = spawnSync(process.execPath, [cli, 'test', '-c', path.join(dir, 'playwright.config.ts')], {
      cwd: DESKTOP,
      env: { ...baseEnv, HERMES_E2E_CORE_RETRIES: '0' },
      encoding: 'utf8',
      timeout: 120_000
    })
    expect(strictRun.status, strictRun.stdout + strictRun.stderr).toBe(1)

    // Reset the marker so attempt 1 fails again under retries=1.
    fs.rmSync(markerFile, { force: true })

    // 2. Release / main mode: retries=1 passes on attempt 2, retains attempt-1 evidence, and writes results.json.
    const retryRun = spawnSync(process.execPath, [cli, 'test', '-c', path.join(dir, 'playwright.config.ts')], {
      cwd: DESKTOP,
      env: { ...baseEnv, HERMES_E2E_CORE_RETRIES: '1' },
      encoding: 'utf8',
      timeout: 120_000
    })
    expect(retryRun.status, retryRun.stdout + retryRun.stderr).toBe(0)
    expect(retryRun.stdout).toContain('[attempt 1/2, retrying]')
    expect(retryRun.stdout).toContain('⚠ FLAKY: flaky-probe.spec.ts › flaky network probe')
    expect(fs.existsSync(resultsJson)).toBe(true)

    const report = JSON.parse(fs.readFileSync(resultsJson, 'utf8')) as PlaywrightJsonReport
    const flakyRecords = collectFlakyTests(report, { repoPrefix: 'apps/desktop/e2e/core' })
    expect(flakyRecords).toHaveLength(1)
    expect(flakyRecords[0].retainedArtifacts).toContain('trace')

    // Attempt-1 failure artifact stays on disk even though attempt 2 passed.
    const traceFiles = fs.readdirSync(resultsDir, { recursive: true }).map(String).filter(p => p.endsWith('attempt-1-trace.txt'))
    expect(traceFiles).toHaveLength(1)

    // 3. Run the CLI reporter against the real Playwright results.json.
    const summaryPath = path.join(dir, 'step-summary.md')
    const outputPath = path.join(dir, 'github-output.txt')
    const cliRun = spawnSync(
      process.execPath,
      [
        flakeReportCli,
        '--results',
        resultsJson,
        '--shard',
        '4/6',
        '--artifact-name',
        'desktop-core-e2e-deadbeef-shard-4'
      ],
      {
        cwd: DESKTOP,
        env: {
          ...baseEnv,
          GITHUB_STEP_SUMMARY: summaryPath,
          GITHUB_OUTPUT: outputPath
        },
        encoding: 'utf8',
        timeout: 30_000
      }
    )

    expect(cliRun.status, cliRun.stdout + cliRun.stderr).toBe(0)
    expect(cliRun.stdout).toContain(
      '::warning file=apps/desktop/e2e/core/flaky-probe.spec.ts,line=3,title=FLAKY Desktop core E2E (shard 4/6)::'
    )
    expect(cliRun.stdout).toContain('flaky network probe')
    expect(cliRun.stdout).toContain('page.goto: net::ERR_NETWORK_CHANGED')

    const summary = fs.readFileSync(summaryPath, 'utf8')
    expect(summary).toContain('### FLAKY: Desktop core E2E (shard 4/6) — 1 test passed on retry')
    expect(summary).toContain('flaky-probe.spec.ts:3')
    expect(summary).toContain('page.goto: net::ERR_NETWORK_CHANGED')
    expect(summary).toContain('desktop-core-e2e-deadbeef-shard-4')

    expect(fs.readFileSync(outputPath, 'utf8')).toBe('flaky_count=1\nhas_flaky=true\n')
  }, 180_000)
})
