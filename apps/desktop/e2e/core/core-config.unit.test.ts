import { describe, expect, it } from 'vitest'

import {
  buildCoreConfig,
  CORE_HTML_REPORT_DIR,
  CORE_OUTPUT_DIR,
  CORE_RESULTS_JSON,
  resolveCoreRetries
} from './core-config'

describe('resolveCoreRetries', () => {
  it('keeps local runs strict at 0 retries', () => {
    expect(resolveCoreRetries({})).toBe(0)
  })

  it('keeps pull_request and non-release manual dispatches strict at 0 retries', () => {
    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'pull_request',
        GITHUB_REF: 'refs/pull/42/merge'
      })
    ).toBe(0)

    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'workflow_dispatch',
        GITHUB_REF: 'refs/heads/feature-branch'
      })
    ).toBe(0)

    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'workflow_dispatch',
        GITHUB_REF: 'refs/heads/main'
      })
    ).toBe(0)

    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'push',
        GITHUB_REF: 'refs/heads/feature-branch'
      })
    ).toBe(0)
  })

  it('enables 1 test-level retry on release runs and main pushes', () => {
    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'workflow_dispatch',
        HERMES_E2E_CORE_RETRIES: '1'
      })
    ).toBe(1)

    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'push',
        GITHUB_REF: 'refs/heads/main'
      })
    ).toBe(1)
  })

  it('lets an explicit HERMES_E2E_CORE_RETRIES=0 override a main push', () => {
    expect(
      resolveCoreRetries({
        CI: 'true',
        GITHUB_EVENT_NAME: 'push',
        GITHUB_REF: 'refs/heads/main',
        HERMES_E2E_CORE_RETRIES: '0'
      })
    ).toBe(0)
  })

  // An empty value (a workflow expression that rendered nothing) or a padded one is a
  // misconfiguration too, not "unset": it must not fall back to event detection.
  it.each(['2', '-1', 'true', 'yes', 'abc', '', ' ', ' 1 '])('rejects invalid HERMES_E2E_CORE_RETRIES=%j', raw => {
    expect(() => resolveCoreRetries({ CI: 'true', HERMES_E2E_CORE_RETRIES: raw })).toThrow(RangeError)
  })
})

describe('buildCoreConfig', () => {
  it('preserves single-worker isolation, forbidOnly, failure artifacts, and structured JSON output', () => {
    const prConfig = buildCoreConfig({ CI: 'true', HERMES_E2E_CORE_RETRIES: '0' })
    const releaseConfig = buildCoreConfig({ CI: 'true', HERMES_E2E_CORE_RETRIES: '1' })
    const localConfig = buildCoreConfig({})

    expect(prConfig.retries).toBe(0)
    expect(releaseConfig.retries).toBe(1)
    expect(localConfig.retries).toBe(0)

    expect(prConfig.maxFailures).toBe(5)
    expect(releaseConfig.maxFailures).toBe(5)
    expect(localConfig.maxFailures).toBe(0)

    for (const cfg of [prConfig, releaseConfig, localConfig]) {
      expect(cfg.forbidOnly).toBe(true)
      expect(cfg.workers).toBe(1)
      expect(cfg.fullyParallel).toBe(false)
      expect(cfg.outputDir).toBe(CORE_OUTPUT_DIR)
      expect(cfg.use?.screenshot).toBe('only-on-failure')
      expect(cfg.use?.trace).toBe('retain-on-failure')
      expect(cfg.reporter).toEqual([
        ['list'],
        ['../fail-now-reporter.ts'],
        ['./flake-reporter.ts'],
        ['json', { outputFile: CORE_RESULTS_JSON }],
        ['html', { open: 'never', outputFolder: CORE_HTML_REPORT_DIR }]
      ])
    }
  })
})
