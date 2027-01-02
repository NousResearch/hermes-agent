import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it } from 'vitest'

const { matchKnownFailure, rules } = createRequire(import.meta.url)('../tests/install/e2e-assets/known-failures.cjs')
const classifier = path.resolve(import.meta.dirname, '../tests/install/e2e-assets/known-failures.cjs')

const lockedLog = [
  'error: failed to remove file `C:/install/venv/Lib/site-packages/../../Scripts/hermes.exe`: Access is denied. (os error 5)',
  "⚠ Git update failed: Command '['uv', 'pip', 'install', '-e', '.', '--quiet']' returned non-zero exit status 2.",
].join('\n')

const base = {
  platform: 'windows', phase: 'update', commit: 'a370ab8391ca5f8de7ebbc449f05cb0df36ade7c',
  installMethod: 'installer-script', updateMethod: 'hermes-update',
  error: 'E2E ASSERTION FAILED: hermes update exited 1 (expected 0)', logs: { update: lockedLog },
}

describe('known install failures', () => {
  it('recognizes the released launcher self-lock, not generic access denied', () => {
    expect(matchKnownFailure(base)?.id).toBe('windows-launcher-self-lock')
    expect(matchKnownFailure({ ...base, logs: { update: lockedLog.replaceAll('hermes.exe', 'other.exe') } })).toBeNull()
    expect(matchKnownFailure({ ...base, logs: { update: lockedLog.replace('(os error 5)', '(os error 32)') } })).toBeNull()
  })

  it.each([
    { platform: 'linux' }, { phase: 'install' }, { commit: 'v2026.3.12' },
    { commit: 'f'.repeat(40) }, { installMethod: 'desktop-installer@latest' },
    { updateMethod: 'installer-script' }, { error: 'E2E ASSERTION FAILED: update marker cleaned up' },
    { logs: {} },
  ])('rejects a different case or missing evidence: %j', change => {
    expect(matchKnownFailure({ ...base, ...change })).toBeNull()
  })

  it('matches manual-only app updates only for the three proven July script cases', () => {
    const sample = {
      ...base, commit: '7c1a029553d87c43ecff8a3821336bc95872213b',
      updateMethod: 'hermes-desktop-app-update',
      error: 'E2E ASSERTION FAILED: app driven via captured hermes desktop spec; update completed',
      logs: { desktop: '[hermes] [updates] no staged updater; surfacing manual `hermes update` for CLI install at C:/install\n[hermes] [updates] manual: hermes update\n' },
    }

    expect(matchKnownFailure(sample)?.id).toBe('windows-july-manual-app-update')
    expect(matchKnownFailure({ ...sample, installMethod: 'desktop-installer@latest' })).toBeNull()
    expect(matchKnownFailure({ ...sample, error: 'onboarding timed out' })).toBeNull()
    expect(matchKnownFailure({ ...sample, logs: { desktop: '[updates] manual: hermes update' } })).toBeNull()
  })

  it('matches the June dmg updater refusal only on macOS from v2026.7.30 with fresh evidence', () => {
    const refusal = '2026-11-02T11:30:17.477693Z  INFO bootstrap.log: ✗ Another Hermes update is already running (PID 22416, started 6s ago). stage=update'
    const failed = '2026-11-02T11:30:17.520111Z  INFO hermes_bootstrap_lib::update: update stage stage=update state=Failed duration_ms=Some(1016) error=Some("Hermes is still running. Close all Hermes windows and try the update again.")'

    const sample = {
      platform: 'macos', phase: 'update', commit: 'cc4cab2f592e60a197e796506de9168f74baf3ea',
      installMethod: 'desktop-installer@latest', updateMethod: 'open-app-update',
      error: 'E2E ASSERTION FAILED: app-driven update exited 1; transcript above',
      logs: { bootstrap: `${refusal}\n${failed}\n` },
    }

    expect(matchKnownFailure(sample)?.id).toBe('macos-june-setup-update-self-lock')
    expect(matchKnownFailure({ ...sample, updateMethod: 'hermes-desktop-app-update' })?.id).toBe('macos-june-setup-update-self-lock')
    expect(matchKnownFailure({ ...sample, logs: { bootstrap: failed } })).toBeNull()
    expect(matchKnownFailure({ ...sample, commit: 'f'.repeat(40) })).toBeNull()
    expect(matchKnownFailure({ ...sample, platform: 'windows' })).toBeNull()
    expect(matchKnownFailure({ ...sample, updateMethod: 'hermes-update' })).toBeNull()
    expect(matchKnownFailure({ ...sample, error: 'E2E ASSERTION FAILED: app-driven update exited 2; transcript above' })).toBeNull()

    const root = mkdtempSync(path.join(os.tmpdir(), 'known-install-mac-'))

    try {
      mkdirSync(path.join(root, 'home/.hermes/logs'), { recursive: true })
      writeFileSync(path.join(root, 'shas.env'), `OLD_SHA=${sample.commit}\nOLD_REF=v2026.7.30\nTARGET_SHA=${'f'.repeat(40)}\n`)
      writeFileSync(path.join(root, 'home/.hermes/logs/bootstrap-installer.log'), sample.logs.bootstrap)
      const args = [classifier, root, sample.installMethod, sample.updateMethod, sample.error, 'macos']
      expect(spawnSync(process.execPath, args).status).toBe(0)
      expect(JSON.parse(readFileSync(path.join(root, 'known-failure.json'), 'utf8')).installRef).toBe('v2026.7.30')
      writeFileSync(path.join(root, 'home/.hermes/logs/bootstrap-installer.log'), failed)
      expect(spawnSync(process.execPath, args).status).toBe(1)
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })

  it('CLI writes a receipt and exits zero only on a confirmed match', () => {
    const root = mkdtempSync(path.join(os.tmpdir(), 'known-install-'))

    try {
      mkdirSync(path.join(root, 'logs'))
      writeFileSync(path.join(root, 'shas.json'), '\uFEFF' + JSON.stringify({ old: base.commit, current: 'f'.repeat(40), old_ref: 'v2026.3.12' }))
      writeFileSync(path.join(root, 'logs/update.log'), lockedLog)
      const args = [classifier, root, base.installMethod, base.updateMethod, base.error]
      expect(spawnSync(process.execPath, args).status).toBe(0)
      expect(JSON.parse(readFileSync(path.join(root, 'known-failure.json'), 'utf8')).id).toBe('windows-launcher-self-lock')
      writeFileSync(path.join(root, 'logs/update.log'), 'an unrelated failure')
      expect(spawnSync(process.execPath, args).status).toBe(1)
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })
})

// Real evidence from the v1.0.3 -> rc.4-v1.0.4 signed-package legs (run 49163638375, jobs
// 151238221396 x64 / 151238221383 arm64) and rc.2's x64 leg (run 49122951838, job 151128212112),
// whose harness did not collect the waiter log yet.
const v103Fixtures = path.resolve(import.meta.dirname, 'fixtures/install-known-failures/v103-packaged')
const v103Commit = '0d1146454c1f98757ec420f14ab480c29dc8367e'
const v103Error = 'Native update did not automatically relaunch the new package'

function v103Evidence(leg: string) {
  const read = (file: string) => readFileSync(path.join(v103Fixtures, leg, file), 'utf8')

  return {
    platform: 'windows', phase: 'update', commit: v103Commit,
    installMethod: 'packaged-app', updateMethod: 'open-app-update', error: v103Error,
    logs: { waiter: read('hermes-relaunch-waiter.log'), appx: read('appx-deployment-server.txt') },
    context: { oldPid: Number(read('old-pid.txt').trim()) },
  }
}

describe('v1.0.3 signed-package update installs but does not reopen', () => {
  it.each(['rc4-x64', 'rc4-arm64'])('matches the real %s leg evidence', leg => {
    expect(matchKnownFailure(v103Evidence(leg))?.id).toBe('windows-v103-package-swap-no-relaunch')
  })

  it.each([
    ['a later start commit (v1.0.4+ carries the fix)', { commit: 'f'.repeat(40) }],
    ['another install method', { installMethod: 'installer-script+desktop' }],
    ['another update method', { updateMethod: 'hermes-desktop-app-update' }],
    ['another assertion', { error: 'New packaged backend never returned HTTP 200 health' }],
    ['a reworded assertion', { error: `${v103Error} (after 10 min)` }],
    ['the macOS platform', { platform: 'macos' }],
    ['the install phase', { phase: 'install' }],
    ['a waiter started by another OLD process', { context: { oldPid: 1 } }],
    ['no OLD pid from the harness', { context: {} }],
  ])('refuses %s', (_label, change) => {
    expect(matchKnownFailure({ ...v103Evidence('rc4-x64'), ...change })).toBeNull()
  })

  it('refuses when either log lacks its signature or the waiter lived on', () => {
    const sample = v103Evidence('rc4-x64')
    const waiter = sample.logs.waiter
    const withWaiter = (text: string) => ({ ...sample, logs: { ...sample.logs, waiter: text } })

    // rc.2's harness did not collect the waiter log: AppX events alone never classify.
    const rc2Appx = readFileSync(path.join(v103Fixtures, 'rc2-x64/appx-deployment-server.txt'), 'utf8')
    expect(matchKnownFailure({ ...sample, logs: { waiter: '', appx: rc2Appx } })).toBeNull()
    expect(matchKnownFailure({ ...sample, logs: { ...sample.logs, appx: '' } })).toBeNull()
    // Another package's 0x80073D02 (rc.2 also logged Windows Terminal's) is not this one.
    expect(matchKnownFailure({ ...sample, logs: { ...sample.logs, appx: rc2Appx.split('\n').filter(line => !line.includes('HermesBundled')).join('\n') } })).toBeNull()
    // Starting from another installed version, or a different HRESULT.
    expect(matchKnownFailure(withWaiter(waiter.replaceAll('2026.8299.1770.0', '2026.8325.208.0')))).toBeNull()
    expect(matchKnownFailure(withWaiter(waiter.replaceAll('0x80073D02', '0x80073CF6')))).toBeNull()

    // A waiter that survived the forced retry tells a different story.
    for (const line of [
      'register attempt=2 options=ForceTargetApplicationShutdown hr=0x80073D02',
      'package is now 2026.8325.208.0; launching',
      'launched',
      'timed out waiting for the package version to change from 2026.8299.1770.0',
      'staged registration failed and no fallback descriptor is available',
      'the update did not install; starting Hermes again so its gateway returns',
    ]) {
      expect(matchKnownFailure(withWaiter(`${waiter}2026-12-13T21:42:41.0000000+00:00 [hermes-relaunch-czvjtA] pid=7464 ${line}\n`))).toBeNull()
    }
  })

  it('CLI classifies the signed-package work root and writes a receipt', () => {
    const root = mkdtempSync(path.join(os.tmpdir(), 'known-install-bundled-'))
    const sample = v103Evidence('rc4-arm64')

    try {
      const evidence = path.join(root, 'proof/update-evidence')
      mkdirSync(evidence, { recursive: true })
      writeFileSync(path.join(root, 'known-failure-state.json'), '\uFEFF' + JSON.stringify({ old: v103Commit, current: 'e'.repeat(40), old_ref: 'v1.0.3', old_pid: sample.context.oldPid }))
      writeFileSync(path.join(evidence, 'hermes-relaunch-waiter.log'), sample.logs.waiter)
      writeFileSync(path.join(evidence, 'Microsoft-Windows-AppXDeploymentServer_Operational.txt'), '\uFEFF' + sample.logs.appx)
      const args = [classifier, root, 'packaged-app', 'open-app-update', v103Error, 'windows-bundled']
      expect(spawnSync(process.execPath, args).status).toBe(0)
      const receipt = JSON.parse(readFileSync(path.join(root, 'known-failure.json'), 'utf8'))
      expect(receipt).toMatchObject({ id: 'windows-v103-package-swap-no-relaunch', installRef: 'v1.0.3', commit: v103Commit })
      // The harness rotates the waiter log before the click: without a fresh one nothing matches.
      rmSync(path.join(evidence, 'hermes-relaunch-waiter.log'))
      expect(spawnSync(process.execPath, args).status).toBe(1)
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })
})

it('renders known receipts as footnotes, without suppressing a red job', async () => {
  const modulePath = new URL('../scripts/sandbox/generate-e2e-matrix.mjs', import.meta.url).href
  const { renderMarkdownResults, legId } = await import(/* @vite-ignore */ modulePath)
  const name = 'windows: installer-script -> hermes-update (v2026.3.12 -> HEAD)'
  const artifacts = new Map([[`install-e2e-known-${rules[0].id}--${legId(name)}`, 42]])
  const known = renderMarkdownResults([{ name: name + ' / e2e', conclusion: 'success' }], [], artifacts)
  expect(known).toContain('0 passed, 0 failed, 1 known failures')
  expect(known).toContain('known [^1]')
  expect(known).toContain(`[^1]: **${rules[0].title}.**`)
  const failed = renderMarkdownResults([{ name: name + ' / e2e', conclusion: 'failure' }], [], artifacts)
  expect(failed).toContain('0 passed, 1 failed, 0 known failures')
  expect(failed).not.toContain('known [^1]')
  const passed = renderMarkdownResults([{ name: name + ' / e2e', conclusion: 'success' }])
  expect(passed).toContain('1 passed, 0 failed, 0 known failures')

  // The signed-package leg (install-e2e-windows-bundled.yml) uploads install-e2e-known-<id>--<leg-id>.
  const packaged = 'windows: packaged-app -> open-app-update (v1.0.3 -> HEAD)'
  const rule = rules.find((r: { id: string }) => r.id === 'windows-v103-package-swap-no-relaunch')
  const packagedArtifacts = new Map([[`install-e2e-known-${rule.id}--${legId(packaged)}`, 7]])
  const packagedKnown = renderMarkdownResults([{ name: `${packaged} / Windows packaged bundle (open-app-update)`, conclusion: 'success' }], [], packagedArtifacts)
  expect(packagedKnown).toContain('0 passed, 0 failed, 1 known failures')
  expect(packagedKnown).toContain(`[^1]: **${rule.title}.**`)
})
