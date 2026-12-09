import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  buildBundleMigrationCliArgs,
  filterMacBundlePidsFromPsComm,
  isDurablePayloadForPlan,
  refreshLinuxBundledGatewayService,
  rewriteSystemdBundlePayloadPaths,
  shouldAttemptSecondaryBundleHandoff
} from './bundle-launch-handoff'
import type { InstallStamp } from './install-stamp'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-handoff-'))
  tempDirs.push(dir)

  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function makeStableStamp(overrides: Partial<InstallStamp> = {}): InstallStamp {
  return {
    schemaVersion: 1,
    distribution: 'desktop-app',
    payload: 'bundled',
    source: 'build',
    tag: 'v0.25.0',
    commit: 'abc1234567890',
    commitDate: 1700000000,
    branch: 'main',
    builtAt: '2026-12-09T00:00:00Z',
    dirty: false,
    baseVersion: '0.25.0',
    displayVersion: '0.25.0',
    distance: 0,
    updateMechanism: 'electron-updater',
    ...overrides
  }
}

describe('shouldAttemptSecondaryBundleHandoff', () => {
  it('triggers on macOS Stable DMG when version differs from /Applications (upgrade or downgrade), not on same version', () => {
    const base = {
      isPackaged: true,
      installStamp: makeStableStamp(),
      platform: 'darwin' as const,
      execPath: '/Volumes/Hermes Agent/Hermes Agent.app/Contents/MacOS/Hermes Agent',
      userDataDir: '/Users/u/Library/Application Support/Hermes Agent',
      appVersion: '0.25.0',
      env: {},
      argv: ['Hermes Agent'],
      access: () => {
        throw Object.assign(new Error('read-only file system'), { code: 'EROFS' })
      },
      exists: (target: string) => target === '/Applications/Hermes Agent.app'
    }

    // Newer DMG (0.25.0 > 0.24.0) -> handoff!
    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        readBundleVersion: target => (target.startsWith('/Volumes/') ? '0.25.0' : '0.24.0')
      })
    ).toBe(true)

    // Older DMG (0.22.0 < 0.24.0) -> handoff to show downgrade warning!
    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        readBundleVersion: target => (target.startsWith('/Volumes/') ? '0.22.0' : '0.24.0')
      })
    ).toBe(true)

    // Same version (0.25.0 === 0.25.0) -> normal single-instance focus!
    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        readBundleVersion: () => '0.25.0'
      })
    ).toBe(false)

    // Canary -> never triggers!
    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        installStamp: makeStableStamp({ tag: 'v0.25.0-canary.20261209T120000Z' }),
        readBundleVersion: target => (target.startsWith('/Volumes/') ? '0.25.0' : '0.24.0')
      })
    ).toBe(false)
  })

  it('triggers on Linux Stable AppImage only when launched from a different AppImage than the lock owner', () => {
    const base = {
      isPackaged: true,
      installStamp: makeStableStamp(),
      platform: 'linux' as const,
      execPath: '/tmp/.mount_HermesNew/hermes-desktop',
      userDataDir: '/home/u/.config/hermes-desktop',
      appVersion: '0.25.0',
      env: { APPDIR: '/tmp/.mount_HermesNew', APPIMAGE: '/home/u/Downloads/Hermes-0.25.0.AppImage' },
      argv: ['hermes-desktop'],
      readLockPid: () => 4242
    }

    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        readProcessAppImage: () => '/home/u/Apps/Hermes.AppImage'
      })
    ).toBe(true)

    expect(
      shouldAttemptSecondaryBundleHandoff({
        ...base,
        readProcessAppImage: () => '/home/u/Downloads/Hermes-0.25.0.AppImage'
      })
    ).toBe(false)
  })
})

describe('refreshLinuxBundledGatewayService', () => {
  it('updates ExecStart paths pointing to an older unpacked AppImage bundle without touching unrelated services', async () => {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })

    const gatewayUnit = path.join(unitDir, 'hermes-gateway.service')
    const otherUnit = path.join(unitDir, 'other-app.service')
    const oldRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.24.0-old', 'agent-payload')
    const newRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-new', 'agent-payload')

    fs.writeFileSync(
      gatewayUnit,
      `[Service]\nExecStart=${oldRoot}/bin/hermes gateway run\nEnvironment=HERMES_RUNTIME_DIR=${oldRoot}/tools\n`,
      'utf8'
    )
    fs.writeFileSync(otherUnit, `[Service]\nExecStart=${oldRoot}/bin/something\n`, 'utf8')

    const logs: string[] = []
    await refreshLinuxBundledGatewayService(newRoot, { homeDir, env: {}, log: line => logs.push(line) })

    const updated = fs.readFileSync(gatewayUnit, 'utf8')
    expect(updated).toContain(`ExecStart=${newRoot}/bin/hermes gateway run`)
    expect(updated).toContain(`HERMES_RUNTIME_DIR=${newRoot}/tools`)
    expect(fs.readFileSync(otherUnit, 'utf8')).toContain(oldRoot)
    expect(logs.some(line => line.includes('updated systemd unit hermes-gateway.service'))).toBe(true)
  })

  it('rewrites systemd bundle payload paths containing spaces without truncating the path prefix', () => {
    const oldRoot = '/mnt/User Data/hermes/bundles/0.24.0-old/agent-payload'
    const newRoot = '/mnt/User Data/hermes/bundles/0.25.0-new/agent-payload'
    const unit = [
      '[Service]',
      `ExecStart="${oldRoot}/bin/hermes" gateway run`,
      `WorkingDirectory=${oldRoot}`,
      `Environment="HERMES_RUNTIME_DIR=${oldRoot}/tools"`,
      'Environment=OTHER_VAR=keep-me'
    ].join('\n')

    const rewritten = rewriteSystemdBundlePayloadPaths(unit, newRoot, oldRoot)
    expect(rewritten).toBe(
      [
        '[Service]',
        `ExecStart="${newRoot}/bin/hermes" gateway run`,
        `WorkingDirectory=${newRoot}`,
        `Environment="HERMES_RUNTIME_DIR=${newRoot}/tools"`,
        'Environment=OTHER_VAR=keep-me'
      ].join('\n')
    )
    expect(rewritten).not.toContain('0.24.0-old')
    expect(rewritten).not.toContain('/mnt/User /mnt/User')
  })
})

describe('filterMacBundlePidsFromPsComm', () => {
  it('matches only processes executing inside the target .app bundle and ignores argv mentions', () => {
    const psOutput = [
      '  101 /Applications/Hermes Agent.app/Contents/MacOS/Hermes Agent',
      '  102 /Applications/Hermes Agent.app/Contents/Frameworks/Hermes Agent Helper.app/Contents/MacOS/Hermes Agent Helper',
      '  202 /usr/bin/vim',
      '  303 /bin/zsh',
      '  404 /Applications/Hermes Agent.app/Contents/MacOS/Hermes Agent'
    ].join('\n')

    expect(filterMacBundlePidsFromPsComm(psOutput, '/Applications/Hermes Agent.app', 404)).toEqual([101, 102])
  })
})

describe('isDurablePayloadForPlan and buildBundleMigrationCliArgs', () => {
  it('rejects a FUSE-mount fallback path when an AppImage payload copy plan applies', () => {
    const plan = {
      appimage: '/home/u/Apps/Hermes.AppImage',
      source: '/tmp/.mount_Hermes/resources/agent-payload',
      root: '/home/u/.local/share/hermes/bundles',
      key: '0.25.0-abc'
    }

    expect(isDurablePayloadForPlan('/tmp/.mount_Hermes/resources/agent-payload', plan)).toBe(false)
    expect(isDurablePayloadForPlan('/home/u/.local/share/hermes/bundles/0.25.0-abc/agent-payload', plan)).toBe(true)
    expect(isDurablePayloadForPlan('/Applications/Hermes.app/Contents/Resources/agent-payload', null)).toBe(true)
  })

  it('builds consistent inspect and migrate CLI flag lists', () => {
    expect(
      buildBundleMigrationCliArgs('inspect', {
        runningAppPath: '/Apps/Hermes.AppImage',
        bundleVersion: '0.25.0',
        bundleCommit: 'deadbeef',
        bundleCommitDate: 1700000000
      })
    ).toEqual([
      'inspect',
      '--json',
      '--running-app-path',
      '/Apps/Hermes.AppImage',
      '--bundle-version',
      '0.25.0',
      '--bundle-commit',
      'deadbeef',
      '--bundle-commit-date',
      '1700000000'
    ])

    expect(
      buildBundleMigrationCliArgs('migrate', {
        sourceRoot: '/home/u/.hermes/hermes-agent',
        keepCheckout: true,
        forceStop: true
      })
    ).toEqual([
      'migrate',
      '--yes',
      '--json',
      '--source-root',
      '/home/u/.hermes/hermes-agent',
      '--keep-checkout',
      '--force-stop'
    ])
  })
})
