import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { removeSupersededPayloadCopy } from './appimage-payload'
import {
  buildBundleMigrationCliArgs,
  isDurablePayloadForPlan,
  isEphemeralLinuxPayloadPath,
  shouldAttemptSecondaryBundleHandoff
} from './bundle-launch-handoff'
import {
  filterMacBundlePidsFromPsComm,
  refreshLinuxBundledGatewayService,
  rewriteSystemdBundlePayloadPaths
} from './bundle-process-handoff'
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
    await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      log: line => logs.push(line)
    })

    const updated = fs.readFileSync(gatewayUnit, 'utf8')
    expect(updated).toContain(`ExecStart=${newRoot}/bin/hermes gateway run`)
    expect(updated).toContain(`HERMES_RUNTIME_DIR=${newRoot}/tools`)
    expect(fs.readFileSync(otherUnit, 'utf8')).toContain(oldRoot)
    expect(logs.some(line => line.includes('updated systemd unit hermes-gateway.service'))).toBe(true)
  })

  it('never rewrites a Canary gateway unit when upgrading Stable', async () => {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })

    const oldStable = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.24.0-stable', 'agent-payload')
    const canaryRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-canary', 'agent-payload')
    const newStable = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-stable', 'agent-payload')

    const canaryUnit = path.join(unitDir, 'hermes-gateway-canary.service')
    fs.writeFileSync(canaryUnit, `[Service]\nExecStart=${canaryRoot}/bin/hermes gateway run\n`, 'utf8')

    await refreshLinuxBundledGatewayService(newStable, {
      homeDir,
      env: {},
      previousPayloadDir: oldStable,
      log: () => undefined
    })

    expect(fs.readFileSync(canaryUnit, 'utf8')).toContain(canaryRoot)
    expect(fs.readFileSync(canaryUnit, 'utf8')).not.toContain(newStable)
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

  it('ignores detached runtimes executing from the bundle payload, such as the gateway Python', () => {
    const psOutput = [
      '  101 /Applications/Hermes Agent.app/Contents/MacOS/Hermes Agent',
      '  102 /Applications/Hermes Agent.app/Contents/Frameworks/Hermes Agent Helper (Renderer).app/Contents/MacOS/Hermes Agent Helper (Renderer)',
      '  103 /Applications/Hermes Agent.app/Contents/Frameworks/Electron Framework.framework/Versions/A/Helpers/chrome_crashpad_handler',
      ' 1357 /Applications/Hermes Agent.app/Contents/Resources/agent-payload/tools/python-3.14.9+20261021-darwin-arm64/bin/python3',
      ' 1358 /Applications/Hermes Agent.app/Contents/Resources/agent-payload/tools/uv-0.13.5-darwin-arm64/uv',
      ' 7125 /Volumes/Hermes Agent Installer/Hermes Agent.app/Contents/MacOS/Hermes Agent',
      ' 7200 /Applications/Hermes Agent.app.old/Contents/MacOS/Hermes Agent'
    ].join('\n')

    expect(filterMacBundlePidsFromPsComm(psOutput, '/Applications/Hermes Agent.app', 7125)).toEqual([101, 102, 103])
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

    expect(isDurablePayloadForPlan('/tmp/.mount_Hermes/resources/agent-payload', plan, 'linux')).toBe(false)
    expect(
      isDurablePayloadForPlan('/home/u/.local/share/hermes/bundles/0.25.0-abc/agent-payload', plan, 'linux')
    ).toBe(true)
    expect(isDurablePayloadForPlan('/Applications/Hermes.app/Contents/Resources/agent-payload', null, 'darwin')).toBe(
      true
    )

    // --appimage-extract-and-run runs from ephemeral appimage_extracted_* with plan=null -> MUST be rejected!
    expect(isEphemeralLinuxPayloadPath('/tmp/appimage_extracted_abcdef/resources/agent-payload', '/tmp')).toBe(true)
    expect(isDurablePayloadForPlan('/tmp/appimage_extracted_abcdef/resources/agent-payload', null, 'linux', '/tmp')).toBe(
      false
    )
    expect(isDurablePayloadForPlan('/opt/hermes/resources/agent-payload', null, 'linux', '/tmp')).toBe(true)
  })

  it('removeSupersededPayloadCopy removes only the superseded build and respects serviceUnitDirs', async () => {
    const homeDir = makeTempDir()
    const bundlesRoot = path.join(homeDir, 'bundles')
    const oldStableDir = path.join(bundlesRoot, '0.24.0-stable')
    const canaryDir = path.join(bundlesRoot, '0.25.0-canary')
    const newStableDir = path.join(bundlesRoot, '0.25.0-stable')
    fs.mkdirSync(path.join(oldStableDir, 'agent-payload'), { recursive: true })
    fs.mkdirSync(path.join(canaryDir, 'agent-payload'), { recursive: true })
    fs.mkdirSync(path.join(newStableDir, 'agent-payload'), { recursive: true })

    const sysUnitDir = path.join(homeDir, 'system-units')
    fs.mkdirSync(sysUnitDir, { recursive: true })
    const unitFile = path.join(sysUnitDir, 'hermes-gateway.service')
    fs.writeFileSync(unitFile, `[Service]\nExecStart=${oldStableDir}/agent-payload/bin/hermes\n`, 'utf8')

    const plan = {
      appimage: '/home/u/Apps/Hermes.AppImage',
      source: '/tmp/.mount_Hermes/resources/agent-payload',
      root: bundlesRoot,
      key: '0.25.0-stable'
    }

    // Stopped system-level gateway unit referencing oldStableDir MUST protect it from removal!
    const keptBecauseUnit = await removeSupersededPayloadCopy(
      {
        plan,
        binDir: path.join(homeDir, '.local', 'bin'),
        serviceUnitDirs: [sysUnitDir],
        livePaths: async () => [],
        log: () => undefined
      },
      '0.24.0-stable'
    )
    expect(keptBecauseUnit).toBe(false)
    expect(fs.existsSync(oldStableDir)).toBe(true)
    expect(fs.existsSync(canaryDir)).toBe(true)

    // Once no unit references oldStableDir, ONLY oldStableDir is removed; Canary stays untouched!
    fs.unlinkSync(unitFile)
    const removedOld = await removeSupersededPayloadCopy(
      {
        plan,
        binDir: path.join(homeDir, '.local', 'bin'),
        serviceUnitDirs: [sysUnitDir],
        livePaths: async () => [],
        log: () => undefined
      },
      '0.24.0-stable'
    )
    expect(removedOld).toBe(true)
    expect(fs.existsSync(oldStableDir)).toBe(false)
    expect(fs.existsSync(canaryDir)).toBe(true)
    expect(fs.existsSync(newStableDir)).toBe(true)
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
