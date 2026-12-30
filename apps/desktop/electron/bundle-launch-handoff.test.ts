import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { payloadCopiesRoot, removeSupersededPayloadCopy } from './appimage-payload'
import {
  buildBundleMigrationCliArgs,
  isDurablePayloadForPlan,
  isEphemeralLinuxPayloadPath,
  maybeProvisionBundledCliLinks,
  runBundleLaunchGuards,
  runSecondaryBundleHandoff,
  shouldAttemptSecondaryBundleHandoff
} from './bundle-launch-handoff'
import {
  filterMacBundlePidsFromPsComm,
  refreshLinuxBundledGatewayService,
  repairLinuxBundledGatewayService,
  rewriteSystemdBundlePayloadPaths
} from './bundle-process-handoff'
import type { InstallStamp } from './install-stamp'
import { readLinuxProcessInstallStamp } from './linux-appimage-guard'
import { bundledPayload } from './payload-backend'

vi.mock('electron', () => ({ ipcMain: { once: () => undefined } }))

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

  it('triggers on Linux Stable AppImage only when the running copy is a different build', () => {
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

    const facing = (owner: InstallStamp | null) =>
      shouldAttemptSecondaryBundleHandoff({ ...base, readProcessInstallStamp: () => owner })

    expect(facing(makeStableStamp({ tag: 'v0.24.0', commit: 'fedcba0987654', baseVersion: '0.24.0' }))).toBe(true)
    expect(facing(makeStableStamp({ tag: 'v0.26.0', commit: '0123456789abc', baseVersion: '0.26.0' }))).toBe(true)
    expect(facing(makeStableStamp())).toBe(false)
    expect(facing(makeStableStamp({ tag: null, commit: 'fedcba0987654', payload: 'bootstrap' }))).toBe(false)
    expect(facing(makeStableStamp({ tag: 'v0.24.0', builtAt: null }))).toBe(false)
    expect(facing(null)).toBe(false)
  })
})

describe.skipIf(process.platform !== 'linux')('readLinuxProcessInstallStamp', () => {
  it('names the build a live process runs even when its environment is blank', async () => {
    const mount = makeTempDir()
    const stamp = makeStableStamp({ tag: 'v0.24.0' })
    fs.mkdirSync(path.join(mount, 'resources'))
    fs.writeFileSync(path.join(mount, 'resources', 'install-stamp.json'), JSON.stringify(stamp))
    fs.copyFileSync(process.execPath, path.join(mount, 'Hermes Agent'))
    fs.chmodSync(path.join(mount, 'Hermes Agent'), 0o755)
    const owner = spawn(path.join(mount, 'Hermes Agent'), ['-e', 'setInterval(() => {}, 1000)'], {
      env: {},
      stdio: 'ignore'
    })
    await once(owner, 'spawn')

    try {
      expect(readLinuxProcessInstallStamp(owner.pid!)).toEqual(stamp)
    } finally {
      owner.kill('SIGKILL')
      await once(owner, 'exit')
    }

    expect(readLinuxProcessInstallStamp(process.pid)).toBeNull()
    expect(readLinuxProcessInstallStamp(0)).toBeNull()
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
      reloadDaemon: async () => undefined,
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
    expect(isDurablePayloadForPlan('/home/u/.local/share/hermes/bundles/0.25.0-abc/agent-payload', plan, 'linux')).toBe(
      true
    )
    expect(isDurablePayloadForPlan('/Applications/Hermes.app/Contents/Resources/agent-payload', null, 'darwin')).toBe(
      true
    )

    // --appimage-extract-and-run runs from ephemeral appimage_extracted_* with plan=null -> MUST be rejected!
    expect(isEphemeralLinuxPayloadPath('/tmp/appimage_extracted_abcdef/resources/agent-payload', '/tmp')).toBe(true)
    expect(
      isDurablePayloadForPlan('/tmp/appimage_extracted_abcdef/resources/agent-payload', null, 'linux', '/tmp')
    ).toBe(false)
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

  it('inspects without passing migration flags', () => {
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
  })

  it('keeps the source folder both on the first switch and after confirming a force-stop', () => {
    const sourceRoot = '/home/u/.hermes/hermes-agent'
    const args = buildBundleMigrationCliArgs('migrate', { sourceRoot, forceStop: false })
    const keep = ['migrate', '--yes', '--json', '--source-root', sourceRoot, '--keep-checkout']
    expect(args).toEqual([...keep, '--require-compatible'])
    expect(buildBundleMigrationCliArgs('migrate', { sourceRoot, allowDowngrade: true })).toEqual([
      ...keep,
      '--confirmed-downgrade'
    ])
    expect(buildBundleMigrationCliArgs('migrate', { sourceRoot, forceStop: true })).toEqual([...args, '--force-stop'])
  })

  it('builds a limited launcher repair invocation without a source root or force-stop', () => {
    expect(
      buildBundleMigrationCliArgs('migrate', {
        sourceRoot: '/home/u/.hermes/hermes-agent',
        runningAppPath: 'C:\\Program Files\\Hermes\\Hermes.exe',
        forceStop: true,
        repairDanglingShims: true
      })
    ).toEqual([
      'migrate',
      '--yes',
      '--json',
      '--running-app-path',
      'C:\\Program Files\\Hermes\\Hermes.exe',
      '--keep-checkout',
      '--repair-dangling-shims'
    ])
    expect(buildBundleMigrationCliArgs('inspect', { repairDanglingShims: true })).toEqual(['inspect', '--json'])
  })
})

// Shape `hermes gateway install` writes on a Linux bundled payload: the private launcher it publishes
// inside that payload's checkout (`<payload>/hermes-agent/.hermes/bin/hermes`), never shipped in an AppImage.
function privateLauncherUnit(root: string, args = '"gateway" "run"'): string {
  const exe = `${root}/hermes-agent/.hermes/bin/hermes`

  return [
    '[Service]',
    'Type=simple',
    `ExecStart="${exe}" ${args}`,
    'WorkingDirectory=/home/u/.hermes',
    'Environment="HERMES_HOME=/home/u/.hermes"',
    'ExecReload=/bin/kill -USR1 $MAINPID',
    `ExecStop=-"${exe}" "--run-module" "gateway.systemd_stop_mark"`,
    `ExecStopPost=-"${exe}" "--run-module" "gateway.cgroup_cleanup"`,
    'TimeoutStopSec=70',
    ''
  ].join('\n')
}

function shippedLauncher(root: string, { runModule = true }: { runModule?: boolean } = {}): string {
  const launcher = path.join(root, 'bin', 'hermes')
  fs.mkdirSync(path.dirname(launcher), { recursive: true })
  // Mirrors scripts/build/launchers.py posix_launcher's --run-module switch.
  const body = runModule
    ? '#!/usr/bin/env bash\nset -eu\nif [ "${1-}" = --run-module ]; then\n    module=$2\nfi\nexec python -P -c x "$@"\n'
    : '#!/usr/bin/env bash\nset -eu\nexec python -P -c x "$@"\n'
  fs.writeFileSync(launcher, body, { mode: 0o755 })

  return launcher
}

function stableStampAt(root: string): void {
  fs.mkdirSync(root, { recursive: true })
  fs.writeFileSync(path.join(path.dirname(root), 'install-stamp.json'), JSON.stringify(makeStableStamp()))
}

describe('refreshLinuxBundledGatewayService private launcher (install-time generated)', () => {
  function setup(bundlesBase = path.join('.local', 'share', 'hermes', 'bundles')) {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const bundles = path.join(homeDir, bundlesBase)
    const oldRoot = path.join(bundles, '1.0.2-750c82d8c6ea-2026-12-11T051331.937Z', 'agent-payload')
    const newRoot = path.join(bundles, '1.0.3-8d492ce4c800-2026-12-12T000929.836Z', 'agent-payload')
    stableStampAt(oldRoot)
    stableStampAt(newRoot)
    // The old payload still holds the private launcher its `gateway install` generated.
    fs.mkdirSync(path.join(oldRoot, 'hermes-agent', '.hermes', 'bin'), { recursive: true })
    fs.writeFileSync(path.join(oldRoot, 'hermes-agent', '.hermes', 'bin', 'hermes'), '#!/bin/sh\n', { mode: 0o755 })

    return { homeDir, unitDir, oldRoot, newRoot, unit: path.join(unitDir, 'hermes-gateway.service') }
  }

  it('points every Exec line at the shipped bin/hermes when the new payload has no private launcher', async () => {
    const { homeDir, oldRoot, newRoot, unit } = setup()
    shippedLauncher(newRoot)
    fs.writeFileSync(unit, privateLauncherUnit(oldRoot), 'utf8')
    let reloads = 0

    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => {
        reloads += 1
      },
      log: () => undefined
    })

    expect(ok).toBe(true)
    expect(reloads).toBe(1)
    expect(fs.readFileSync(unit, 'utf8')).toBe(
      privateLauncherUnit(newRoot).replaceAll(`${newRoot}/hermes-agent/.hermes/bin/hermes`, `${newRoot}/bin/hermes`)
    )
  })

  it('keeps profile arguments and handles XDG_CONFIG_HOME and bundle paths with spaces', async () => {
    const { homeDir, oldRoot, newRoot } = setup(path.join('My Data', 'hermes', 'bundles'))
    const xdg = path.join(homeDir, 'xdg config')
    const unitDir = path.join(xdg, 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const unit = path.join(unitDir, 'hermes-gateway-work.service')
    shippedLauncher(newRoot)
    fs.writeFileSync(unit, privateLauncherUnit(oldRoot, '"--profile" "work" "gateway" "run"'), 'utf8')

    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: { XDG_CONFIG_HOME: xdg },
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => undefined,
      log: () => undefined
    })

    const text = fs.readFileSync(unit, 'utf8')
    expect(ok).toBe(true)
    expect(text).toContain(`ExecStart="${newRoot}/bin/hermes" "--profile" "work" "gateway" "run"`)
    expect(text).toContain(`ExecStop=-"${newRoot}/bin/hermes" "--run-module" "gateway.systemd_stop_mark"`)
    expect(text).toContain(`ExecStopPost=-"${newRoot}/bin/hermes" "--run-module" "gateway.cgroup_cleanup"`)
    expect(text).not.toContain('.hermes/bin/hermes')
    expect(text).not.toContain('1.0.2-')
  })

  it('keeps a private launcher the new payload really has', async () => {
    const { homeDir, oldRoot, newRoot, unit } = setup()
    shippedLauncher(newRoot)
    fs.mkdirSync(path.join(newRoot, 'hermes-agent', '.hermes', 'bin'), { recursive: true })
    fs.writeFileSync(path.join(newRoot, 'hermes-agent', '.hermes', 'bin', 'hermes'), '#!/bin/sh\n', { mode: 0o755 })
    fs.writeFileSync(unit, privateLauncherUnit(oldRoot), 'utf8')

    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => undefined,
      log: () => undefined
    })

    expect(ok).toBe(true)
    expect(fs.readFileSync(unit, 'utf8')).toBe(privateLauncherUnit(newRoot))
  })

  it('reports failure and leaves the working unit alone when the new payload ships no bin/hermes', async () => {
    const { homeDir, oldRoot, newRoot, unit } = setup()
    fs.writeFileSync(unit, privateLauncherUnit(oldRoot), 'utf8')
    let reloads = 0

    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => {
        reloads += 1
      },
      log: () => undefined
    })

    expect(ok).toBe(false)
    expect(reloads).toBe(0)
    expect(fs.readFileSync(unit, 'utf8')).toBe(privateLauncherUnit(oldRoot))
  })

  it('accepts the generated POSIX launcher with bare or quoted --run-module', async () => {
    const generated = execFileSync(
      process.env.HERMES_TEST_PYTHON || 'python3',
      [
        '-B',
        '-c',
        "from launchers import posix_launcher; print(posix_launcher('hermes', 'hermes_cli.main:main', python='python', repo='repo', site='site', target='linux'))"
      ],
      { cwd: path.resolve(__dirname, '../../../scripts/build'), encoding: 'utf8' }
    )

    for (const token of ['--run-module', '"--run-module"', "'--run-module'"]) {
      const { homeDir, oldRoot, newRoot, unit } = setup()
      fs.writeFileSync(shippedLauncher(newRoot), generated.replace('--run-module', token))
      fs.writeFileSync(unit, privateLauncherUnit(oldRoot))
      const ok = await refreshLinuxBundledGatewayService(newRoot, {
        homeDir,
        env: {},
        previousPayloadDir: oldRoot,
        reloadDaemon: async () => undefined,
        log: () => undefined
      })

      expect(ok, token).toBe(true)
    }
  })

  it('reports failure when the shipped launcher cannot run the unit --run-module stop hooks', async () => {
    const { homeDir, oldRoot, newRoot, unit } = setup()
    shippedLauncher(newRoot, { runModule: false })
    fs.writeFileSync(unit, privateLauncherUnit(oldRoot), 'utf8')

    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => undefined,
      log: () => undefined
    })

    expect(ok).toBe(false)
    expect(fs.readFileSync(unit, 'utf8')).toBe(privateLauncherUnit(oldRoot))
  })
})

describe('repairLinuxBundledGatewayService (already-broken upgraded install)', () => {
  it('repairs a unit an earlier upgrade broke without moving another Stable payload', async () => {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const newRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '1.0.3-new', 'agent-payload')
    const otherRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '1.0.2-old', 'agent-payload')
    stableStampAt(newRoot)
    stableStampAt(otherRoot)
    shippedLauncher(newRoot)
    const unit = path.join(unitDir, 'hermes-gateway.service')
    const unrelated = path.join(unitDir, 'hermes-gateway-other.service')
    fs.writeFileSync(unit, privateLauncherUnit(newRoot), 'utf8')
    fs.writeFileSync(unrelated, privateLauncherUnit(otherRoot), 'utf8')
    let reloads = 0

    const ok = await repairLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      reloadDaemon: async () => {
        reloads += 1
      },
      log: () => undefined
    })

    expect(ok).toBe(true)
    expect(reloads).toBe(1)
    expect(fs.readFileSync(unit, 'utf8')).toBe(
      privateLauncherUnit(newRoot).replaceAll(`${newRoot}/hermes-agent/.hermes/bin/hermes`, `${newRoot}/bin/hermes`)
    )
    // Repair never moves another payload's unit (no broad path migration on a normal launch).
    expect(fs.readFileSync(unrelated, 'utf8')).toBe(privateLauncherUnit(otherRoot))
  })

  it('does nothing for a healthy unit', async () => {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const root = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '1.0.3-new', 'agent-payload')
    stableStampAt(root)
    shippedLauncher(root)
    const unit = path.join(unitDir, 'hermes-gateway.service')
    const healthy = `[Service]\nExecStart="${root}/bin/hermes" "gateway" "run"\n`
    fs.writeFileSync(unit, healthy, 'utf8')
    let reloads = 0

    const ok = await repairLinuxBundledGatewayService(root, {
      homeDir,
      env: {},
      reloadDaemon: async () => {
        reloads += 1
      },
      log: () => undefined
    })

    expect(ok).toBe(true)
    expect(reloads).toBe(0)
    expect(fs.readFileSync(unit, 'utf8')).toBe(healthy)
  })
})

describe('refreshLinuxBundledGatewayService failed daemon-reload stays retryable', () => {
  function setup() {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const bundles = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldRoot = path.join(bundles, '1.0.2-old', 'agent-payload')
    const newRoot = path.join(bundles, '1.0.3-new', 'agent-payload')
    stableStampAt(oldRoot)
    stableStampAt(newRoot)
    shippedLauncher(newRoot)
    const units = ['hermes-gateway.service', 'hermes-gateway-work.service'].map(name => path.join(unitDir, name))
    const before = [privateLauncherUnit(oldRoot), privateLauncherUnit(oldRoot, '"--profile" "work" "gateway" "run"')]
    units.forEach((unit, i) => fs.writeFileSync(unit, before[i], 'utf8'))
    const fixed = (text: string) =>
      text
        .replaceAll(oldRoot, newRoot)
        .replaceAll(`${newRoot}/hermes-agent/.hermes/bin/hermes`, `${newRoot}/bin/hermes`)

    return { homeDir, unitDir, oldRoot, newRoot, units, before, fixed }
  }

  afterEach(() => vi.restoreAllMocks())

  it('restores every rewritten unit on failure, then the next launch rewrites and reloads', async () => {
    const { homeDir, oldRoot, newRoot, units, before, fixed } = setup()
    let fail = true
    let reloads = 0
    // What systemd holds: only updated by a successful daemon-reload.
    let loaded = units.map(unit => fs.readFileSync(unit, 'utf8'))

    const run = () =>
      refreshLinuxBundledGatewayService(newRoot, {
        homeDir,
        env: {},
        previousPayloadDir: oldRoot,
        reloadDaemon: async () => {
          reloads += 1

          if (fail) {
            throw new Error('Failed to connect to bus')
          }

          loaded = units.map(unit => fs.readFileSync(unit, 'utf8'))
        },
        log: () => undefined
      })

    expect(await run()).toBe(false)
    expect(reloads).toBe(2)
    expect(units.map(unit => fs.readFileSync(unit, 'utf8'))).toEqual(before)
    expect(units.map(unit => fs.readFileSync(unit, 'utf8'))).toEqual(loaded)

    fail = false
    reloads = 0
    expect(await run()).toBe(true)
    expect(reloads).toBe(1)
    expect(units.map(unit => fs.readFileSync(unit, 'utf8'))).toEqual(before.map(fixed))
    expect(units.map(unit => fs.readFileSync(unit, 'utf8'))).toEqual(loaded)
  })

  it('keeps an active-build repair retryable after a failed reload', async () => {
    const { homeDir, newRoot, units } = setup()
    const broken = privateLauncherUnit(newRoot)
    fs.writeFileSync(units[0], broken, 'utf8')
    fs.rmSync(units[1])
    let fail = true
    let reloads = 0

    const run = () =>
      repairLinuxBundledGatewayService(newRoot, {
        homeDir,
        env: {},
        reloadDaemon: async () => {
          reloads += 1

          if (fail) {
            throw new Error('Failed to connect to bus')
          }
        },
        log: () => undefined
      })

    expect(await run()).toBe(false)
    expect(fs.readFileSync(units[0], 'utf8')).toBe(broken)
    fail = false
    reloads = 0
    expect(await run()).toBe(true)
    expect(reloads).toBe(1)
    expect(fs.readFileSync(units[0], 'utf8')).toBe(
      broken.replaceAll(`${newRoot}/hermes-agent/.hermes/bin/hermes`, `${newRoot}/bin/hermes`)
    )
  })

  it.each(['replacement', 'trailing directive deletion'])(
    'preserves a %s during failed reload while restoring the untouched unit',
    async edit => {
      const { homeDir, oldRoot, newRoot, units, before, fixed } = setup()
      const userEdit =
        edit === 'replacement'
          ? '[Service]\nExecStart=/usr/local/bin/hermes gateway run\n'
          : fixed(before[1]).replace('TimeoutStopSec=70\n', '')

      const ok = await refreshLinuxBundledGatewayService(newRoot, {
        homeDir,
        env: {},
        previousPayloadDir: oldRoot,
        reloadDaemon: async () => {
          fs.writeFileSync(units[1], userEdit, 'utf8')
          throw new Error('Failed to connect to bus')
        },
        log: () => undefined
      })

      expect(ok).toBe(false)
      expect(fs.readFileSync(units[0], 'utf8')).toBe(before[0])
      expect(fs.readFileSync(units[1], 'utf8')).toBe(userEdit)
    }
  )

  function failMidWrite(unit: string, text: string) {
    const realWriteFile = fs.promises.writeFile.bind(fs.promises)
    const observed: string[] = []
    vi.spyOn(fs.promises, 'writeFile').mockImplementation((async (file, data, options) => {
      if (data === text) {
        await realWriteFile(file, text.slice(0, 40), options)
        observed.push(fs.readFileSync(unit, 'utf8'))
        throw Object.assign(new Error('ENOSPC: no space left on device'), { code: 'ENOSPC' })
      }

      return realWriteFile(file, data, options)
    }) as typeof fs.promises.writeFile)

    return observed
  }

  it('keeps the complete rewrite when rollback hits ENOSPC', async () => {
    const { homeDir, unitDir, oldRoot, newRoot, units, before, fixed } = setup()
    const observed = failMidWrite(units[1], before[1])
    const log = vi.fn()
    const ok = await refreshLinuxBundledGatewayService(newRoot, {
      homeDir,
      env: {},
      previousPayloadDir: oldRoot,
      reloadDaemon: async () => {
        throw new Error('bus unavailable')
      },
      log
    })

    expect(ok).toBe(false)
    expect(fs.readFileSync(units[0], 'utf8')).toBe(before[0])
    expect(fs.readFileSync(units[1], 'utf8')).toBe(fixed(before[1]))
    expect(observed).toEqual([fixed(before[1])])
    expect(log).toHaveBeenCalledWith(
      expect.stringMatching(/could not restore systemd unit hermes-gateway-work.service: .*ENOSPC/)
    )
    expect(fs.readdirSync(unitDir).sort()).toEqual(units.map(unit => path.basename(unit)).sort())
  })

  it('keeps the original unit intact during ENOSPC and retries the rewrite next launch', async () => {
    const { homeDir, unitDir, oldRoot, newRoot, units, before, fixed } = setup()
    const observed = failMidWrite(units[1], fixed(before[1]))
    let reloads = 0
    const run = () =>
      refreshLinuxBundledGatewayService(newRoot, {
        homeDir,
        env: {},
        previousPayloadDir: oldRoot,
        reloadDaemon: async () => {
          reloads += 1
        },
        log: () => undefined
      })

    expect(await run()).toBe(false)
    expect(reloads).toBe(1)
    expect(fs.readFileSync(units[0], 'utf8')).toBe(fixed(before[0]))
    expect(observed).toEqual([before[1]])
    expect(fs.readFileSync(units[1], 'utf8')).toBe(before[1])
    expect(fs.readdirSync(unitDir).sort()).toEqual(units.map(unit => path.basename(unit)).sort())

    vi.restoreAllMocks()
    reloads = 0
    expect(await run()).toBe(true)
    expect(reloads).toBe(1)
    expect(fs.readFileSync(units[1], 'utf8')).toBe(fixed(before[1]))
  })
})

describe('private launcher retarget touches only the executable field', () => {
  function setup() {
    const homeDir = makeTempDir()
    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const root = path.join(homeDir, 'My Data', 'hermes', 'bundles', '1.0.3-new', 'agent-payload')
    stableStampAt(root)
    shippedLauncher(root)

    return { homeDir, unitDir, root, priv: `${root}/hermes-agent/.hermes/bin/hermes`, pub: `${root}/bin/hermes` }
  }

  async function repair(homeDir: string, root: string) {
    let reloads = 0
    const ok = await repairLinuxBundledGatewayService(root, {
      homeDir,
      env: {},
      reloadDaemon: async () => {
        reloads += 1
      },
      log: () => undefined
    })

    return { ok, reloads }
  }

  it('never rewrites the private path as an argument of another executable, and skips the reload', async () => {
    const { homeDir, unitDir, root, priv } = setup()
    const unit = path.join(unitDir, 'hermes-gateway.service')
    const text = [
      '[Service]',
      'ExecStart=/usr/local/bin/hermes gateway run',
      `ExecStartPre=/usr/bin/test ! -e "${priv}"`,
      `ExecStartPost=-/usr/bin/echo ${priv} "${priv}"`,
      ''
    ].join('\n')
    fs.writeFileSync(unit, text, 'utf8')

    expect(await repair(homeDir, root)).toEqual({ ok: true, reloads: 0 })
    expect(fs.readFileSync(unit, 'utf8')).toBe(text)
  })

  it('retargets only the executable and keeps the same private path repeated as an argument', async () => {
    const { homeDir, unitDir, root, priv, pub } = setup()
    const unit = path.join(unitDir, 'hermes-gateway-work.service')
    const other = path.join(unitDir, 'unrelated.service')
    const otherText = `[Service]\nExecStart="${priv}" "gateway" "run"\n`
    fs.writeFileSync(other, otherText, 'utf8')
    const line = (exe: string) =>
      [
        '[Service]',
        `ExecStart="${exe}" "--profile" "work" "gateway" "run" "${priv}"`,
        `ExecStop=-"${exe}" "--run-module" "gateway.systemd_stop_mark"`,
        `ExecStopPost=-${exe} --run-module gateway.cgroup_cleanup ${priv}`,
        ''
      ].join('\n')
    fs.writeFileSync(unit, line(priv), 'utf8')

    expect(await repair(homeDir, root)).toEqual({ ok: true, reloads: 1 })
    expect(fs.readFileSync(unit, 'utf8')).toBe(line(pub))
    expect(fs.readFileSync(other, 'utf8')).toBe(otherText)
  })
})

describe('bundle-launch-handoff D7b state-compat wiring', () => {
  it.skipIf(process.platform === 'win32')(
    'maybeProvisionBundledCliLinks preserves an existing bundled CLI link when checkStateCompat blocks and skips the check on fresh or identical links',
    async () => {
      const root = makeTempDir()
      const binDir = path.join(root, 'bin')
      fs.mkdirSync(binDir, { recursive: true })
      const oldCmd = path.join(root, 'store', '0.24.0-a', 'agent-payload', 'bin', 'hermes')
      const newCmd = path.join(root, 'store', '0.25.0-b', 'agent-payload', 'bin', 'hermes')
      fs.mkdirSync(path.dirname(oldCmd), { recursive: true })
      fs.mkdirSync(path.dirname(newCmd), { recursive: true })
      fs.writeFileSync(oldCmd, '#!/bin/sh\n', { mode: 0o755 })
      fs.writeFileSync(newCmd, '#!/bin/sh\n', { mode: 0o755 })
      fs.writeFileSync(path.join(root, 'store', '0.24.0-a', 'agent-payload', 'install-stamp.json'), '{"tag":"v0.24.0"}')
      fs.writeFileSync(path.join(root, 'store', '0.25.0-b', 'agent-payload', 'install-stamp.json'), '{"tag":"v0.25.0"}')

      const payload = {
        root: path.join(root, 'store', '0.25.0-b', 'agent-payload'),
        commands: { hermes: newCmd },
        shim: newCmd,
        repoDir: path.join(root, 'store', '0.25.0-b', 'agent-payload', 'hermes-agent'),
        toolsDir: path.join(root, 'store', '0.25.0-b', 'agent-payload', 'tools'),
        storePython: path.join(root, 'store', '0.25.0-b', 'agent-payload', 'tools', 'python3'),
        sitePackages: path.join(root, 'store', '0.25.0-b', 'agent-payload', 'site-packages')
      }
      const logs: string[] = []
      const link = path.join(binDir, 'hermes')
      fs.symlinkSync(oldCmd, link)

      // Blocked switch keeps oldCmd symlink intact.
      const blockedCompat = {
        ok: false as const,
        stopClass: 'incompatible_saved_state' as const,
        status: 'incompatible_upgrade',
        reason: 'blocked',
        explanation: { message: 'Hermes kept your install', detail: 'detail' },
        blockedProfiles: []
      }
      const blocked = await maybeProvisionBundledCliLinks(payload, false, line => logs.push(line), {
        binDir,
        hermesHome: path.join(root, '.hermes'),
        checkStateCompat: async () => blockedCompat
      })
      expect(blocked).toMatchObject({ ok: false, stopClass: 'incompatible_saved_state' })
      expect(fs.readlinkSync(link)).toBe(oldCmd)

      // A transient readlink error during inspection still gates before provisionCliLinks retries.
      const realReadlink = fs.readlinkSync
      const readlinkSpy = vi.spyOn(fs, 'readlinkSync').mockImplementationOnce(() => {
        throw Object.assign(new Error('transient EIO'), { code: 'EIO' })
      })
      try {
        const transientCheck = vi.fn(async () => blockedCompat)
        const transientRes = await maybeProvisionBundledCliLinks(payload, false, line => logs.push(line), {
          binDir,
          hermesHome: path.join(root, '.hermes'),
          checkStateCompat: transientCheck
        })
        expect(readlinkSpy).toHaveBeenCalledTimes(1)
        expect(transientCheck).toHaveBeenCalledTimes(1)
        expect(transientRes).toMatchObject({ ok: false, stopClass: 'incompatible_saved_state' })
        expect(realReadlink(link)).toBe(oldCmd)
      } finally {
        readlinkSpy.mockRestore()
      }

      // Missing hermesHome without custom checker fails closed.
      const unverified = await maybeProvisionBundledCliLinks(payload, false, line => logs.push(line), { binDir })
      expect(unverified).toMatchObject({ ok: false, stopClass: 'state_compat_unverified' })
      expect(fs.readlinkSync(link)).toBe(oldCmd)

      // Compatible switch replaces the link.
      const allowed = await maybeProvisionBundledCliLinks(payload, false, line => logs.push(line), {
        binDir,
        hermesHome: path.join(root, '.hermes'),
        checkStateCompat: async () => ({
          ok: true,
          status: 'compatible',
          targetVersion: '0.25.0',
          profilesChecked: 1,
          reason: 'ok'
        })
      })
      expect(allowed).toBeNull()
      expect(fs.readlinkSync(link)).toBe(newCmd)

      // Already pointing at newCmd: does not invoke checkStateCompat again.
      const spy = vi.fn()
      expect(
        await maybeProvisionBundledCliLinks(payload, false, line => logs.push(line), {
          binDir,
          hermesHome: path.join(root, '.hermes'),
          checkStateCompat: spy
        })
      ).toBeNull()
      expect(spy).not.toHaveBeenCalled()
    }
  )

  it.skipIf(process.platform !== 'linux')(
    'runBundleLaunchGuards exits and stops startup when Linux AppImage state-compat blocks',
    async () => {
      const root = makeTempDir()
      const appDir = path.dirname(process.execPath)
      const origEnv = {
        APPDIR: process.env.APPDIR,
        APPIMAGE: process.env.APPIMAGE,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP,
        XDG_DATA_HOME: process.env.XDG_DATA_HOME,
        CI: process.env.CI,
        GITHUB_ACTIONS: process.env.GITHUB_ACTIONS,
        HERMES_DESKTOP_SKIP_QUIT_CONFIRM: process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM,
        HERMES_DESKTOP_USER_DATA_DIR: process.env.HERMES_DESKTOP_USER_DATA_DIR
      }
      const xdg = path.join(root, 'xdg')
      const storeRoot = payloadCopiesRoot({ ...process.env, XDG_DATA_HOME: xdg }, os.homedir())
      const oldAppImage = path.join(root, 'Hermes-0.24.0.AppImage')
      fs.writeFileSync(oldAppImage, 'old')
      fs.mkdirSync(path.join(storeRoot, '0.24.0-old', 'agent-payload'), { recursive: true })
      fs.writeFileSync(
        path.join(storeRoot, '0.24.0-old', 'complete.json'),
        JSON.stringify({
          key: '0.24.0-old',
          version: '0.24.0',
          appImagePath: oldAppImage,
          channel: 'stable'
        })
      )
      process.env.APPDIR = appDir
      process.env.APPIMAGE = path.join(root, 'Hermes-0.25.0.AppImage')
      process.env.XDG_DATA_HOME = xdg
      delete process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP
      delete process.env.CI
      delete process.env.GITHUB_ACTIONS
      delete process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM
      delete process.env.HERMES_DESKTOP_USER_DATA_DIR

      try {
        const exit = vi.fn()
        const showMessageBox = vi.fn(async () => ({ response: 0, checkboxChecked: false }))
        const res = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: {
            schemaVersion: 1,
            distribution: 'desktop-app',
            payload: 'bundled',
            source: 'build',
            tag: 'v0.25.0',
            commit: 'abc1234',
            commitDate: 1700000000,
            branch: 'main',
            builtAt: '2026-12-20T00:00:00Z',
            dirty: false,
            baseVersion: '0.25.0',
            displayVersion: '0.25.0',
            distance: 0,
            updateMechanism: 'electron-updater',
            runtime: {
              repoDir: 'hermes-agent',
              toolsDir: 'tools',
              storePython: 'tools/python/bin/python3',
              sitePackages: 'venv/lib/python3/site-packages',
              commands: { hermes: 'bin/hermes' }
            }
          },
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => ({
            ok: false,
            stopClass: 'incompatible_saved_state',
            status: 'incompatible_upgrade',
            reason: 'blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }),
          log: () => undefined
        })
        expect(res.shouldStopStartup).toBe(true)
        expect(res.suppressCliProvision).toBe(true)
        expect(res.linuxGuardResult).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        expect(exit).toHaveBeenCalledWith(0)

        // Rollback backup stays untouched when a launch guard blocks startup, and is cleared when startup proceeds.
        const backupName = '.Hermes-0.24.0.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
        const backupPath = path.join(root, backupName)
        const markerPath = `${backupPath}.rollback-requested`
        const makePendingDialog = () => {
          let dismiss!: () => void
          let onShown!: () => void
          const shown = new Promise<void>(resolve => {
            onShown = resolve
          })
          const show = vi.fn(
            () =>
              new Promise<{ response: number; checkboxChecked: boolean }>(resolve => {
                dismiss = () => resolve({ response: 0, checkboxChecked: false })
                onShown()
              })
          )

          return { dialog: { showMessageBox: show } as never, shown, dismiss: () => dismiss() }
        }
        fs.writeFileSync(backupPath, 'backup')
        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
        process.env.APPIMAGE = oldAppImage

        const primaryDlg = makePendingDialog()
        const exitBeforePrimary = exit.mock.calls.length
        const blockedPromise = runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: primaryDlg.dialog,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: {
            schemaVersion: 1,
            distribution: 'desktop-app',
            payload: 'bundled',
            source: 'build',
            tag: 'v0.25.0',
            commit: 'abc1234',
            commitDate: 1700000000,
            branch: 'main',
            builtAt: '2026-12-20T00:00:00Z',
            dirty: false,
            baseVersion: '0.25.0',
            displayVersion: '0.25.0',
            distance: 0,
            updateMechanism: 'electron-updater'
          },
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => ({
            ok: false,
            stopClass: 'incompatible_saved_state',
            status: 'incompatible_upgrade',
            reason: 'blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }),
          log: () => undefined
        })
        await primaryDlg.shown
        expect(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile()).toBe(true)
        expect(exit).toHaveBeenCalledTimes(exitBeforePrimary)
        expect(process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP).toBe(backupName)
        primaryDlg.dismiss()
        const blockedRes = await blockedPromise
        expect(blockedRes.shouldStopStartup).toBe(true)
        expect(exit).toHaveBeenLastCalledWith(4)
        expect(fs.existsSync(backupPath)).toBe(true)
        fs.rmSync(markerPath, { force: true })

        // Empty rollback env var counts as unsupervised, creates no marker, and still exits 0.
        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = ''
        const emptyEnvRes = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: makeStableStamp(),
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => ({
            ok: false,
            stopClass: 'incompatible_saved_state',
            status: 'incompatible_upgrade',
            reason: 'blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }),
          log: () => undefined
        })
        expect(emptyEnvRes.shouldStopStartup).toBe(true)
        expect(exit).toHaveBeenLastCalledWith(0)
        expect(fs.existsSync(markerPath)).toBe(false)

        // Non-state-compat refusal (downgrade-refused) creates no marker and stays exit 0 even when supervised.
        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
        const downgradeRes = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.23.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: makeStableStamp({ tag: 'v0.23.0', baseVersion: '0.23.0', displayVersion: '0.23.0' }),
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => ({
            ok: true,
            status: 'compatible',
            targetVersion: '0.23.0',
            profilesChecked: 1,
            reason: 'ok'
          }),
          log: () => undefined
        })
        expect(downgradeRes.linuxGuardResult).toMatchObject({ action: 'exit', reason: 'downgrade-refused' })
        expect(exit).toHaveBeenLastCalledWith(0)
        expect(fs.existsSync(backupPath)).toBe(true)
        expect(fs.existsSync(markerPath)).toBe(false)

        // Secondary Linux handoff writes marker before dialog and exits 4 only when supervised and blocked.
        const blockedCompat = {
          ok: false as const,
          stopClass: 'incompatible_saved_state' as const,
          status: 'incompatible_upgrade',
          reason: 'blocked',
          explanation: { message: 'Hermes kept your install', detail: 'detail' },
          blockedProfiles: []
        }
        const secondaryDlg = makePendingDialog()
        const exitBeforeSecondary = exit.mock.calls.length
        const secondaryPromise = runSecondaryBundleHandoff({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: secondaryDlg.dialog,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: makeStableStamp(),
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => blockedCompat,
          log: () => undefined
        })
        await secondaryDlg.shown
        expect(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile()).toBe(true)
        expect(exit).toHaveBeenCalledTimes(exitBeforeSecondary)
        secondaryDlg.dismiss()
        await secondaryPromise
        expect(exit).toHaveBeenLastCalledWith(4)
        fs.rmSync(markerPath, { force: true })

        delete process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP
        await runSecondaryBundleHandoff({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: makeStableStamp(),
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          checkStateCompat: async () => blockedCompat,
          log: () => undefined
        })
        expect(exit).toHaveBeenLastCalledWith(0)
        expect(fs.existsSync(markerPath)).toBe(false)

        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
        fs.writeFileSync(markerPath, '')
        const exitCountBeforeOk = exit.mock.calls.length
        const okRes = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: false,
          installStamp: null,
          hermesHome: path.join(root, '.hermes'),
          resourcesPath: path.join(root, 'resources'),
          log: () => undefined
        })
        expect(okRes.shouldStopStartup).toBe(false)
        expect(exit).toHaveBeenCalledTimes(exitCountBeforeOk)
        expect(fs.existsSync(backupPath)).toBe(false)
        expect(fs.existsSync(markerPath)).toBe(false)
        expect(process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP).toBeUndefined()
      } finally {
        for (const [k, v] of Object.entries(origEnv)) {
          if (v === undefined) {
            delete process.env[k]
          } else {
            process.env[k] = v
          }
        }
      }
    }
  )

  it.skipIf(process.platform !== 'linux')(
    'runBundleLaunchGuards exits 4 on supervised Linux source-migration state-compat refusal and 0 otherwise',
    async () => {
      const root = makeTempDir()
      const userDataDir = path.join(root, 'user-data')
      const hermesHome = path.join(root, '.hermes')
      const resourcesPath = path.join(root, 'resources')
      const payloadRoot = path.join(resourcesPath, 'agent-payload')
      const storePython = path.join(payloadRoot, 'tools', 'python', 'bin', 'python3')
      const emptyXdg = path.join(root, 'empty-xdg')
      fs.mkdirSync(path.dirname(storePython), { recursive: true })
      fs.mkdirSync(path.join(payloadRoot, 'bin'), { recursive: true })
      fs.mkdirSync(userDataDir, { recursive: true })
      fs.mkdirSync(hermesHome, { recursive: true })
      fs.mkdirSync(emptyXdg, { recursive: true })
      const report = JSON.stringify({
        found: true,
        source_root: path.join(root, 'src'),
        detected_via: ['shim'],
        hermes_home: hermesHome,
        git: {
          is_git_repo: true,
          is_worktree: false,
          is_clean: true,
          has_unpushed_commits: false,
          origin_url: null,
          is_official_origin: true,
          branch: 'main',
          commit: '1234567',
          commit_date: 1700000000,
          version: '0.24.0',
          is_default_managed_path: true,
          safe_to_delete: true,
          keep_reasons: []
        },
        downgrade_risk: {
          newer_than_bundle: false,
          schema_newer: false,
          source_version: '0.24.0',
          bundle_version: '0.25.0',
          source_schema_version: 1,
          bundle_schema_version: 1,
          reasons: [],
          warning: null
        },
        running_gateway_pids: [],
        live_work_units: [],
        services: [],
        cli_shims: [],
        dangling_shims: [],
        gui_leftovers: [],
        stale_install_keys: [],
        can_delete_checkout: true,
        warnings: []
      })
      const reportFile = path.join(root, 'inspect.json')
      fs.writeFileSync(reportFile, report, 'utf8')
      fs.writeFileSync(storePython, `#!/bin/sh\ncat "${reportFile}"\n`, { mode: 0o755 })

      const backupName = '.Hermes.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
      const backupPath = path.join(root, backupName)
      fs.writeFileSync(backupPath, 'backup')

      const origEnv = {
        APPDIR: process.env.APPDIR,
        APPIMAGE: process.env.APPIMAGE,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP,
        XDG_DATA_HOME: process.env.XDG_DATA_HOME,
        CI: process.env.CI,
        GITHUB_ACTIONS: process.env.GITHUB_ACTIONS,
        HERMES_DESKTOP_SKIP_QUIT_CONFIRM: process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM,
        HERMES_DESKTOP_USER_DATA_DIR: process.env.HERMES_DESKTOP_USER_DATA_DIR
      }
      const origPlatform = Object.getOwnPropertyDescriptor(process, 'platform')!
      process.env.APPDIR = path.dirname(process.execPath)
      process.env.APPIMAGE = path.join(root, 'Hermes.AppImage')
      process.env.XDG_DATA_HOME = emptyXdg
      delete process.env.CI
      delete process.env.GITHUB_ACTIONS
      delete process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM
      delete process.env.HERMES_DESKTOP_USER_DATA_DIR

      const stamp = makeStableStamp({
        runtime: {
          repoDir: 'hermes-agent',
          toolsDir: 'tools',
          storePython: 'tools/python/bin/python3',
          sitePackages: 'venv/lib/python3/site-packages',
          commands: { hermes: 'bin/hermes' }
        }
      })
      const exit = vi.fn()
      const markerPath = `${backupPath}.rollback-requested`
      const run = (showMessageBox = vi.fn(async () => ({ response: 0, checkboxChecked: false }))) =>
        runBundleLaunchGuards({
          app: {
            getPath: () => userDataDir,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: stamp,
          hermesHome,
          resourcesPath,
          checkStateCompat: async () => ({
            ok: false,
            stopClass: 'incompatible_saved_state',
            status: 'incompatible_upgrade',
            reason: 'blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }),
          log: () => undefined
        })

      try {
        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
        let dismissSource!: () => void
        let sourceShownResolve!: () => void
        const sourceShown = new Promise<void>(resolve => {
          sourceShownResolve = resolve
        })
        const exitBeforeSource = exit.mock.calls.length
        const supervisedPromise = run(
          vi.fn(
            () =>
              new Promise<{ response: number; checkboxChecked: boolean }>(resolve => {
                dismissSource = () => resolve({ response: 0, checkboxChecked: false })
                sourceShownResolve()
              })
          )
        )
        await sourceShown
        expect(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile()).toBe(true)
        expect(exit).toHaveBeenCalledTimes(exitBeforeSource)
        expect(process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP).toBe(backupName)
        dismissSource()
        const supervised = await supervisedPromise
        expect(supervised.sourceMigrationResult).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        expect(exit).toHaveBeenLastCalledWith(4)
        expect(fs.existsSync(backupPath)).toBe(true)
        fs.rmSync(markerPath, { force: true })

        delete process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP
        await run()
        expect(exit).toHaveBeenLastCalledWith(0)
        expect(fs.existsSync(markerPath)).toBe(false)

        process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
        Object.defineProperty(process, 'platform', { ...origPlatform, value: 'darwin' })
        const nonLinux = await run()
        expect(nonLinux.sourceMigrationResult).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        expect(exit).toHaveBeenLastCalledWith(0)
        expect(fs.existsSync(markerPath)).toBe(false)
      } finally {
        Object.defineProperty(process, 'platform', origPlatform)
        for (const [k, v] of Object.entries(origEnv)) {
          if (v === undefined) {
            delete process.env[k]
          } else {
            process.env[k] = v
          }
        }
      }
    }
  )

  it.skipIf(process.platform !== 'linux')(
    'pauses rollback timeout only while preceding upgrade and migration dialogs are open, keeping refusal marker until exit',
    async () => {
      const root = makeTempDir()
      const userDataDir = path.join(root, 'user-data')
      const hermesHome = path.join(root, '.hermes')
      const resourcesPath = path.join(root, 'resources')
      const payloadRoot = path.join(resourcesPath, 'agent-payload')
      const storePython = path.join(payloadRoot, 'tools', 'python', 'bin', 'python3')
      const xdg = path.join(root, 'xdg')
      const emptyXdg = path.join(root, 'empty-xdg')
      fs.mkdirSync(path.dirname(storePython), { recursive: true })
      fs.mkdirSync(path.join(payloadRoot, 'bin'), { recursive: true })
      fs.writeFileSync(path.join(payloadRoot, 'bin', 'hermes'), '#!/bin/sh\nexit 0\n', { mode: 0o755 })
      fs.mkdirSync(userDataDir, { recursive: true })
      fs.mkdirSync(hermesHome, { recursive: true })
      fs.mkdirSync(emptyXdg, { recursive: true })

      const storeRoot = payloadCopiesRoot({ ...process.env, XDG_DATA_HOME: xdg }, os.homedir())
      const oldAppImage = path.join(root, 'Hermes-0.24.0.AppImage')
      fs.writeFileSync(oldAppImage, 'old')
      fs.mkdirSync(path.join(storeRoot, '0.24.0-old', 'agent-payload'), { recursive: true })
      fs.writeFileSync(
        path.join(storeRoot, '0.24.0-old', 'complete.json'),
        JSON.stringify({ key: '0.24.0-old', version: '0.24.0', appImagePath: oldAppImage, channel: 'stable' })
      )

      const backupName = '.Hermes-0.24.0.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
      const backupPath = path.join(root, backupName)
      const markerPath = `${backupPath}.rollback-requested`
      fs.writeFileSync(backupPath, 'backup')

      const origEnv = {
        APPDIR: process.env.APPDIR,
        APPIMAGE: process.env.APPIMAGE,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP,
        XDG_DATA_HOME: process.env.XDG_DATA_HOME,
        CI: process.env.CI,
        GITHUB_ACTIONS: process.env.GITHUB_ACTIONS,
        HERMES_DESKTOP_SKIP_QUIT_CONFIRM: process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM,
        HERMES_DESKTOP_USER_DATA_DIR: process.env.HERMES_DESKTOP_USER_DATA_DIR
      }
      process.env.APPDIR = path.dirname(process.execPath)
      process.env.APPIMAGE = oldAppImage
      process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName
      process.env.XDG_DATA_HOME = xdg
      delete process.env.CI
      delete process.env.GITHUB_ACTIONS
      delete process.env.HERMES_DESKTOP_SKIP_QUIT_CONFIRM
      delete process.env.HERMES_DESKTOP_USER_DATA_DIR

      const stamp = makeStableStamp({
        runtime: {
          repoDir: 'hermes-agent',
          toolsDir: 'tools',
          storePython: 'tools/python/bin/python3',
          sitePackages: 'venv/lib/python3/site-packages',
          commands: { hermes: 'bin/hermes' }
        }
      })
      const okCompat = async () => ({
        ok: true as const,
        status: 'compatible' as const,
        targetVersion: '0.25.0',
        profilesChecked: 1,
        reason: 'ok'
      })

      try {
        // 1. Linux upgrade confirmation dialog pauses while open and clears marker on dismissal.
        const upgradeObserved: boolean[] = []
        const secondaryExit = vi.fn()
        const upgradeDialog = {
          showMessageBox: vi.fn(async () => {
            upgradeObserved.push(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile() === true)

            return { response: 1, checkboxChecked: false }
          })
        }
        await runSecondaryBundleHandoff({
          app: {
            getPath: () => userDataDir,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit: secondaryExit
          } as never,
          dialog: upgradeDialog as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: stamp,
          hermesHome,
          resourcesPath,
          checkStateCompat: okCompat,
          log: () => undefined
        })
        expect(upgradeObserved).toEqual([true])
        expect(fs.existsSync(markerPath)).toBe(false)
        expect(secondaryExit).toHaveBeenLastCalledWith(0)

        // 2. Source migration downgrade warning and live-work prompt each pause while open, clear
        //    before the next CLI call, and the subsequent state-compat refusal keeps the marker until exit(4).
        const markerLog = path.join(root, 'marker-during-cli.log')
        const inspectFile = path.join(root, 'inspect-risk.json')
        const liveWorkFile = path.join(root, 'migrate-live.json')
        const refusedFile = path.join(root, 'migrate-refused.json')
        const baseExec = {
          source_root: path.join(root, 'src'),
          deleted_checkout: false,
          stopped_pids: [],
          removed_services: [],
          reregistered_services: [],
          removed_shims: [],
          removed_gui_leftovers: [],
          removed_runtime_trees: [],
          pruned_config_keys: [],
          cleaned_path_entries: [],
          live_work_units: [],
          warnings: [],
          error: null
        }
        fs.writeFileSync(
          inspectFile,
          JSON.stringify({
            found: true,
            source_root: path.join(root, 'src'),
            detected_via: ['shim'],
            hermes_home: hermesHome,
            git: {
              is_git_repo: true,
              is_worktree: false,
              is_clean: true,
              has_unpushed_commits: false,
              origin_url: null,
              is_official_origin: true,
              branch: 'main',
              commit: '1234567',
              commit_date: 1700000000,
              version: '0.26.0',
              is_default_managed_path: true,
              safe_to_delete: true,
              keep_reasons: []
            },
            downgrade_risk: {
              newer_than_bundle: true,
              schema_newer: false,
              source_version: '0.26.0',
              bundle_version: '0.25.0',
              source_schema_version: 1,
              bundle_schema_version: 1,
              reasons: ['source version is newer'],
              warning: 'newer source'
            },
            running_gateway_pids: [],
            live_work_units: [],
            services: [],
            cli_shims: [],
            dangling_shims: [],
            gui_leftovers: [],
            stale_install_keys: [],
            can_delete_checkout: true,
            warnings: []
          })
        )
        fs.writeFileSync(
          liveWorkFile,
          JSON.stringify({ ...baseExec, ok: false, status: 'live_work_blocked', live_work_units: ['cron:daily'] })
        )
        fs.writeFileSync(
          refusedFile,
          JSON.stringify({
            ...baseExec,
            ok: false,
            status: 'refused',
            stop_class: 'state_compat_unverified',
            error: 'locked during migrate'
          })
        )
        fs.writeFileSync(
          storePython,
          `#!/bin/sh
has=0
if [ -e "${markerPath}" ]; then has=1; fi
case " $* " in
  *" inspect "*) echo "inspect:$has" >> "${markerLog}"; cat "${inspectFile}" ;;
  *" --force-stop "*) echo "migrate-force:$has" >> "${markerLog}"; cat "${refusedFile}" ;;
  *) echo "migrate:$has" >> "${markerLog}"; cat "${liveWorkFile}" ;;
esac
`,
          { mode: 0o755 }
        )

        process.env.XDG_DATA_HOME = emptyXdg
        const migExit = vi.fn()
        const migObserved: boolean[] = []
        const migRes = await runBundleLaunchGuards({
          app: {
            getPath: () => userDataDir,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit: migExit
          } as never,
          dialog: {
            showMessageBox: vi.fn(async () => {
              migObserved.push(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile() === true)

              return { response: 0, checkboxChecked: false }
            })
          } as never,
          appName: 'Hermes Agent',
          isPackaged: true,
          installStamp: stamp,
          hermesHome,
          resourcesPath,
          checkStateCompat: okCompat,
          log: () => undefined
        })
        expect(migObserved).toEqual([true, true, true])
        expect(fs.readFileSync(markerLog, 'utf8').trim().split('\n')).toEqual([
          'inspect:0',
          'migrate:0',
          'migrate-force:0'
        ])
        expect(migRes.sourceMigrationResult).toMatchObject({ action: 'exit', reason: 'state-compat-blocked' })
        expect(migExit).toHaveBeenLastCalledWith(4)
        expect(fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile()).toBe(true)
        expect(fs.existsSync(backupPath)).toBe(true)
      } finally {
        for (const [k, v] of Object.entries(origEnv)) {
          if (v === undefined) {
            delete process.env[k]
          } else {
            process.env[k] = v
          }
        }
      }
    }
  )

  it.skipIf(process.platform !== 'linux')(
    'runBundleLaunchGuards gates supervised Canary CLI link replacement before clearing rollback backup',
    async () => {
      const root = makeTempDir()
      const home = path.join(root, 'home')
      const binDir = path.join(home, '.local', 'bin')
      const store = path.join(root, 'bundles')
      const oldBin = path.join(store, '0.24.0-canary', 'agent-payload', 'bin')
      const newResources = path.join(store, '0.25.0-canary')
      const newBin = path.join(newResources, 'agent-payload', 'bin')
      const appImage = path.join(root, 'Hermes-Canary.AppImage')
      const backupName = '.Hermes-Canary.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abc'
      const backupPath = path.join(root, backupName)
      const markerPath = `${backupPath}.rollback-requested`
      fs.mkdirSync(binDir, { recursive: true })
      fs.mkdirSync(oldBin, { recursive: true })
      fs.mkdirSync(newBin, { recursive: true })
      fs.writeFileSync(path.join(oldBin, 'hermes'), '#!/bin/sh\nexit 0\n', { mode: 0o755 })
      fs.writeFileSync(path.join(newBin, 'hermes'), '#!/bin/sh\nexit 0\n', { mode: 0o755 })
      fs.symlinkSync(path.join(oldBin, 'hermes'), path.join(binDir, 'hermes'))
      fs.writeFileSync(appImage, 'canary')
      fs.writeFileSync(backupPath, 'backup')

      const canaryStamp = makeStableStamp({
        tag: 'v0.25.0-canary.20261221T000000Z',
        baseVersion: '0.25.0',
        displayVersion: '0.25.0-canary.20261221T000000Z',
        runtime: {
          repoDir: 'hermes-agent',
          toolsDir: 'tools',
          storePython: 'tools/python/bin/python3',
          sitePackages: 'venv/lib/python3/site-packages',
          commands: { hermes: 'bin/hermes' }
        }
      })

      const origEnv = {
        HOME: process.env.HOME,
        APPDIR: process.env.APPDIR,
        APPIMAGE: process.env.APPIMAGE,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP
      }
      process.env.HOME = home
      process.env.APPDIR = path.dirname(process.execPath)
      process.env.APPIMAGE = appImage
      process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP = backupName

      try {
        const exit = vi.fn()
        let markerDuringDialog = false
        const blocked = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: {
            showMessageBox: vi.fn(async () => {
              markerDuringDialog = fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile() === true

              return { response: 0, checkboxChecked: false }
            })
          } as never,
          appName: 'Hermes Agent Canary',
          isPackaged: true,
          installStamp: canaryStamp,
          hermesHome: path.join(home, '.hermes'),
          resourcesPath: newResources,
          checkStateCompat: async () => ({
            ok: false,
            stopClass: 'incompatible_saved_state',
            status: 'incompatible_downgrade',
            reason: 'state blocked',
            explanation: { message: 'Hermes kept your install', detail: 'detail' },
            blockedProfiles: []
          }),
          log: () => undefined
        })
        expect(blocked.shouldStopStartup).toBe(true)
        expect(blocked.suppressCliProvision).toBe(true)
        expect(markerDuringDialog).toBe(true)
        expect(exit).toHaveBeenLastCalledWith(4)
        expect(fs.existsSync(backupPath)).toBe(true)
        expect(fs.readlinkSync(path.join(binDir, 'hermes'))).toBe(path.join(oldBin, 'hermes'))
        expect(process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP).toBe(backupName)

        // Compatible Canary passes and cleans up the backup and marker.
        const exitCount = exit.mock.calls.length
        const ok = await runBundleLaunchGuards({
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: { showMessageBox: vi.fn() } as never,
          appName: 'Hermes Agent Canary',
          isPackaged: true,
          installStamp: canaryStamp,
          hermesHome: path.join(home, '.hermes'),
          resourcesPath: newResources,
          checkStateCompat: async () => ({
            ok: true,
            status: 'compatible',
            targetVersion: '0.25.0',
            profilesChecked: 1,
            reason: 'ok'
          }),
          log: () => undefined
        })
        expect(ok.shouldStopStartup).toBe(false)
        expect(exit).toHaveBeenCalledTimes(exitCount)
        expect(fs.existsSync(backupPath)).toBe(false)
        expect(fs.existsSync(markerPath)).toBe(false)
        expect(fs.readlinkSync(path.join(binDir, 'hermes'))).toBe(path.join(newBin, 'hermes'))
        expect(process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP).toBeUndefined()
      } finally {
        for (const [k, v] of Object.entries(origEnv)) {
          if (v === undefined) {
            delete process.env[k]
          } else {
            process.env[k] = v
          }
        }
      }
    }
  )

  it.skipIf(process.platform !== 'linux')(
    'runBundleLaunchGuards checks the runnable durable payload rather than an executable mount before clearing rollback backup',
    async () => {
      const root = makeTempDir()
      const home = path.join(root, 'home')
      const binDir = path.join(home, '.local', 'bin')
      const store = path.join(root, 'bundles')
      const oldHermes = path.join(store, '0.24.0-canary', 'agent-payload', 'bin', 'hermes')
      const mountResources = path.join(root, 'mount', 'resources')
      const mountHermes = path.join(mountResources, 'agent-payload', 'bin', 'hermes')
      const mountCalled = path.join(root, 'mount-called')
      const durableResources = path.join(store, '0.25.0-canary')
      const durableHermes = path.join(durableResources, 'agent-payload', 'bin', 'hermes')
      const appImage = path.join(root, 'Hermes-Canary.AppImage')
      const backupName = '.Hermes-Canary.AppImage.hermes-rollback-12345678-1234-1234-1234-123456789abd'
      const backupPath = path.join(root, backupName)
      const markerPath = `${backupPath}.rollback-requested`
      const okJson = JSON.stringify({
        schema: 1,
        compatible: true,
        status: 'compatible',
        stop_class: null,
        target: { state: 'ok', version: '0.25.0', schema_version: 35, features: [], error: null },
        profiles: [
          {
            profile: 'default',
            home: path.join(home, '.hermes'),
            db_path: path.join(home, '.hermes', 'state.db'),
            status: 'compatible',
            compatible: true,
            blocking_features: [],
            reason: 'ok'
          }
        ],
        reason: 'ok'
      })
      const pythonIn = (resources: string) => path.join(resources, 'agent-payload', 'tools', 'python', 'bin', 'python3')
      const mountPython = pythonIn(mountResources)
      const durablePython = pythonIn(durableResources)
      for (const file of [oldHermes, mountHermes, mountPython, durableHermes, durablePython]) {
        fs.mkdirSync(path.dirname(file), { recursive: true })
      }
      fs.mkdirSync(binDir, { recursive: true })
      fs.writeFileSync(oldHermes, '#!/bin/sh\nexit 0\n', { mode: 0o755 })
      fs.writeFileSync(mountHermes, `#!/bin/sh\n: > "${mountCalled}"\nprintf '%s\\n' '${okJson}'\n`, { mode: 0o755 })
      fs.copyFileSync(mountHermes, mountPython)
      fs.writeFileSync(durablePython, `#!/bin/sh\nprintf '%s\\n' '${okJson}'\n`, { mode: 0o755 })
      fs.copyFileSync(durablePython, durableHermes)
      fs.chmodSync(durableHermes, 0o644)
      fs.symlinkSync(oldHermes, path.join(binDir, 'hermes'))
      fs.writeFileSync(appImage, 'canary')
      fs.writeFileSync(backupPath, 'backup')

      const canaryStamp = makeStableStamp({
        tag: 'v0.25.0-canary.20261221T000000Z',
        baseVersion: '0.25.0',
        displayVersion: '0.25.0-canary.20261221T000000Z',
        runtime: {
          repoDir: 'hermes-agent',
          toolsDir: 'tools',
          storePython: 'tools/python/bin/python3',
          sitePackages: 'venv/lib/python3/site-packages',
          commands: { hermes: 'bin/hermes' }
        }
      })
      const origEnv = {
        HOME: process.env.HOME,
        APPDIR: process.env.APPDIR,
        APPIMAGE: process.env.APPIMAGE,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: process.env.HERMES_APPIMAGE_ROLLBACK_BACKUP
      }
      Object.assign(process.env, {
        HOME: home,
        APPDIR: path.dirname(process.execPath),
        APPIMAGE: appImage,
        HERMES_APPIMAGE_ROLLBACK_BACKUP: backupName
      })

      try {
        const exit = vi.fn()
        let markerDuringDialog = false
        const baseDeps = {
          app: {
            getPath: () => root,
            getVersion: () => '0.25.0',
            isInApplicationsFolder: () => true,
            moveToApplicationsFolder: () => false,
            exit
          } as never,
          dialog: {
            showMessageBox: vi.fn(async () => {
              markerDuringDialog = fs.lstatSync(markerPath, { throwIfNoEntry: false })?.isFile() === true

              return { response: 0, checkboxChecked: false }
            })
          } as never,
          appName: 'Hermes Agent Canary',
          isPackaged: true,
          installStamp: canaryStamp,
          hermesHome: path.join(home, '.hermes'),
          resourcesPath: mountResources,
          resolveRunnablePayload: async () => bundledPayload(durableResources, canaryStamp),
          log: () => undefined
        }
        const blocked = await runBundleLaunchGuards(baseDeps)
        expect(blocked.shouldStopStartup).toBe(true)
        expect(markerDuringDialog).toBe(true)
        expect(exit).toHaveBeenLastCalledWith(4)
        expect(fs.existsSync(mountCalled)).toBe(false)
        expect(fs.existsSync(backupPath)).toBe(true)
        expect(fs.readlinkSync(path.join(binDir, 'hermes'))).toBe(oldHermes)

        fs.chmodSync(durableHermes, 0o755)
        const ok = await runBundleLaunchGuards(baseDeps)
        expect(ok.shouldStopStartup).toBe(false)
        expect(exit).toHaveBeenCalledTimes(1)
        expect(fs.existsSync(mountCalled)).toBe(false)
        expect(fs.existsSync(backupPath)).toBe(false)
        expect(fs.existsSync(markerPath)).toBe(false)
        expect(fs.readlinkSync(path.join(binDir, 'hermes'))).toBe(durableHermes)
      } finally {
        for (const [k, v] of Object.entries(origEnv)) {
          if (v === undefined) {
            delete process.env[k]
          } else {
            process.env[k] = v
          }
        }
      }
    }
  )
})
