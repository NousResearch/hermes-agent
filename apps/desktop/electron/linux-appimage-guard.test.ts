import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { InstallStamp } from './install-stamp'
import {
  defaultReplaceAppImageFile,
  detectInstalledLinuxStableBundle,
  type ExistingLinuxBundleInfo,
  guardLinuxAppImageLaunch,
  isVersionedAppImageFilename,
  type LinuxAppImageGuardDeps
} from './linux-appimage-guard'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-linux-guard-'))
  tempDirs.push(dir)

  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function makeStableStamp(tag = 'v0.25.0'): InstallStamp {
  return {
    schemaVersion: 1,
    distribution: 'desktop-app',
    payload: 'bundled',
    source: 'build',
    tag,
    commit: 'abc1234567890',
    commitDate: 1700000000,
    branch: 'main',
    builtAt: '2026-12-09T00:00:00Z',
    dirty: false,
    baseVersion: tag.replace(/^v/, ''),
    displayVersion: tag.replace(/^v/, ''),
    distance: 0,
    updateMechanism: 'electron-updater'
  }
}

function makeDeps(overrides: Partial<LinuxAppImageGuardDeps> = {}) {
  const homeDir = makeTempDir()
  const appImagePath = path.join(homeDir, 'Downloads', 'HermesBundled-0.25.0-linux-x86_64.AppImage')
  const appDir = '/tmp/.mount_HermesNew'
  const logs: string[] = []
  const dialog = {
    showMessageBox: vi.fn(async () => ({ response: 0, checkboxChecked: false }))
  }

  const deps: LinuxAppImageGuardDeps = {
    dialog,
    appName: 'Hermes Agent',
    isPackaged: true,
    installStamp: makeStableStamp('v0.25.0'),
    execPath: `${appDir}/hermes-desktop`,
    homeDir,
    platform: 'linux',
    env: { APPDIR: appDir, APPIMAGE: appImagePath },
    argv: ['hermes-desktop'],
    runningBuildKey: '0.25.0-newbuild',
    log: line => logs.push(line),
    ...overrides
  }

  return { deps, dialog, logs, homeDir, appImagePath }
}

describe('guardLinuxAppImageLaunch', () => {
  it('is a silent no-op outside Stable bundled Linux AppImages', async () => {
    const nonLinux = makeDeps({ platform: 'darwin' })
    await expect(guardLinuxAppImageLaunch(nonLinux.deps)).resolves.toEqual({ action: 'continue', reason: 'not-linux' })

    const canary = makeDeps({ installStamp: makeStableStamp('v0.25.0-canary.20261209T120000Z') })
    await expect(guardLinuxAppImageLaunch(canary.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'not-stable-bundle'
    })

    const ci = makeDeps({ env: { APPDIR: '/tmp/.mount_H', APPIMAGE: '/tmp/H.AppImage', CI: '1' } })
    await expect(guardLinuxAppImageLaunch(ci.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'not-stable-bundle'
    })

    const notAppImage = makeDeps({ env: {} })
    await expect(guardLinuxAppImageLaunch(notAppImage.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'not-appimage'
    })
  })

  it('upgrades an unversioned Stable AppImage in place, verifies payload first, updates CLI/service, and relaunches', async () => {
    const order: string[] = []
    const { deps, dialog, homeDir, appImagePath } = makeDeps()
    const installedAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')

    fs.mkdirSync(path.dirname(appImagePath), { recursive: true })
    fs.mkdirSync(path.dirname(installedAppImage), { recursive: true })
    fs.writeFileSync(appImagePath, 'new-binary-0.25.0', { mode: 0o755 })
    fs.writeFileSync(installedAppImage, 'old-binary-0.24.0', { mode: 0o755 })

    const existing: ExistingLinuxBundleInfo = {
      version: '0.24.0',
      buildKey: '0.24.0-oldbuild',
      payloadDir: path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.24.0-oldbuild', 'agent-payload'),
      appImagePath: installedAppImage,
      source: 'cli-link'
    }

    const relaunched: string[] = []

    deps.detectInstalledBundle = async () => existing
    deps.stopInstalledApp = async () => {
      order.push('stop')

      return { stopped: true }
    }
    deps.prepareNewPayload = async () => {
      order.push('prepare')

      return {
        payloadRoot: path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-newbuild', 'agent-payload'),
        buildDir: path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-newbuild')
      }
    }
    deps.replaceAppImageFile = (src, dst) => {
      order.push('replace')

      return defaultReplaceAppImageFile(src, dst)
    }
    deps.refreshCliLinks = () => {
      order.push('cli')
    }
    deps.refreshGatewayService = () => {
      order.push('service')
    }
    deps.pruneStalePayloads = async () => {
      order.push('prune')
    }
    deps.relaunchTarget = target => {
      order.push('relaunch')
      relaunched.push(target)
    }

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'relaunching',
      target: installedAppImage,
      upgraded: true
    })

    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({
        message: 'Update installed Hermes Agent from 0.24.0 to 0.25.0?'
      })
    )
    expect(order).toEqual(['prepare', 'stop', 'replace', 'cli', 'service', 'prune', 'relaunch'])
    expect(fs.readFileSync(installedAppImage, 'utf8')).toBe('new-binary-0.25.0')
    expect(fs.existsSync(appImagePath)).toBe(false)
    expect(relaunched).toEqual([installedAppImage])
  })

  it('removes a superseded versioned AppImage file after verifying the new payload without relaunching primary launch', async () => {
    const { deps, homeDir, appImagePath } = makeDeps()
    const oldVersioned = path.join(homeDir, 'Downloads', 'HermesBundled-0.24.0-linux-x86_64.AppImage')

    fs.mkdirSync(path.dirname(appImagePath), { recursive: true })
    fs.writeFileSync(appImagePath, 'new-binary-0.25.0', { mode: 0o755 })
    fs.writeFileSync(oldVersioned, 'old-binary-0.24.0', { mode: 0o755 })

    deps.detectInstalledBundle = async () => ({
      version: '0.24.0',
      buildKey: '0.24.0-old',
      payloadDir: null,
      appImagePath: oldVersioned,
      source: 'cli-link'
    })
    deps.prepareNewPayload = async () => ({
      payloadRoot: '/tmp/bundles/new/agent-payload',
      buildDir: '/tmp/bundles/new'
    })
    const refreshCli = vi.fn()
    const refreshSvc = vi.fn()
    deps.refreshCliLinks = refreshCli
    deps.refreshGatewayService = refreshSvc

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'upgraded'
    })

    expect(fs.existsSync(oldVersioned)).toBe(false)
    expect(fs.readFileSync(appImagePath, 'utf8')).toBe('new-binary-0.25.0')
    expect(refreshCli).toHaveBeenCalledWith('/tmp/bundles/new/agent-payload')
    expect(refreshSvc).toHaveBeenCalledWith('/tmp/bundles/new/agent-payload', null)
  })

  it('blocks downgrades cleanly: never unpacks, never replaces AppImage, never mutates CLI links or service', async () => {
    const { deps, dialog } = makeDeps({
      installStamp: makeStableStamp('v0.22.0'),
      runningBuildKey: '0.22.0-old'
    })
    const prepare = vi.fn()
    const replace = vi.fn()
    const refreshCli = vi.fn()
    const refreshSvc = vi.fn()

    deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-newer',
      payloadDir: '/home/u/.local/share/hermes/bundles/0.25.0-newer/agent-payload',
      appImagePath: '/home/u/Apps/Hermes.AppImage',
      source: 'cli-link'
    })
    deps.prepareNewPayload = prepare
    deps.replaceAppImageFile = replace
    deps.refreshCliLinks = refreshCli
    deps.refreshGatewayService = refreshSvc

    // User clicks Quit (button 0)
    dialog.showMessageBox.mockResolvedValueOnce({ response: 0, checkboxChecked: false })
    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'exit',
      reason: 'downgrade-refused'
    })

    // User clicks "Continue without changing links" (button 1)
    dialog.showMessageBox.mockResolvedValueOnce({ response: 1, checkboxChecked: false })
    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'downgrade-warned',
      suppressCliProvision: true
    })

    expect(prepare).not.toHaveBeenCalled()
    expect(replace).not.toHaveBeenCalled()
    expect(refreshCli).not.toHaveBeenCalled()
    expect(refreshSvc).not.toHaveBeenCalled()
  })

  it('pauses upgrade if running older AppImage cannot stop (e.g. busy turn)', async () => {
    const { deps } = makeDeps()
    const replaceSpy = vi.fn()

    deps.detectInstalledBundle = async () => ({
      version: '0.24.0',
      buildKey: '0.24.0-old',
      payloadDir: null,
      appImagePath: '/home/u/Apps/Hermes.AppImage',
      source: 'cli-link'
    })
    deps.prepareNewPayload = async () => ({
      payloadRoot: '/tmp/bundles/new/agent-payload',
      buildDir: '/tmp/bundles/new'
    })
    deps.stopInstalledApp = async () => ({ stopped: false, busy: true })
    deps.replaceAppImageFile = replaceSpy

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'upgrade-stop-failed',
      suppressCliProvision: true
    })
    expect(replaceSpy).not.toHaveBeenCalled()
  })

  it('detects installed Stable bundle from ~/.local/bin/hermes and ignores Canary builds', async () => {
    const homeDir = makeTempDir()
    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')

    // Canary build (more recent mtime, MUST be ignored!)
    const canaryDir = path.join(bundlesRoot, '0.26.0-canary')
    fs.mkdirSync(path.join(canaryDir, 'agent-payload', 'hermes-agent'), { recursive: true })
    fs.writeFileSync(
      path.join(canaryDir, 'agent-payload', 'hermes-agent', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.26.0-canary.20261209T120000Z'))
    )
    fs.writeFileSync(
      path.join(canaryDir, 'complete.json'),
      JSON.stringify({ key: '0.26.0-canary', version: '0.26.0-canary.20261209T120000Z', channel: 'canary' })
    )

    // Stable build linked by ~/.local/bin/hermes
    const stableDir = path.join(bundlesRoot, '0.24.0-stable')
    const stableBin = path.join(stableDir, 'agent-payload', 'bin')
    fs.mkdirSync(stableBin, { recursive: true })
    fs.mkdirSync(path.join(stableDir, 'agent-payload', 'hermes-agent'), { recursive: true })
    fs.writeFileSync(path.join(stableBin, 'hermes'), '#!/bin/sh\n', { mode: 0o755 })
    fs.writeFileSync(
      path.join(stableDir, 'agent-payload', 'hermes-agent', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.24.0'))
    )
    fs.writeFileSync(
      path.join(stableDir, 'complete.json'),
      JSON.stringify({
        key: '0.24.0-stable',
        version: '0.24.0',
        appImagePath: '/home/u/Apps/Hermes.AppImage',
        channel: 'stable'
      })
    )

    const localBin = path.join(homeDir, '.local', 'bin')
    fs.mkdirSync(localBin, { recursive: true })
    fs.symlinkSync(path.join(stableBin, 'hermes'), path.join(localBin, 'hermes'))

    const detected = await detectInstalledLinuxStableBundle({
      homeDir,
      env: {},
      runningBuildKey: '0.25.0-new',
      runningAppImage: '/home/u/Downloads/Hermes-0.25.0.AppImage'
    })

    expect(detected).toEqual({
      version: '0.24.0',
      buildKey: '0.24.0-stable',
      payloadDir: path.join(stableDir, 'agent-payload'),
      appImagePath: '/home/u/Apps/Hermes.AppImage',
      source: 'cli-link'
    })
    expect(isVersionedAppImageFilename('/tmp/HermesBundled-0.24.0-linux-x86_64.AppImage')).toBe(true)
    expect(isVersionedAppImageFilename('/tmp/Hermes.AppImage')).toBe(false)
  })

  it('aborts upgrade without stopping the installed app or touching files when prepareNewPayload fails', async () => {
    const homeDir = makeTempDir()
    const stopSpy = vi.fn().mockResolvedValue({ stopped: true })
    const replaceSpy = vi.fn()
    const refreshLinksSpy = vi.fn()
    const relaunchSpy = vi.fn()
    const showMessageBox = vi
      .fn()
      .mockResolvedValueOnce({ response: 0 }) // confirm upgrade
      .mockResolvedValueOnce({ response: 0 }) // error dialog

    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp(),
      execPath: '/tmp/.mount_HermesNew/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesNew', APPIMAGE: '/home/u/Downloads/Hermes-0.25.0.AppImage' },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      detectInstalledBundle: async () => ({
        version: '0.24.0',
        buildKey: '0.24.0-old',
        payloadDir: '/home/u/.local/share/hermes/bundles/0.24.0-old/agent-payload',
        appImagePath: '/home/u/Apps/Hermes.AppImage',
        source: 'cli-link'
      }),
      stopInstalledApp: stopSpy,
      prepareNewPayload: async () => null,
      replaceAppImageFile: replaceSpy,
      refreshCliLinks: refreshLinksSpy,
      relaunchTarget: relaunchSpy,
      log: () => undefined
    })

    expect(result).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
    expect(stopSpy).not.toHaveBeenCalled()
    expect(replaceSpy).not.toHaveBeenCalled()
    expect(refreshLinksSpy).not.toHaveBeenCalled()
    expect(relaunchSpy).not.toHaveBeenCalled()
  })

  it('updates complete.json appImagePath to the active path after in-place AppImage replacement', async () => {
    const homeDir = makeTempDir()
    const buildDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-new')
    const payloadRoot = path.join(buildDir, 'agent-payload')
    fs.mkdirSync(payloadRoot, { recursive: true })
    fs.writeFileSync(
      path.join(buildDir, 'complete.json'),
      JSON.stringify({
        key: '0.25.0-new',
        version: '0.25.0',
        appImagePath: '/home/u/Downloads/Hermes-0.25.0.AppImage',
        channel: 'stable'
      })
    )

    const gatewaySpy = vi.fn()
    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn().mockResolvedValue({ response: 0 }) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp(),
      execPath: '/tmp/.mount_HermesNew/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesNew', APPIMAGE: '/home/u/Downloads/Hermes-0.25.0.AppImage' },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      detectInstalledBundle: async () => ({
        version: '0.24.0',
        buildKey: '0.24.0-old',
        payloadDir: '/home/u/.local/share/hermes/bundles/0.24.0-old/agent-payload',
        appImagePath: '/home/u/Apps/Hermes.AppImage',
        source: 'cli-link'
      }),
      prepareNewPayload: async () => ({ payloadRoot, buildDir }),
      replaceAppImageFile: () => ({ activeAppImage: '/home/u/Apps/Hermes.AppImage', replaced: true }),
      refreshGatewayService: gatewaySpy,
      relaunchTarget: () => undefined,
      log: () => undefined
    })

    expect(result).toEqual({ action: 'relaunching', target: '/home/u/Apps/Hermes.AppImage', upgraded: true })
    const marker = JSON.parse(fs.readFileSync(path.join(buildDir, 'complete.json'), 'utf8')) as {
      appImagePath: string
    }
    expect(marker.appImagePath).toBe('/home/u/Apps/Hermes.AppImage')
    expect(gatewaySpy).toHaveBeenCalledWith(
      payloadRoot,
      '/home/u/.local/share/hermes/bundles/0.24.0-old/agent-payload'
    )
  })

  it('warns on downgrade even when the older AppImage overwrote the same filename in place', async () => {
    const homeDir = makeTempDir()
    const sharedPath = path.join(homeDir, 'Hermes.AppImage')
    fs.writeFileSync(sharedPath, 'older-0.23.0-binary')

    const showMessageBox = vi.fn().mockResolvedValue({ response: 0 }) // Close
    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.23.0'),
      execPath: '/tmp/.mount_HermesOld/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesOld', APPIMAGE: sharedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.23.0-old',
      detectInstalledBundle: async () => ({
        version: '0.24.0',
        buildKey: '0.24.0-newer',
        payloadDir: '/home/u/.local/share/hermes/bundles/0.24.0-newer/agent-payload',
        appImagePath: sharedPath,
        source: 'cli-link'
      }),
      log: () => undefined
    })

    expect(result).toEqual({ action: 'exit', reason: 'downgrade-refused' })
    expect(showMessageBox).toHaveBeenCalledTimes(1)
  })

  it('detects a same-path installed build via the real bundle-store detector without a CLI symlink', async () => {
    const homeDir = makeTempDir()
    const sharedPath = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(sharedPath), { recursive: true })
    fs.writeFileSync(sharedPath, 'older-0.23.0-binary')

    const stableDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.24.0-newer')
    fs.mkdirSync(path.join(stableDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(stableDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.24.0'))
    )
    fs.writeFileSync(
      path.join(stableDir, 'complete.json'),
      JSON.stringify({
        key: '0.24.0-newer',
        version: '0.24.0',
        appImagePath: sharedPath,
        channel: 'stable'
      })
    )

    const showMessageBox = vi.fn().mockResolvedValue({ response: 0 }) // Close
    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.23.0'),
      execPath: '/tmp/.mount_HermesOld/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesOld', APPIMAGE: sharedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.23.0-old',
      log: () => undefined
    })

    expect(result).toEqual({ action: 'exit', reason: 'downgrade-refused' })
    expect(showMessageBox).toHaveBeenCalledTimes(1)
  })

  it('returns already-active when the current build is most recent at the AppImage path even if an older build is retained', async () => {
    const homeDir = makeTempDir()
    const sharedPath = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(sharedPath), { recursive: true })
    fs.writeFileSync(sharedPath, 'current-0.25.0-binary')

    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldDir = path.join(bundlesRoot, '0.24.0-retained')
    const currentDir = path.join(bundlesRoot, '0.25.0-current')
    fs.mkdirSync(path.join(oldDir, 'agent-payload'), { recursive: true })
    fs.mkdirSync(path.join(currentDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(path.join(oldDir, 'agent-payload', 'install-stamp.json'), JSON.stringify(makeStableStamp('v0.24.0')))
    fs.writeFileSync(
      path.join(currentDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.25.0'))
    )
    const oldMarker = path.join(oldDir, 'complete.json')
    const currentMarker = path.join(currentDir, 'complete.json')
    fs.writeFileSync(
      oldMarker,
      JSON.stringify({ key: '0.24.0-retained', version: '0.24.0', appImagePath: sharedPath, channel: 'stable' })
    )
    fs.writeFileSync(
      currentMarker,
      JSON.stringify({ key: '0.25.0-current', version: '0.25.0', appImagePath: sharedPath, channel: 'stable' })
    )
    fs.utimesSync(oldMarker, new Date('2026-12-08T00:00:00Z'), new Date('2026-12-08T00:00:00Z'))
    fs.utimesSync(currentMarker, new Date('2026-12-09T00:00:00Z'), new Date('2026-12-09T00:00:00Z'))

    const showMessageBox = vi.fn()
    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_HermesCurrent/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesCurrent', APPIMAGE: sharedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-current',
      log: () => undefined
    })

    expect(result).toEqual({ action: 'continue', reason: 'already-active' })
    expect(showMessageBox).not.toHaveBeenCalled()
  })

  it('continues warning and suppressing CLI links across consecutive launches of an older AppImage without a CLI symlink', async () => {
    const homeDir = makeTempDir()
    const olderAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(olderAppImage), { recursive: true })
    fs.writeFileSync(olderAppImage, 'older-0.23.0-binary')

    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const newerDir = path.join(bundlesRoot, '0.24.0-newer')
    const olderDir = path.join(bundlesRoot, '0.23.0-older')
    fs.mkdirSync(path.join(newerDir, 'agent-payload'), { recursive: true })
    fs.mkdirSync(path.join(olderDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(newerDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.24.0'))
    )
    fs.writeFileSync(
      path.join(olderDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.23.0'))
    )
    const newerMarker = path.join(newerDir, 'complete.json')
    const olderMarker = path.join(olderDir, 'complete.json')
    fs.writeFileSync(
      newerMarker,
      JSON.stringify({ key: '0.24.0-newer', version: '0.24.0', appImagePath: olderAppImage, channel: 'stable' })
    )
    fs.writeFileSync(
      olderMarker,
      JSON.stringify({ key: '0.23.0-older', version: '0.23.0', appImagePath: olderAppImage, channel: 'stable' })
    )
    fs.utimesSync(newerMarker, new Date('2026-12-08T00:00:00Z'), new Date('2026-12-08T00:00:00Z'))
    fs.utimesSync(olderMarker, new Date('2026-12-09T00:00:00Z'), new Date('2026-12-09T00:00:00Z'))

    // Choose "Continue without changing links" (button index 1) on launch 1, update mtime as runtime would,
    // and confirm launch 2 STILL warns and suppresses CLI link provisioning!
    const showMessageBox = vi.fn().mockResolvedValue({ response: 1 })
    const runLaunch = () =>
      guardLinuxAppImageLaunch({
        dialog: { showMessageBox },
        appName: 'Hermes',
        isPackaged: true,
        installStamp: makeStableStamp('v0.23.0'),
        execPath: '/tmp/.mount_HermesOlder/hermes-desktop',
        homeDir,
        platform: 'linux',
        env: { APPDIR: '/tmp/.mount_HermesOlder', APPIMAGE: olderAppImage },
        argv: ['hermes-desktop'],
        runningBuildKey: '0.23.0-older',
        log: () => undefined
      })

    const launch1 = await runLaunch()
    expect(launch1).toEqual({ action: 'continue', reason: 'downgrade-warned', suppressCliProvision: true })
    fs.utimesSync(olderMarker, new Date('2026-12-09T01:00:00Z'), new Date('2026-12-09T01:00:00Z'))

    const launch2 = await runLaunch()
    expect(launch2).toEqual({ action: 'continue', reason: 'downgrade-warned', suppressCliProvision: true })
    expect(showMessageBox).toHaveBeenCalledTimes(2)
  })

  it('ignores a newer cached payload marker whose downloaded AppImage was deleted (aborted upgrade)', async () => {
    const homeDir = makeTempDir()
    const installedAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(installedAppImage), { recursive: true })
    fs.writeFileSync(installedAppImage, 'installed-0.24.0-binary')

    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const currentDir = path.join(bundlesRoot, '0.24.0-installed')
    const orphanedNewerDir = path.join(bundlesRoot, '0.25.0-aborted')
    fs.mkdirSync(path.join(currentDir, 'agent-payload'), { recursive: true })
    fs.mkdirSync(path.join(orphanedNewerDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(currentDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.24.0'))
    )
    fs.writeFileSync(
      path.join(orphanedNewerDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.25.0'))
    )
    const currentMarker = path.join(currentDir, 'complete.json')
    const orphanedMarker = path.join(orphanedNewerDir, 'complete.json')
    // Newer 0.25.0 marker points at a deleted Downloads AppImage (aborted upgrade).
    fs.writeFileSync(
      orphanedMarker,
      JSON.stringify({
        key: '0.25.0-aborted',
        version: '0.25.0',
        appImagePath: path.join(homeDir, 'Downloads', 'deleted-0.25.0.AppImage'),
        channel: 'stable'
      })
    )
    fs.writeFileSync(
      currentMarker,
      JSON.stringify({
        key: '0.24.0-installed',
        version: '0.24.0',
        appImagePath: installedAppImage,
        channel: 'stable'
      })
    )
    fs.utimesSync(orphanedMarker, new Date('2026-12-08T00:00:00Z'), new Date('2026-12-08T00:00:00Z'))
    fs.utimesSync(currentMarker, new Date('2026-12-09T00:00:00Z'), new Date('2026-12-09T00:00:00Z'))

    const showMessageBox = vi.fn()
    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.24.0'),
      execPath: '/tmp/.mount_Hermes24/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes24', APPIMAGE: installedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.24.0-installed',
      log: () => undefined
    })

    expect(result).toEqual({ action: 'continue', reason: 'already-active' })
    expect(showMessageBox).not.toHaveBeenCalled()

    // Also verify when the aborted 0.25.0 marker has a NEWER mtime than the installed 0.24.0 marker.
    fs.utimesSync(orphanedMarker, new Date('2026-12-10T00:00:00Z'), new Date('2026-12-10T00:00:00Z'))
    const resultNewerOrphan = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.24.0'),
      execPath: '/tmp/.mount_Hermes24/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes24', APPIMAGE: installedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.24.0-installed',
      log: () => undefined
    })

    expect(resultNewerOrphan).toEqual({ action: 'continue', reason: 'already-active' })
    expect(showMessageBox).not.toHaveBeenCalled()
  })

  it('retries an unfinished Stable AppImage upgrade when stopping the older app failed after staging the new payload', async () => {
    const homeDir = makeTempDir()
    const installedAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    const downloadedAppImage = path.join(homeDir, 'Downloads', 'Hermes-0.25.0.AppImage')
    fs.mkdirSync(path.dirname(installedAppImage), { recursive: true })
    fs.mkdirSync(path.dirname(downloadedAppImage), { recursive: true })
    fs.writeFileSync(installedAppImage, 'old-0.24.0-binary')
    fs.writeFileSync(downloadedAppImage, 'new-0.25.0-binary')

    // Installed 0.24.0 build WITHOUT a ~/.local/bin/hermes CLI link.
    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldDir = path.join(bundlesRoot, '0.24.0-installed')
    const newDir = path.join(bundlesRoot, '0.25.0-new')
    fs.mkdirSync(path.join(oldDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(oldDir, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.24.0'))
    )
    const oldMarker = path.join(oldDir, 'complete.json')
    fs.writeFileSync(
      oldMarker,
      JSON.stringify({ key: '0.24.0-installed', version: '0.24.0', appImagePath: installedAppImage, channel: 'stable' })
    )
    fs.utimesSync(oldMarker, new Date('2026-12-08T00:00:00Z'), new Date('2026-12-08T00:00:00Z'))

    // Attempt 1 (secondary handoff): user approves, payload copy succeeds (writing newest complete.json),
    // but stopping the running 0.24.0 app fails.
    const showMessageBox1 = vi.fn().mockResolvedValueOnce({ response: 0 }).mockResolvedValueOnce({ response: 0 })
    const prepareNewPayload = async (opts?: { staged?: boolean }) => {
      fs.mkdirSync(path.join(newDir, 'agent-payload'), { recursive: true })
      fs.writeFileSync(
        path.join(newDir, 'agent-payload', 'install-stamp.json'),
        JSON.stringify(makeStableStamp('v0.25.0'))
      )
      fs.writeFileSync(
        path.join(newDir, 'complete.json'),
        JSON.stringify({
          key: '0.25.0-new',
          version: '0.25.0',
          appImagePath: downloadedAppImage,
          channel: 'stable',
          ...(opts?.staged ? { staged: true } : {})
        })
      )

      return { payloadRoot: path.join(newDir, 'agent-payload'), buildDir: newDir }
    }

    const attempt1 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: showMessageBox1 },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: downloadedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      isSecondaryHandoff: true,
      prepareNewPayload,
      stopInstalledApp: async () => ({ stopped: false, error: 'still running' }),
      log: () => undefined
    })
    expect(attempt1).toEqual({
      action: 'exit',
      reason: 'user-declined-secondary'
    })
    expect(fs.readFileSync(installedAppImage, 'utf8')).toBe('old-0.24.0-binary')

    // Attempt 2 (user retries launching 0.25.0): MUST NOT return already-active; MUST detect 0.24.0,
    // stop it, swap the AppImage, activate complete.json (clearing staged), and relaunch!
    const showMessageBox2 = vi.fn().mockResolvedValueOnce({ response: 0 })
    const relaunched: string[] = []
    const attempt2 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: showMessageBox2 },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: downloadedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      isSecondaryHandoff: true,
      prepareNewPayload,
      stopInstalledApp: async () => ({ stopped: true }),
      relaunchTarget: target => relaunched.push(target),
      log: () => undefined
    })
    expect(attempt2).toEqual({ action: 'relaunching', target: installedAppImage, upgraded: true })
    expect(relaunched).toEqual([installedAppImage])
    expect(fs.readFileSync(installedAppImage, 'utf8')).toBe('new-0.25.0-binary')

    // Attempt 3 (relaunch from installed 0.25.0): now activated (staged cleared), so classifies as already-active!
    const showMessageBox3 = vi.fn()
    const attempt3 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: showMessageBox3 },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: installedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      log: () => undefined
    })
    expect(attempt3).toEqual({ action: 'continue', reason: 'already-active' })
    expect(showMessageBox3).not.toHaveBeenCalled()
  })
})
