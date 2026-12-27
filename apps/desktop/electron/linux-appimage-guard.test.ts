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
import { stateCompatBlocked, unverifiedStateCompat } from './state-compat-guard'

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

const compatOk: LinuxAppImageGuardDeps['checkStateCompat'] = async () => ({
  ok: true,
  status: 'compatible',
  targetVersion: '0.25.0',
  profilesChecked: 1,
  reason: 'compatible'
})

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
    checkStateCompat: vi.fn(async () => ({
      ok: true as const,
      status: 'compatible' as const,
      targetVersion: '0.25.0',
      profilesChecked: 1,
      reason: 'compatible'
    })),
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
    const recorded: Array<string | null> = []

    deps.recordPreviousAppImage = file => recorded.push(file)
    deps.detectInstalledBundle = async () => existing
    deps.stopInstalledApp = async () => {
      order.push('stop')

      return { stopped: true }
    }
    deps.prepareNewPayload = async () => {
      order.push('prepare')
      const buildDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-newbuild')
      const payloadRoot = path.join(buildDir, 'agent-payload')
      fs.mkdirSync(payloadRoot, { recursive: true })
      fs.writeFileSync(path.join(buildDir, 'complete.json'), JSON.stringify({ key: '0.25.0-newbuild', staged: true }))

      return { payloadRoot, buildDir }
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
    expect(recorded.map(file => fs.readFileSync(file!, 'utf8'))).toEqual(['old-binary-0.24.0'])
  })

  describe('after an in-app update', () => {
    function updated(installed: string, running: string, overrides: Partial<LinuxAppImageGuardDeps> = {}) {
      const homeDir = makeTempDir()
      const at = (name: string) => path.join(homeDir, name)
      fs.writeFileSync(at(running), 'new-binary-0.25.0')

      const made = makeDeps({
        env: { APPDIR: '/tmp/.mount_HermesNew', APPIMAGE: at(running), APPIMAGE_SILENT_INSTALL: 'true' },
        detectInstalledBundle: async () => ({
          version: '0.24.0',
          buildKey: '0.24.0-oldbuild',
          payloadDir: null,
          appImagePath: at(installed),
          source: 'bundle-store'
        }),
        prepareNewPayload: async () => ({ payloadRoot: '/store/new/agent-payload', buildDir: '/store/new' }),
        setCompletedBuildStaged: async () => true,
        updateCompletedAppImagePath: async () => true,
        ...overrides
      })

      return { ...made, at }
    }

    it.each([
      ['in place', 'Hermes.AppImage', 'Hermes.AppImage'],
      ['under the new versioned name', 'Hermes-0.24.0.AppImage', 'Hermes-0.25.0.AppImage']
    ])('finishes the update without asking when the file was replaced %s', async (_case, installed, running) => {
      const recordPreviousAppImage = vi.fn()
      const { deps, dialog } = updated(installed, running, { recordPreviousAppImage })

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({ action: 'continue', reason: 'upgraded' })
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      // Nothing new to keep, but an older version may be waiting for this one to connect.
      expect(recordPreviousAppImage).toHaveBeenCalledExactlyOnceWith(null)
    })

    it('leaves an old file alone that comes back while the update unpacks', async () => {
      const { deps, dialog, at } = updated('Hermes-0.24.0.AppImage', 'Hermes-0.25.0.AppImage', {
        prepareNewPayload: async () => {
          fs.writeFileSync(at('Hermes-0.24.0.AppImage'), 'restored-0.24.0')

          return { payloadRoot: '/store/new/agent-payload', buildDir: '/store/new' }
        }
      })

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({ action: 'continue', reason: 'upgraded' })
      expect(dialog.showMessageBox).not.toHaveBeenCalled()
      expect(fs.readFileSync(at('Hermes-0.24.0.AppImage'), 'utf8')).toBe('restored-0.24.0')
    })

    it('still asks before replacing a different installed file, whatever flag the launch inherited', async () => {
      const { deps, dialog, at } = updated('Hermes.AppImage', 'Hermes-0.25.0.AppImage')
      fs.writeFileSync(at('Hermes.AppImage'), 'old-binary-0.24.0')
      dialog.showMessageBox.mockResolvedValue({ response: 1, checkboxChecked: false })

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({ reason: 'user-declined' })
      expect(dialog.showMessageBox).toHaveBeenCalledWith(
        expect.objectContaining({ message: 'Update installed Hermes Agent from 0.24.0 to 0.25.0?' })
      )
      expect(fs.readFileSync(at('Hermes.AppImage'), 'utf8')).toBe('old-binary-0.24.0')
    })

    it('still asks when the user replaced the file by hand', async () => {
      const { deps, dialog } = updated('Hermes.AppImage', 'Hermes.AppImage')
      delete deps.env!.APPIMAGE_SILENT_INSTALL

      await guardLinuxAppImageLaunch(deps)

      expect(dialog.showMessageBox).toHaveBeenCalledTimes(1)
    })

    it('starts without waiting for the old copy to be deleted', async () => {
      const pruneStalePayloads = vi.fn(() => new Promise<never>(() => undefined))
      const { deps } = updated('Hermes.AppImage', 'Hermes.AppImage', { pruneStalePayloads })

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({ action: 'continue', reason: 'upgraded' })
      expect(pruneStalePayloads).toHaveBeenCalledWith(expect.any(String), '/store/new', '0.24.0-oldbuild')
    })

    it('finishes deleting the old copy before a relaunch ends this process', async () => {
      const order: string[] = []

      const { deps, at } = updated('Hermes.AppImage', 'Hermes-0.25.0.AppImage', {
        pruneStalePayloads: async () => {
          await new Promise(resolve => setImmediate(resolve))
          order.push('deleted')
        },
        relaunchTarget: () => order.push('relaunched')
      })
      fs.writeFileSync(at('Hermes.AppImage'), 'old-binary-0.24.0')

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({ action: 'relaunching' })
      expect(order).toEqual(['deleted', 'relaunched'])
    })
  })

  it('sets a superseded versioned AppImage file aside after verifying the new payload, without relaunching primary launch', async () => {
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
    const newBuildDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-new')
    const newPayloadRoot = path.join(newBuildDir, 'agent-payload')
    fs.mkdirSync(newPayloadRoot, { recursive: true })
    fs.writeFileSync(path.join(newBuildDir, 'complete.json'), JSON.stringify({ key: '0.25.0-new', staged: true }))
    deps.prepareNewPayload = async () => ({
      payloadRoot: newPayloadRoot,
      buildDir: newBuildDir
    })
    const refreshCli = vi.fn()
    const refreshSvc = vi.fn()
    const recordPreviousAppImage = vi.fn()
    deps.recordPreviousAppImage = recordPreviousAppImage
    deps.refreshCliLinks = refreshCli
    deps.refreshGatewayService = refreshSvc

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({
      action: 'continue',
      reason: 'upgraded'
    })

    const kept = path.join(homeDir, 'Downloads', 'HermesBundled-0.24.0-linux-x86_64-previous.AppImage')
    expect(fs.existsSync(oldVersioned)).toBe(false)
    expect(fs.readFileSync(kept, 'utf8')).toBe('old-binary-0.24.0')
    expect(recordPreviousAppImage).toHaveBeenCalledWith(kept)
    expect(fs.readFileSync(appImagePath, 'utf8')).toBe('new-binary-0.25.0')
    expect(refreshCli).toHaveBeenCalledWith(newPayloadRoot)
    expect(refreshSvc).toHaveBeenCalledWith(newPayloadRoot, null)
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
    const { deps, homeDir } = makeDeps()
    const replaceSpy = vi.fn()
    const newBuildDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-new')
    const newPayloadRoot = path.join(newBuildDir, 'agent-payload')
    fs.mkdirSync(newPayloadRoot, { recursive: true })
    fs.writeFileSync(path.join(newBuildDir, 'complete.json'), JSON.stringify({ key: '0.25.0-new', staged: true }))

    deps.detectInstalledBundle = async () => ({
      version: '0.24.0',
      buildKey: '0.24.0-old',
      payloadDir: null,
      appImagePath: '/home/u/Apps/Hermes.AppImage',
      source: 'cli-link'
    })
    deps.prepareNewPayload = async () => ({
      payloadRoot: newPayloadRoot,
      buildDir: newBuildDir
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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

  it('repairs the active build gateway unit on an already-active launch without changing the result', async () => {
    const homeDir = makeTempDir()
    const sharedPath = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(sharedPath), { recursive: true })
    fs.writeFileSync(sharedPath, 'current-0.25.0-binary')
    const currentDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-current')
    fs.mkdirSync(path.join(currentDir, 'agent-payload'), { recursive: true })
    fs.writeFileSync(path.join(currentDir, 'agent-payload', 'install-stamp.json'), JSON.stringify(makeStableStamp('v0.25.0')))
    fs.writeFileSync(
      path.join(currentDir, 'complete.json'),
      JSON.stringify({ key: '0.25.0-current', version: '0.25.0', appImagePath: sharedPath, channel: 'stable' })
    )
    const repairGatewayService = vi.fn(async () => false)

    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn() },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_HermesCurrent/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_HermesCurrent', APPIMAGE: sharedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-current',
      repairGatewayService,
      log: () => undefined
    })

    expect(result).toEqual({ action: 'continue', reason: 'already-active' })
    expect(repairGatewayService).toHaveBeenCalledWith(path.join(currentDir, 'agent-payload'))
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
        checkStateCompat: compatOk,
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

  it('blocks Linux AppImage upgrade, post-staging swap, downgrade, and omitted checkStateCompat', async () => {
    const blocked = {
      ok: false as const,
      stopClass: 'incompatible_saved_state' as const,
      status: 'incompatible_downgrade',
      reason: 'default (incompatible_downgrade: future_linux)',
      explanation: {
        message: 'Hermes kept your install: the target release cannot read saved state',
        detail: 'Remedy.'
      },
      blockedProfiles: []
    }
    const existingNewer: ExistingLinuxBundleInfo = {
      version: '0.26.0',
      buildKey: '0.26.0-old',
      payloadDir: '/home/u/.local/share/hermes/bundles/0.26.0-old/agent-payload',
      appImagePath: '/home/u/Apps/Hermes-0.26.0.AppImage',
      source: 'bundle-store'
    }
    const downgrade = makeDeps({
      detectInstalledBundle: async () => existingNewer,
      checkStateCompat: vi.fn(async () => blocked)
    })
    const dgRes = await guardLinuxAppImageLaunch(downgrade.deps)
    expect(dgRes).toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(downgrade.dialog.showMessageBox).toHaveBeenCalledWith(expect.objectContaining({ buttons: ['Quit'] }))

    const existingOlder: ExistingLinuxBundleInfo = { ...existingNewer, version: '0.24.0', buildKey: '0.24.0-old' }
    const stopInstalledApp = vi.fn()
    const replaceAppImageFile = vi.fn()
    const prepareNewPayload = vi.fn()

    // Upgrade blocked BEFORE prompt or staging.
    const preUpgrade = makeDeps({
      detectInstalledBundle: async () => existingOlder,
      prepareNewPayload,
      stopInstalledApp,
      replaceAppImageFile,
      checkStateCompat: vi.fn(async () => blocked)
    })
    await expect(guardLinuxAppImageLaunch(preUpgrade.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(prepareNewPayload).not.toHaveBeenCalled()
    expect(stopInstalledApp).not.toHaveBeenCalled()
    expect(replaceAppImageFile).not.toHaveBeenCalled()

    // Upgrade blocked AFTER staging, BEFORE stopping installed app or swapping AppImage (and receives staged payloadRoot).
    const seenRoots: Array<string | null | undefined> = []
    const postStage = makeDeps({
      detectInstalledBundle: async () => existingOlder,
      prepareNewPayload: async () => ({ payloadRoot: '/staged/build/agent-payload', buildDir: '' }),
      stopInstalledApp,
      replaceAppImageFile,
      checkStateCompat: vi.fn(async root => {
        seenRoots.push(root)
        return root
          ? { ...blocked, stopClass: 'state_compat_unverified' as const, status: 'unverified' }
          : {
              ok: true as const,
              status: 'compatible' as const,
              targetVersion: '0.25.0',
              profilesChecked: 1,
              reason: 'ok'
            }
      })
    })
    postStage.dialog.showMessageBox
      .mockResolvedValueOnce({ response: 0, checkboxChecked: false })
      .mockResolvedValue({ response: 1, checkboxChecked: false })
    await expect(guardLinuxAppImageLaunch(postStage.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })
    expect(seenRoots).toEqual([undefined, '/staged/build/agent-payload'])
    expect(stopInstalledApp).not.toHaveBeenCalled()
    expect(replaceAppImageFile).not.toHaveBeenCalled()

    // Omitted checkStateCompat fails closed on upgrade.
    const omitted = makeDeps({ detectInstalledBundle: async () => existingOlder, checkStateCompat: undefined })
    omitted.dialog.showMessageBox.mockResolvedValue({ response: 1, checkboxChecked: false })
    await expect(guardLinuxAppImageLaunch(omitted.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })

    // A rejected refusal dialog must not flip a block into action:continue.
    const rejectedDialog = makeDeps({
      detectInstalledBundle: async () => existingNewer,
      checkStateCompat: vi.fn(async () => blocked)
    })
    rejectedDialog.dialog.showMessageBox.mockRejectedValueOnce(new Error('dialog unavailable'))
    await expect(guardLinuxAppImageLaunch(rejectedDialog.deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
  })

  it('offers another try when the saved-state check could not finish, and opens once it passes', async () => {
    const checkStateCompat = vi
      .fn<NonNullable<LinuxAppImageGuardDeps['checkStateCompat']>>(compatOk)
      .mockResolvedValueOnce(unverifiedStateCompat('saved-state compatibility check timed out'))
      .mockResolvedValueOnce(unverifiedStateCompat('saved-state compatibility check timed out'))
    const { deps, dialog, appImagePath } = makeDeps({ runningBuildKey: '0.25.0-rebuild', checkStateCompat })
    deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-original',
      payloadDir: null,
      appImagePath,
      source: 'bundle-store'
    })

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toEqual({ action: 'continue', reason: 'already-active' })
    expect(checkStateCompat).toHaveBeenCalledTimes(3)
    expect(dialog.showMessageBox).toHaveBeenCalledTimes(2)
    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({
        buttons: ['Try again', 'Quit'],
        defaultId: 0,
        cancelId: 1,
        detail: expect.stringContaining('This version replaced the previous AppImage.')
      })
    )
  })

  it('stays closed when the user quits instead of trying the check again', async () => {
    const checkStateCompat = vi.fn(async () => unverifiedStateCompat('saved-state compatibility check timed out'))
    const { deps, dialog, appImagePath } = makeDeps({ runningBuildKey: '0.25.0-rebuild', checkStateCompat })
    dialog.showMessageBox.mockResolvedValue({ response: 1, checkboxChecked: false })
    deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-original',
      payloadDir: null,
      appImagePath,
      source: 'bundle-store'
    })

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })
    expect(checkStateCompat).toHaveBeenCalledTimes(1)
  })

  it.each([
    ['Try again', 0, false],
    ['Quit', 1, true]
  ] as const)('after a supervised update, %s leaves the rollback request in place: %s, %s', async (_label, response, kept) => {
    const checkStateCompat = vi
      .fn<NonNullable<LinuxAppImageGuardDeps['checkStateCompat']>>(compatOk)
      .mockResolvedValueOnce(unverifiedStateCompat('saved-state compatibility check timed out'))
    const { deps, dialog, appImagePath } = makeDeps({ runningBuildKey: '0.25.0-rebuild', checkStateCompat })
    const name = `.${path.basename(appImagePath)}.hermes-rollback-12345678-1234-1234-1234-123456789abc`
    const backup = path.join(path.dirname(appImagePath), name)
    const request = `${backup}.rollback-requested`
    fs.mkdirSync(path.dirname(backup), { recursive: true })
    fs.writeFileSync(backup, 'old')
    deps.env = { ...deps.env, HERMES_APPIMAGE_ROLLBACK_BACKUP: name }
    deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-original',
      payloadDir: null,
      appImagePath,
      source: 'bundle-store'
    })
    let requestedDuringDialog = false
    dialog.showMessageBox.mockImplementation(async () => {
      requestedDuringDialog = fs.existsSync(request)

      return { response, checkboxChecked: false }
    })

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({ action: kept ? 'exit' : 'continue' })
    expect(requestedDuringDialog).toBe(true)
    expect(fs.existsSync(request)).toBe(kept)
    expect(fs.existsSync(backup)).toBe(true)
    expect(dialog.showMessageBox).toHaveBeenCalledWith(
      expect.objectContaining({ detail: expect.stringContaining('Quit to go back to the version you had.') })
    )
  })

  it.each([
    ['state_compat_unverified', true],
    ['state_compat_unverified', false],
    ['incompatible_saved_state', true],
    ['incompatible_saved_state', false]
  ] as const)('says the previous AppImage is still there only when it is (%s, there: %s)', async (stopClass, there) => {
    const { deps, dialog, homeDir } = makeDeps({
      checkStateCompat: async () => stateCompatBlocked(stopClass, 'the reason')
    })
    const previous = path.join(homeDir, 'HermesBundled-0.24.0-linux-x86_64.AppImage')
    dialog.showMessageBox.mockResolvedValue({ response: 1, checkboxChecked: false })
    deps.detectInstalledBundle = async () => ({
      version: '0.24.0',
      buildKey: '0.24.0-old',
      payloadDir: null,
      appImagePath: previous,
      source: 'bundle-store'
    })

    if (there) {
      fs.writeFileSync(previous, 'old')
    }

    await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({ action: 'exit', stopClass })

    const [shown] = dialog.showMessageBox.mock.calls[0] as unknown as [{ message: string; detail: string }]
    const text = `${shown.message}\n${shown.detail}`
    expect(text).toContain('the reason')
    expect(text).toContain(there ? `0.24.0 is still installed at ${previous}.` : `no longer at ${previous}.`)
    expect(text).not.toMatch(/left active|kept your install|still on the version you had/i)
  })

  it('checks state-compat before already-active repair for same-version same-path when buildKey differs or is unset', async () => {
    const blocked = {
      ok: false as const,
      stopClass: 'incompatible_saved_state' as const,
      status: 'incompatible_upgrade',
      reason: 'default (incompatible_upgrade: rebuild_feat)',
      explanation: { message: 'Hermes kept your install', detail: 'Remedy.' },
      blockedProfiles: []
    }

    for (const runningBuildKey of ['0.25.0-rebuild', null] as const) {
      const repairGatewayService = vi.fn(async () => true)
      const checkStateCompat = vi.fn(async () => blocked)
      const { deps, appImagePath } = makeDeps({
        runningBuildKey,
        repairGatewayService,
        checkStateCompat,
        detectInstalledBundle: async () => ({
          version: '0.25.0',
          buildKey: '0.25.0-original',
          payloadDir: '/home/u/.local/share/hermes/bundles/0.25.0-original/agent-payload',
          appImagePath,
          source: 'bundle-store'
        })
      })

      await expect(guardLinuxAppImageLaunch(deps)).resolves.toMatchObject({
        action: 'exit',
        reason: 'state-compat-blocked',
        stopClass: 'incompatible_saved_state'
      })
      expect(checkStateCompat).toHaveBeenCalledTimes(1)
      expect(repairGatewayService).not.toHaveBeenCalled()
    }

    // Compatible same-version rebuild at the same path proceeds to repair and already-active.
    const repairOk = vi.fn(async () => true)
    const allowed = makeDeps({ runningBuildKey: '0.25.0-rebuild', repairGatewayService: repairOk })
    allowed.deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-original',
      payloadDir: '/home/u/.local/share/hermes/bundles/0.25.0-original/agent-payload',
      appImagePath: allowed.appImagePath,
      source: 'bundle-store'
    })
    await expect(guardLinuxAppImageLaunch(allowed.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'already-active'
    })
    expect(repairOk).toHaveBeenCalledTimes(1)

    // Matching build key skips checkStateCompat and proceeds directly to repair.
    const checkMatching = vi.fn(compatOk)
    const repairMatching = vi.fn(async () => true)
    const matching = makeDeps({
      runningBuildKey: '0.25.0-same',
      checkStateCompat: checkMatching,
      repairGatewayService: repairMatching
    })
    matching.deps.detectInstalledBundle = async () => ({
      version: '0.25.0',
      buildKey: '0.25.0-same',
      payloadDir: '/home/u/.local/share/hermes/bundles/0.25.0-same/agent-payload',
      appImagePath: matching.appImagePath,
      source: 'bundle-store'
    })
    await expect(guardLinuxAppImageLaunch(matching.deps)).resolves.toEqual({
      action: 'continue',
      reason: 'already-active'
    })
    expect(checkMatching).not.toHaveBeenCalled()
    expect(repairMatching).toHaveBeenCalledTimes(1)
  })
})
