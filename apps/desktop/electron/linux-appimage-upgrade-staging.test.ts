import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import type { InstallStamp } from './install-stamp'
import { guardLinuxAppImageLaunch, type LinuxAppImageGuardDeps } from './linux-appimage-guard'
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

describe('guardLinuxAppImageLaunch staged upgrades', () => {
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

  it('aborts before stopping on staging marker failure and before links/prune on activation marker failure', async () => {
    const { deps, homeDir, appImagePath } = makeDeps()
    const installedAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    fs.mkdirSync(path.dirname(installedAppImage), { recursive: true })
    fs.mkdirSync(path.dirname(appImagePath), { recursive: true })
    fs.writeFileSync(installedAppImage, 'old-0.24.0')
    fs.writeFileSync(appImagePath, 'new-0.25.0')

    const newBuildDir = path.join(homeDir, '.local', 'share', 'hermes', 'bundles', '0.25.0-new')
    const newPayloadRoot = path.join(newBuildDir, 'agent-payload')
    fs.mkdirSync(newPayloadRoot, { recursive: true })
    fs.writeFileSync(path.join(newBuildDir, 'complete.json'), JSON.stringify({ key: '0.25.0-new' }))

    // 1. Staging marker failure must abort BEFORE stopping the installed app or replacing files.
    const stopSpy = vi.fn().mockResolvedValue({ stopped: true })
    const replaceSpy = vi.fn()
    const stageFailed = await guardLinuxAppImageLaunch({
      ...deps,
      detectInstalledBundle: async () => ({
        version: '0.24.0',
        buildKey: '0.24.0-old',
        payloadDir: null,
        appImagePath: installedAppImage,
        source: 'bundle-store'
      }),
      prepareNewPayload: async () => ({ payloadRoot: newPayloadRoot, buildDir: newBuildDir }),
      setCompletedBuildStaged: async () => false,
      stopInstalledApp: stopSpy,
      replaceAppImageFile: replaceSpy
    })
    expect(stageFailed).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
    expect(stopSpy).not.toHaveBeenCalled()
    expect(replaceSpy).not.toHaveBeenCalled()

    // 2. Activation marker failure must NOT refresh CLI links, refresh gateway, prune, or report completion.
    const refreshCli = vi.fn()
    const refreshSvc = vi.fn()
    const pruneSpy = vi.fn()
    const relaunchSpy = vi.fn()
    const activateFailed = await guardLinuxAppImageLaunch({
      ...deps,
      dialog: { showMessageBox: vi.fn().mockResolvedValue({ response: 0 }) },
      detectInstalledBundle: async () => ({
        version: '0.24.0',
        buildKey: '0.24.0-old',
        payloadDir: null,
        appImagePath: installedAppImage,
        source: 'bundle-store'
      }),
      prepareNewPayload: async () => ({ payloadRoot: newPayloadRoot, buildDir: newBuildDir }),
      setCompletedBuildStaged: async () => true,
      stopInstalledApp: async () => ({ stopped: true }),
      updateCompletedAppImagePath: async () => false,
      refreshCliLinks: refreshCli,
      refreshGatewayService: refreshSvc,
      pruneStalePayloads: pruneSpy,
      relaunchTarget: relaunchSpy
    })
    expect(activateFailed).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
    expect(refreshCli).not.toHaveBeenCalled()
    expect(refreshSvc).not.toHaveBeenCalled()
    expect(pruneSpy).not.toHaveBeenCalled()
    expect(relaunchSpy).not.toHaveBeenCalled()
  })

  it('keeps staged flag across primary upgrade-stop-failed boot reuse so next launch retries upgrade', async () => {
    const { preparePayloadCopy } = await import('./appimage-payload')
    const homeDir = makeTempDir()
    const installedAppImage = path.join(homeDir, 'Apps', 'Hermes.AppImage')
    const downloadedAppImage = path.join(homeDir, 'Downloads', 'Hermes-0.25.0.AppImage')
    fs.mkdirSync(path.dirname(installedAppImage), { recursive: true })
    fs.mkdirSync(path.dirname(downloadedAppImage), { recursive: true })
    fs.writeFileSync(installedAppImage, 'old-0.24.0-binary')
    fs.writeFileSync(downloadedAppImage, 'new-0.25.0-binary')

    // Mounted payload source for real preparePayloadCopy staging + subsequent normal boot reuse.
    const mountRes = path.join(homeDir, 'mount-resources')
    fs.mkdirSync(path.join(mountRes, 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(mountRes, 'agent-payload', 'install-stamp.json'),
      JSON.stringify(makeStableStamp('v0.25.0'))
    )

    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldDir = path.join(bundlesRoot, '0.24.0-installed')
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

    const copyPlan = {
      root: bundlesRoot,
      key: '0.25.0-new',
      source: path.join(mountRes, 'agent-payload'),
      appimage: downloadedAppImage,
      version: '0.25.0',
      channel: 'stable'
    }
    const copyHost = {
      plan: copyPlan,
      binDir: path.join(homeDir, '.local', 'bin'),
      log: () => undefined,
      freeBytes: async () => Number.MAX_SAFE_INTEGER,
      livePaths: async () => []
    }

    const prepareNewPayload = async (opts?: { staged?: boolean }) => {
      const buildDir = await preparePayloadCopy({ ...copyHost, staged: opts?.staged })

      return buildDir ? { payloadRoot: path.join(buildDir, 'agent-payload'), buildDir } : null
    }

    // 1. Primary launch (NOT secondary handoff): stop fails -> returns continue/upgrade-stop-failed.
    const primaryAttempt = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn().mockResolvedValue({ response: 0 }) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: downloadedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      prepareNewPayload,
      stopInstalledApp: async () => ({ stopped: false, busy: true }),
      log: () => undefined
    })
    expect(primaryAttempt).toEqual({
      action: 'continue',
      reason: 'upgrade-stop-failed',
      suppressCliProvision: true
    })

    // 2. Backend boot continues and reuses the payload copy WITHOUT staged:true.
    const reused = await preparePayloadCopy(copyHost)
    expect(reused).toBe(path.join(bundlesRoot, '0.25.0-new'))

    // 3. Next launch STILL detects 0.24.0 (NOT already-active) and completes the upgrade!
    const relaunched: string[] = []
    const retryAttempt = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn().mockResolvedValue({ response: 0 }) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: downloadedAppImage },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      prepareNewPayload,
      stopInstalledApp: async () => ({ stopped: true }),
      relaunchTarget: target => relaunched.push(target),
      log: () => undefined
    })
    expect(retryAttempt).toEqual({ action: 'relaunching', target: installedAppImage, upgraded: true })
    expect(relaunched).toEqual([installedAppImage])
    expect(fs.readFileSync(installedAppImage, 'utf8')).toBe('new-0.25.0-binary')

    // 4. A9: Adopting a moved staged sole install updates appImagePath and clears staged atomically.
    const movedPath = path.join(homeDir, 'Apps', 'Hermes-Moved.AppImage')
    fs.writeFileSync(movedPath, 'new-0.25.0-binary')
    fs.rmSync(oldDir, { recursive: true, force: true })
    fs.writeFileSync(
      path.join(bundlesRoot, '0.25.0-new', 'complete.json'),
      JSON.stringify({ key: '0.25.0-new', version: '0.25.0', appImagePath: downloadedAppImage, channel: 'stable', staged: true })
    )
    const logs: string[] = []
    const adoptFail = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn() },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: movedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      updateCompletedAppImagePath: async () => false,
      log: line => logs.push(line)
    })
    expect(adoptFail).toEqual({
      action: 'continue',
      reason: 'upgrade-failed',
      suppressCliProvision: true,
      error: 'could not adopt staged AppImage payload marker'
    })
    expect(logs.some(line => line.includes('could not adopt staged sole AppImage build'))).toBe(true)

    const adoptOk = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn() },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: movedPath },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      log: () => undefined
    })
    expect(adoptOk).toEqual({ action: 'continue', reason: 'no-existing-bundle' })
    const adoptedMarker = JSON.parse(fs.readFileSync(path.join(bundlesRoot, '0.25.0-new', 'complete.json'), 'utf8')) as {
      appImagePath?: string
      staged?: boolean
    }
    expect(adoptedMarker.appImagePath).toBe(movedPath)
    expect('staged' in adoptedMarker).toBe(false)
  })

  it('resumes CLI link, gateway service refresh, and payload prune on retry when activation failed after deleting an old versioned AppImage', async () => {
    const homeDir = makeTempDir()
    const oldVersioned = path.join(homeDir, 'Downloads', 'HermesBundled-0.24.0-linux-x86_64.AppImage')
    const newVersioned = path.join(homeDir, 'Downloads', 'HermesBundled-0.25.0-linux-x86_64.AppImage')
    fs.mkdirSync(path.dirname(oldVersioned), { recursive: true })
    fs.writeFileSync(oldVersioned, 'old-0.24.0-binary')
    fs.writeFileSync(newVersioned, 'new-0.25.0-binary')

    // Installed 0.24.0 versioned build WITHOUT a ~/.local/bin/hermes CLI link.
    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldDir = path.join(bundlesRoot, '0.24.0-installed')
    const oldPayloadDir = path.join(oldDir, 'agent-payload')
    fs.mkdirSync(oldPayloadDir, { recursive: true })
    fs.writeFileSync(path.join(oldPayloadDir, 'install-stamp.json'), JSON.stringify(makeStableStamp('v0.24.0')))
    fs.writeFileSync(
      path.join(oldDir, 'complete.json'),
      JSON.stringify({ key: '0.24.0-installed', version: '0.24.0', appImagePath: oldVersioned, channel: 'stable' })
    )

    const newDir = path.join(bundlesRoot, '0.25.0-new')
    const newPayloadDir = path.join(newDir, 'agent-payload')

    const prepareNewPayload = async (opts?: { staged?: boolean }) => {
      fs.mkdirSync(newPayloadDir, { recursive: true })
      fs.writeFileSync(path.join(newPayloadDir, 'install-stamp.json'), JSON.stringify(makeStableStamp('v0.25.0')))
      fs.writeFileSync(
        path.join(newDir, 'complete.json'),
        JSON.stringify({
          key: '0.25.0-new',
          version: '0.25.0',
          appImagePath: newVersioned,
          channel: 'stable',
          ...(opts?.staged ? { staged: true } : {})
        })
      )

      return { payloadRoot: newPayloadDir, buildDir: newDir }
    }

    // Attempt 1: deletes old versioned AppImage, then activation write fails.
    const refreshCli1 = vi.fn()
    const refreshSvc1 = vi.fn()
    const prune1 = vi.fn()
    const attempt1 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn().mockResolvedValue({ response: 0 }) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: newVersioned },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      prepareNewPayload,
      stopInstalledApp: async () => ({ stopped: true }),
      updateCompletedAppImagePath: async () => false,
      refreshCliLinks: refreshCli1,
      refreshGatewayService: refreshSvc1,
      pruneStalePayloads: prune1,
      log: () => undefined
    })
    expect(attempt1).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
    expect(fs.existsSync(oldVersioned)).toBe(false)
    expect(refreshCli1).not.toHaveBeenCalled()
    expect(refreshSvc1).not.toHaveBeenCalled()
    expect(prune1).not.toHaveBeenCalled()

    // Attempt 2: gateway refresh throws -> MUST keep staged/pending upgrade state for the next retry.
    const attempt2 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn() },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: newVersioned },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      refreshCliLinks: vi.fn(),
      refreshGatewayService: async () => {
        throw new Error('systemd transient failure')
      },
      pruneStalePayloads: vi.fn(),
      log: () => undefined
    })
    expect(attempt2).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
    const stillStaged = JSON.parse(fs.readFileSync(path.join(newDir, 'complete.json'), 'utf8')) as {
      staged?: boolean
      stagedUpgrade?: { previousBuildKey: string; previousPayloadDir: string | null }
    }
    expect(stillStaged.staged).toBe(true)
    expect(stillStaged.stagedUpgrade).toEqual({
      previousBuildKey: '0.24.0-installed',
      previousPayloadDir: oldPayloadDir
    })

    // Attempt 3: retry succeeds -> resumes CLI link, gateway refresh with oldPayloadDir, prune, and clears staged!
    const refreshCli3 = vi.fn()
    const refreshSvc3 = vi.fn()
    const prune3 = vi.fn()
    const attempt3 = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn() },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env: { APPDIR: '/tmp/.mount_Hermes25', APPIMAGE: newVersioned },
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-new',
      refreshCliLinks: refreshCli3,
      refreshGatewayService: refreshSvc3,
      pruneStalePayloads: prune3,
      log: () => undefined
    })
    expect(attempt3).toEqual({ action: 'continue', reason: 'upgraded' })
    expect(refreshCli3).toHaveBeenCalledWith(newPayloadDir)
    expect(refreshSvc3).toHaveBeenCalledWith(newPayloadDir, oldPayloadDir)
    expect(prune3).toHaveBeenCalledWith(bundlesRoot, newDir, '0.24.0-installed')
    const finalized = JSON.parse(fs.readFileSync(path.join(newDir, 'complete.json'), 'utf8')) as Record<string, unknown>
    expect(finalized.appImagePath).toBe(newVersioned)
    expect('staged' in finalized).toBe(false)
    expect('stagedUpgrade' in finalized).toBe(false)
  })
})
