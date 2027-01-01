import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { payloadCopiesRoot } from './appimage-payload'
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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

    // 2. Activation marker failure must NOT prune the old payload or report completion/relaunch.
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
      pruneStalePayloads: pruneSpy,
      relaunchTarget: relaunchSpy
    })
    expect(activateFailed).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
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
      JSON.stringify({
        key: '0.25.0-new',
        version: '0.25.0',
        appImagePath: downloadedAppImage,
        channel: 'stable',
        staged: true
      })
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
      checkStateCompat: compatOk,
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
      checkStateCompat: compatOk,
      log: () => undefined
    })
    expect(adoptOk).toEqual({ action: 'continue', reason: 'no-existing-bundle' })
    const adoptedMarker = JSON.parse(
      fs.readFileSync(path.join(bundlesRoot, '0.25.0-new', 'complete.json'), 'utf8')
    ) as {
      appImagePath?: string
      staged?: boolean
    }
    expect(adoptedMarker.appImagePath).toBe(movedPath)
    expect('staged' in adoptedMarker).toBe(false)
  })

  it('keeps stagedUpgrade durable across post-swap pre-refresh failure using real refreshLinuxBundledGatewayService until retry succeeds', async () => {
    const { refreshLinuxBundledGatewayService } = await import('./bundle-process-handoff')
    const homeDir = makeTempDir()
    const oldVersioned = path.join(homeDir, 'Downloads', 'HermesBundled-0.24.0-linux-x86_64.AppImage')
    const newVersioned = path.join(homeDir, 'Downloads', 'HermesBundled-0.25.0-linux-x86_64.AppImage')
    fs.mkdirSync(path.dirname(oldVersioned), { recursive: true })
    fs.writeFileSync(oldVersioned, 'old-0.24.0-binary')
    fs.writeFileSync(newVersioned, 'new-0.25.0-binary')

    // Installed 0.24.0 versioned build WITHOUT a ~/.local/bin/hermes CLI link, plus a stopped named-profile systemd unit.
    const bundlesRoot = path.join(homeDir, '.local', 'share', 'hermes', 'bundles')
    const oldDir = path.join(bundlesRoot, '0.24.0-installed')
    const oldPayloadDir = path.join(oldDir, 'agent-payload')
    fs.mkdirSync(oldPayloadDir, { recursive: true })
    fs.writeFileSync(path.join(oldPayloadDir, 'install-stamp.json'), JSON.stringify(makeStableStamp('v0.24.0')))
    fs.writeFileSync(
      path.join(oldDir, 'complete.json'),
      JSON.stringify({ key: '0.24.0-installed', version: '0.24.0', appImagePath: oldVersioned, channel: 'stable' })
    )

    const unitDir = path.join(homeDir, '.config', 'systemd', 'user')
    fs.mkdirSync(unitDir, { recursive: true })
    const namedUnit = path.join(unitDir, 'hermes-gateway-work.service')
    fs.writeFileSync(
      namedUnit,
      `[Service]\nExecStart=${oldPayloadDir}/tools/python/bin/python3 -m hermes_cli.main gateway run\n`,
      'utf8'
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

    const reloadCalls: number[] = []
    const realRefreshGateway = (payloadRoot: string, previousPayloadDir?: string | null) =>
      refreshLinuxBundledGatewayService(payloadRoot, {
        homeDir,
        env: { XDG_CONFIG_HOME: path.join(homeDir, '.config') },
        previousPayloadDir,
        reloadDaemon: async () => {
          reloadCalls.push(1)
        },
        log: () => undefined
      })

    // Fail publication of this unit only, independent of runner permissions.
    let failUnitWrite = true
    const rename = fs.promises.rename.bind(fs.promises)
    const writeSpy = vi.spyOn(fs.promises, 'rename').mockImplementation((from, to) => {
      if (failUnitWrite && String(to) === namedUnit) {
        return Promise.reject(Object.assign(new Error('EACCES: permission denied'), { code: 'EACCES' }))
      }

      return rename(from, to)
    })

    try {
      // Attempt 1: sets the old versioned AppImage aside, then real gateway unit rewrite fails BEFORE marker activation!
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
        refreshCliLinks: vi.fn(),
        refreshGatewayService: realRefreshGateway,
        pruneStalePayloads: prune1,
        checkStateCompat: compatOk,
        log: () => undefined
      })
      expect(attempt1).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
      expect(fs.existsSync(oldVersioned)).toBe(false)
      expect(prune1).not.toHaveBeenCalled()
      // A1: Marker was NEVER cleared before refresh succeeded, so staged + stagedUpgrade remain durable on disk.
      const afterAttempt1 = JSON.parse(fs.readFileSync(path.join(newDir, 'complete.json'), 'utf8')) as {
        staged?: boolean
        stagedUpgrade?: { previousBuildKey: string | null; previousPayloadDir: string | null }
      }
      expect(afterAttempt1.staged).toBe(true)
      expect(afterAttempt1.stagedUpgrade).toEqual({
        previousBuildKey: '0.24.0-installed',
        previousPayloadDir: oldPayloadDir
      })

      // Attempt 2 (relaunch from post-swap, pre-refresh state while unit writes STILL fail):
      // A2: Real refreshLinuxBundledGatewayService returns false -> adoption MUST NOT clear stagedUpgrade!
      const prune2 = vi.fn()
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
        refreshGatewayService: realRefreshGateway,
        pruneStalePayloads: prune2,
        checkStateCompat: compatOk,
        log: () => undefined
      })
      expect(attempt2).toMatchObject({ action: 'continue', reason: 'upgrade-failed', suppressCliProvision: true })
      expect(prune2).not.toHaveBeenCalled()
      const afterAttempt2 = JSON.parse(fs.readFileSync(path.join(newDir, 'complete.json'), 'utf8')) as {
        staged?: boolean
        stagedUpgrade?: { previousBuildKey: string | null; previousPayloadDir: string | null }
      }
      expect(afterAttempt2.staged).toBe(true)
      expect(afterAttempt2.stagedUpgrade).toEqual({
        previousBuildKey: '0.24.0-installed',
        previousPayloadDir: oldPayloadDir
      })

      // Allow real write -> Attempt 3 rewrites the stopped named-profile unit, reloads stubbed daemon, activates marker, and prunes!
      failUnitWrite = false
      const refreshCli3 = vi.fn()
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
        refreshGatewayService: realRefreshGateway,
        pruneStalePayloads: prune3,
        checkStateCompat: compatOk,
        log: () => undefined
      })
      expect(attempt3).toEqual({ action: 'continue', reason: 'upgraded' })
      expect(refreshCli3).toHaveBeenCalledWith(newPayloadDir)
      expect(prune3).toHaveBeenCalledWith(bundlesRoot, newDir, '0.24.0-installed')
      expect(reloadCalls).toEqual([1])
      expect(fs.readFileSync(namedUnit, 'utf8')).toContain(`${newPayloadDir}/tools/python/bin/python3`)
      const finalized = JSON.parse(fs.readFileSync(path.join(newDir, 'complete.json'), 'utf8')) as Record<
        string,
        unknown
      >
      expect(finalized.appImagePath).toBe(newVersioned)
      expect('staged' in finalized).toBe(false)
      expect('stagedUpgrade' in finalized).toBe(false)
    } finally {
      writeSpy.mockRestore()
    }
  })

  it('blocks stagedUpgrade sole-install adoption when saved-state compatibility fails, keeping staged marker and service untouched', async () => {
    const homeDir = makeTempDir()
    const env = {
      APPDIR: '/tmp/.mount_Hermes25',
      APPIMAGE: path.join(homeDir, 'Apps', 'Hermes-0.25.0.AppImage'),
      XDG_DATA_HOME: path.join(homeDir, '.local', 'share')
    }
    const buildDir = path.join(payloadCopiesRoot(env, homeDir), '0.25.0-staged')
    const payloadRoot = path.join(buildDir, 'agent-payload')
    fs.mkdirSync(payloadRoot, { recursive: true })
    const markerPath = path.join(buildDir, 'complete.json')
    fs.writeFileSync(
      markerPath,
      JSON.stringify({
        key: '0.25.0-staged',
        version: '0.25.0',
        appImagePath: env.APPIMAGE,
        channel: 'stable',
        staged: true,
        stagedUpgrade: { previousBuildKey: '0.24.0-old', previousPayloadDir: '/old/payload' }
      })
    )
    const refreshCli = vi.fn()
    const refreshGateway = vi.fn()
    const prune = vi.fn()
    const checkStateCompat = vi.fn(async () => ({
      ok: false as const,
      stopClass: 'incompatible_saved_state' as const,
      status: 'incompatible_upgrade',
      reason: 'default (incompatible_upgrade: retired)',
      explanation: { message: 'Hermes kept your install', detail: 'detail' },
      blockedProfiles: []
    }))

    const result = await guardLinuxAppImageLaunch({
      dialog: { showMessageBox: vi.fn(async () => ({ response: 0, checkboxChecked: false })) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env,
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-staged',
      refreshCliLinks: refreshCli,
      refreshGatewayService: refreshGateway,
      pruneStalePayloads: prune,
      checkStateCompat,
      log: () => undefined
    })

    expect(result).toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'incompatible_saved_state'
    })
    expect(checkStateCompat).toHaveBeenCalledWith(payloadRoot)
    expect(refreshCli).not.toHaveBeenCalled()
    expect(refreshGateway).not.toHaveBeenCalled()
    expect(prune).not.toHaveBeenCalled()
    expect(JSON.parse(fs.readFileSync(markerPath, 'utf8')).staged).toBe(true)
  })

  it('blocks staged-only sole-install adoption even without stagedUpgrade metadata', async () => {
    const homeDir = makeTempDir()
    const env = {
      APPDIR: '/tmp/.mount_Hermes25',
      APPIMAGE: path.join(homeDir, 'Apps', 'Hermes-0.25.0.AppImage'),
      XDG_DATA_HOME: path.join(homeDir, '.local', 'share')
    }
    const buildDir = path.join(payloadCopiesRoot(env, homeDir), '0.25.0-staged-only')
    const payloadRoot = path.join(buildDir, 'agent-payload')
    fs.mkdirSync(payloadRoot, { recursive: true })
    const markerPath = path.join(buildDir, 'complete.json')
    fs.writeFileSync(
      markerPath,
      JSON.stringify({
        key: '0.25.0-staged-only',
        version: '0.25.0',
        appImagePath: env.APPIMAGE,
        channel: 'stable',
        staged: true
      })
    )
    const checkStateCompat = vi.fn(async () => ({
      ok: false as const,
      stopClass: 'state_compat_unverified' as const,
      status: 'unverified',
      reason: 'cannot verify',
      explanation: { message: 'Hermes kept your install', detail: 'detail' },
      blockedProfiles: []
    }))

    const result = await guardLinuxAppImageLaunch({
      // Quit. The first button, Try again, runs the check again.
      dialog: { showMessageBox: vi.fn(async () => ({ response: 1, checkboxChecked: false })) },
      appName: 'Hermes',
      isPackaged: true,
      installStamp: makeStableStamp('v0.25.0'),
      execPath: '/tmp/.mount_Hermes25/hermes-desktop',
      homeDir,
      platform: 'linux',
      env,
      argv: ['hermes-desktop'],
      runningBuildKey: '0.25.0-staged-only',
      checkStateCompat,
      log: () => undefined
    })

    expect(result).toMatchObject({
      action: 'exit',
      reason: 'state-compat-blocked',
      stopClass: 'state_compat_unverified'
    })
    expect(checkStateCompat).toHaveBeenCalledExactlyOnceWith(payloadRoot)
    expect(JSON.parse(fs.readFileSync(markerPath, 'utf8')).staged).toBe(true)
  })
})
