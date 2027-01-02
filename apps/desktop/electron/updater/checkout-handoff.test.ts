import type { spawn } from 'node:child_process'
import { EventEmitter } from 'node:events'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { markerPath, parseUpdateMarker } from '../update-marker'
import { claimantChild, cleanupMarkerFixtures, deadPid, killAndReap } from '../update-marker.test-helpers'
import * as updaterProcess from '../updater-process'

import { type CheckoutStrategyDeps, createCheckoutStrategy } from './checkout'
import type { SourceUpdate } from './checkout-source'
import { fakeHelperScript } from './marker-helper.test-helpers'

const IS_WINDOWS: boolean = process.platform === 'win32'

afterEach((): void => {
  vi.restoreAllMocks()
  cleanupMarkerFixtures()
})

/** A checkout root with the repo hand-off script staged, plus a strategy over it. */
function handoffFixture(remote: boolean, scriptText: string = ''): { root: string; deps: CheckoutStrategyDeps } {
  const root: string = fs.mkdtempSync(path.join(os.tmpdir(), 'checkout-handoff-'))
  const home: string = path.join(root, 'profile')
  const scriptDirectory: string = path.join(root, 'scripts', 'desktop-update')
  fs.mkdirSync(home)
  fs.mkdirSync(scriptDirectory, { recursive: true })
  fs.writeFileSync(path.join(scriptDirectory, IS_WINDOWS ? 'windows.ps1' : 'posix.sh'), scriptText)
  fs.writeFileSync(path.join(scriptDirectory, 'runtime.ps1'), '')
  fs.mkdirSync(path.join(root, '.hermes', 'bin'), { recursive: true })
  fs.writeFileSync(path.join(root, '.hermes', 'bin', 'hermes.exe'), '')

  const status: SourceUpdate = { supported: true, branch: 'main', targetSha: 'a'.repeat(40), updateAvailable: true }

  const deps: CheckoutStrategyDeps = {
    readSourceUpdate: async (): Promise<SourceUpdate> => status,
    hermesHome: home,
    isWindows: IS_WINDOWS,
    isMac: process.platform === 'darwin',
    defaultUpdateBranch: 'main',
    updateHandoffDwellMs: 0,
    handoffClaimTimeoutMs: 2000,
    resolveUpdateRoot: (): string => root,
    resolveUpdaterBinary: (): null => null,
    remoteGatewayActive: (): boolean => remote,
    emitUpdateProgress: vi.fn(),
    rememberLog: vi.fn(),
    startHermes: vi.fn(async (): Promise<void> => {}),
    stopBackendsForUpdate: async (): Promise<void> => {},
    repairMacUpdaterHelper: (): void => {},
    preflightStateDb: (): void => {},
    runningAppBundle: (): null => null,
    markQuittingForHandoff: vi.fn(),
    quit: vi.fn()
  }

  return { root, deps }
}

/**
 * A legacy (pre-protocol-2) script's first act: it claims the marker in its
 * own name, echoing HERMES_UPDATE_STARTED_AT on line 2 (origin/main shape).
 * The vitest parent stands in for the live script process.
 */
function scriptTakesMarker(home: string, options: Parameters<typeof updaterProcess.spawnUpdaterProcess>[2]): void {
  fs.writeFileSync(markerPath(home), `${process.ppid}\n${options.env?.HERMES_UPDATE_STARTED_AT}\n`)
}

// One gateway per host (#117529): a Desktop served by a remote gateway must
// tell the hand-off script not to (re)start a local one, and a locally-owned
// Desktop must keep the default so its gateway comes back after the update.
it.each([true, false])(
  'hand-off passes the no-gateway flag iff a remote gateway serves the app: %s',
  async (remote: boolean): Promise<void> => {
    const { root, deps } = handoffFixture(remote)
    const spawned: string[][] = []
    const spawnOptions: Parameters<typeof updaterProcess.spawnUpdaterProcess>[2][] = []
    vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation(
      (
        _command: string,
        args: string[],
        options: Parameters<typeof updaterProcess.spawnUpdaterProcess>[2]
      ): updaterProcess.UpdaterChild => {
        spawned.push(args)
        spawnOptions.push(options)
        scriptTakesMarker(deps.hermesHome, options)

        return { unref: (): void => {} }
      }
    )

    try {
      expect(await createCheckoutStrategy(deps).apply()).toMatchObject({ ok: true, handedOff: true })
      expect(spawned).toHaveLength(1)
      const args: string[] = spawned[0]!
      // The Windows cmd wrapper must inherit its hidden console; the POSIX
      // script needs to outlive Electron as a detached child (#116161).
      expect(spawnOptions[0]?.detached).toBe(!IS_WINDOWS)
      if (IS_WINDOWS) {
        const { parameters } = JSON.parse(spawnOptions[0]!.env!.HERMES_UPDATE_HANDOFF!)
        expect(parameters.Branch).toBe('main')
        expect(parameters.NoGateway).toBe(remote ? true : undefined)
      } else {
        expect(args).toContain('--branch')
        expect(args.includes('--no-gateway')).toBe(remote)
      }
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  }
)

// The script comes from the checkout, so it can be older than this app: it is asked to stop work only
// when it knows how, and running work is then named first.
const SHIPPED_SCRIPT = path.resolve(import.meta.dirname, '../../../../scripts/desktop-update/posix.sh')

it.skipIf(IS_WINDOWS).each([
  ['the script this app ships with', () => fs.readFileSync(SHIPPED_SCRIPT, 'utf8'), true],
  ['an older script', () => 'case "$1" in\n    --no-gateway) shift ;;\nesac\n', false]
])('names running work and stops it only through a script that can: %s', async (_name, script, supported) => {
  const { root, deps } = handoffFixture(false, script())
  const chat = { kind: 'chat', title: 'Long report' }
  let work: unknown[] = [chat]
  let args: string[] | undefined
  let canStop = true
  deps.activeWork = async () => ({ work, canStop })
  deps.handoffClaimTimeoutMs = 10_000

  // Each script claims the update the way it really does: the shipped one by run id, the older one by marker.
  const runs = supported ? mockProtocol2Spawn(deps.hermesHome, 'adopts') : []

  if (!supported) {
    vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation((_command, spawnArgs, options) => {
      args = spawnArgs
      scriptTakesMarker(deps.hermesHome, options)

      return { unref: (): void => {} }
    })
  }

  /** Apply, and whether the script it started was told to stop work (undefined: none was started). */
  const apply = async (opts?: Parameters<ReturnType<typeof createCheckoutStrategy>['apply']>[0]) => {
    args = undefined
    const result = await createCheckoutStrategy(deps).apply(opts)
    const run = runs.pop()
    await run?.claimant
    fs.rmSync(markerPath(deps.hermesHome), { force: true })

    return { result, forced: (run?.args ?? args)?.includes('--force') }
  }

  const started = (forced: boolean) => ({ result: { ok: true, handedOff: true }, forced })
  const stop = { confirmActiveWork: true, stopActiveWork: true }

  try {
    expect(await apply()).toMatchObject(
      supported
        ? {
            result: { ok: false, error: 'active-work', activeWork: [chat], canStopActiveWork: true },
            forced: undefined
          }
        : started(false)
    )
    if (supported) {
      canStop = false // another supervisor runs that gateway: named, with only the wait on offer
      expect((await apply()).result).toMatchObject({
        error: 'active-work',
        activeWork: [chat],
        canStopActiveWork: false
      })
    }

    expect(await apply({ confirmActiveWork: true })).toMatchObject(started(false))
    expect(await apply(stop)).toMatchObject(started(supported))

    // Unconfirmed, nothing is stopped, even when the work could not be listed.
    work = []
    expect(await apply({ stopActiveWork: true })).toMatchObject(started(false))
    work = [chat]

    // The fresh check decides: with nothing to install no work is stopped, and a failed check says so.
    deps.readSourceUpdate = async () => ({ supported: true, branch: 'main', updateAvailable: false })
    expect(await apply(stop)).toMatchObject(started(false))
    deps.readSourceUpdate = async () => ({ supported: true, branch: 'main', error: 'fetch-failed' })
    expect(await apply()).toMatchObject({ result: { ok: false, error: 'fetch-failed' }, forced: undefined })
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

it('cancels the live Windows wrapper tree when a legacy script misses the claim deadline', async () => {
  const { root, deps } = handoffFixture(false)
  fs.writeFileSync(path.join(root, 'scripts', 'desktop-update', 'windows.ps1'), '')
  const resolve = updaterProcess.resolveUpdateScriptHandoff
  vi.spyOn(updaterProcess, 'resolveUpdateScriptHandoff').mockImplementation(dir => resolve(dir, { isWindows: true }))
  const spawnWrapper = updaterProcess.spawnUpdaterProcess
  const unref = vi.fn()
  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation((cmd, args, options) =>
    spawnWrapper(cmd, args, options, {
      isWindows: true,
      spawnProcess: (_cmd, argv, opts) => {
        expect(opts).toMatchObject({ detached: false, windowsHide: true, stdio: 'ignore' })
        // start /b returns before the delayed script claims; direct invocation waits.
        return { pid: 4242, exitCode: argv.includes('start') ? 0 : null, unref }
      }
    })
  )
  const stop = updaterProcess.killHandoffTree
  const closed = vi.fn()
  const cancel = vi.fn(() => {
    const child = new EventEmitter()
    child.once('close', closed)
    setImmediate(() => child.emit('close', 0))
    return child
  })
  vi.spyOn(updaterProcess, 'killHandoffTree').mockImplementation(child =>
    stop(child, { isWindows: true, spawnProcess: cancel as unknown as typeof spawn })
  )

  try {
    const result = await createCheckoutStrategy({ ...deps, isWindows: true, handoffClaimTimeoutMs: 100 }).apply()
    expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
    expect(unref).toHaveBeenCalledOnce()
    expect(cancel).toHaveBeenCalledWith(
      expect.stringMatching(/taskkill\.exe$/i),
      ['/PID', '4242', '/T', '/F'],
      expect.objectContaining({ windowsHide: true })
    )
    expect(closed).toHaveBeenCalledBefore(vi.mocked(deps.startHermes))
    expect(deps.startHermes).toHaveBeenCalledOnce()
    expect(deps.quit).not.toHaveBeenCalled()
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

// A hand-off that never became viable (#66753) must not quit into nothing:
// the app stays, the backend restarts, and the user reads plain copy with
// the raw spawn outcome confined to a Details line.
it('a failed hand-off spawn keeps the app alive and reports the failure in plain copy', async (): Promise<void> => {
  const { root, deps } = handoffFixture(false)
  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation((): updaterProcess.UpdaterChild => {
    const child: EventEmitter & updaterProcess.UpdaterChild = Object.assign(new EventEmitter(), {
      unref: (): void => {}
    })

    queueMicrotask((): void => {
      child.emit('error', Object.assign(new Error('spawn ENOENT'), { code: 'ENOENT' }))
    })

    return child
  })

  try {
    const result: Awaited<ReturnType<ReturnType<typeof createCheckoutStrategy>['apply']>> =
      await createCheckoutStrategy(deps).apply()

    expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
    expect(result.message).toMatch(/Hermes keeps running/)
    expect(result.message).toMatch(/Details: .*ENOENT/)
    expect(result.message?.indexOf('Details:')).toBeGreaterThan(0)
    expect(deps.quit).not.toHaveBeenCalled()
    expect(deps.markQuittingForHandoff).not.toHaveBeenCalled()
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

// V7: the wrapper's exit 0 is not a hand-off. Without the script taking the
// marker the Desktop stays up, restarts its backend and reports the failure.
// A legacy script (no protocol line) gets no bridge at all (SPEC 4b).
it('a hand-off whose legacy script never takes the marker keeps the app alive and wrote no bridge', async (): Promise<void> => {
  const { root, deps } = handoffFixture(false)
  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation((): updaterProcess.UpdaterChild => ({
    unref: (): void => {}
  }))

  try {
    const result = await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 300 }).apply()

    expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
    expect(result.message).toMatch(/previous version/)
    expect(deps.quit).not.toHaveBeenCalled()
    expect(deps.markQuittingForHandoff).not.toHaveBeenCalled()
    // Windows stopped its backends before spawning; POSIX never did.
    expect(vi.mocked(deps.startHermes).mock.calls.length > 0).toBe(IS_WINDOWS)
    expect(fs.existsSync(markerPath(deps.hermesHome))).toBe(false)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0)

    return true
  } catch {
    return false
  }
}

// MINOR-3: after the 20 s claim wait gives up, the UI says "the updater did
// not start". A script that starts late must not then run an update anyway:
// the Desktop withdraws its bridge AND kills the launcher tree it spawned.
it.skipIf(IS_WINDOWS)('a timed-out hand-off kills the real script tree it spawned', async (): Promise<void> => {
  const { root, deps } = handoffFixture(false)
  const grandchildPidFile: string = path.join(root, 'late-script.pid')
  let launcherPid: number | undefined
  const realSpawn: typeof updaterProcess.spawnUpdaterProcess = updaterProcess.spawnUpdaterProcess

  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation(
    (_command: string, _args: string[], options: Parameters<typeof updaterProcess.spawnUpdaterProcess>[2]) => {
      // A real launcher (detached, own process group) whose "script" is slow
      // to start: it would claim the marker 30 s later.
      const child = realSpawn(
        'bash',
        ['-c', `sleep 30 & echo $! > ${JSON.stringify(grandchildPidFile)}; wait`],
        options
      ) as ReturnType<typeof spawn>

      launcherPid = child.pid

      return child
    }
  )

  try {
    const result = await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 600 }).apply()

    expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
    expect(fs.existsSync(markerPath(deps.hermesHome))).toBe(false)
    const latePid: number = Number(fs.readFileSync(grandchildPidFile, 'utf8').trim())
    const deadline: number = Date.now() + 3000

    while ((pidAlive(launcherPid!) || pidAlive(latePid)) && Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 50))
    }

    expect(pidAlive(latePid)).toBe(false)
    expect(pidAlive(launcherPid!)).toBe(false)
  } finally {
    for (const pid of [launcherPid]) {
      try {
        process.kill(-pid!, 'SIGKILL')
      } catch {
        // gone
      }
    }

    fs.rmSync(root, { recursive: true, force: true })
  }
})

// ---------------------------------------------------------------------------
// Hand-off protocol 2 (SPEC 4a, A7 rules 3 and 6) — POSIX: the marker helper
// runs as the checkout's REAL (fake) script process.
// ---------------------------------------------------------------------------

type SpawnOptions = Parameters<typeof updaterProcess.spawnUpdaterProcess>[2]

function argAfter(args: string[], flag: string): string | undefined {
  const at = args.indexOf(flag)

  return at >= 0 ? args[at + 1] : undefined
}

function helperCalls(home: string): string[] {
  try {
    return fs.readFileSync(path.join(home, 'helper-calls.log'), 'utf8').trim().split('\n').filter(Boolean)
  } catch {
    return []
  }
}

interface Protocol2Run {
  args: string[]
  bridgeAtSpawn: string | null
  /** Settles once the claimant has published its adoption (and, for `adopts-then-dies`, been reaped). */
  claimant: Promise<void>
}

/**
 * The claimant publishes to a staging file and is SIGKILLed and reaped before
 * the adoption is renamed into place, so the Desktop's claim poll can only
 * ever read a marker whose owner is already dead. Publishing straight to the
 * marker left a window where the poll saw the claimant alive and acked it.
 */
async function adoptThenDie(marker: string, options: Parameters<typeof claimantChild>[1]): Promise<void> {
  const staged = `${marker}.adopting`
  const { child } = await claimantChild(staged, options)
  await killAndReap(child)
  fs.renameSync(staged, marker)
}

/**
 * Spawn double for the protocol-2 hand-off: records the argv and the bridge
 * the Desktop published BEFORE spawning, then (per `script`) lets a REAL
 * claimant process adopt the run, adopt-and-die, or never show up.
 */
function mockProtocol2Spawn(home: string, script: 'adopts' | 'adopts-then-dies' | 'never'): Protocol2Run[] {
  const runs: Protocol2Run[] = []

  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation(
    (_command: string, args: string[], options: SpawnOptions): updaterProcess.UpdaterChild => {
      let bridgeAtSpawn: string | null = null

      try {
        bridgeAtSpawn = fs.readFileSync(markerPath(home), 'utf8')
      } catch {
        bridgeAtSpawn = null
      }

      const run = argAfter(args, '--handoff-run')
      const startedAt = Number(options.env?.HERMES_UPDATE_STARTED_AT)

      const claimant: Promise<void> =
        script === 'adopts'
          ? claimantChild(markerPath(home), { startedAt, run }).then((): void => {})
          : script === 'adopts-then-dies'
            ? adoptThenDie(markerPath(home), { startedAt, run })
            : Promise.resolve()

      runs.push({ args, bridgeAtSpawn, claimant })

      return { unref: (): void => {} }
    }
  )

  return runs
}

describe.skipIf(IS_WINDOWS)('protocol 2 hand-off', () => {
  it('bridges with a run id, passes --handoff-run, and acknowledges the live adopting script', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    const runs = mockProtocol2Spawn(deps.hermesHome, 'adopts')

    try {
      expect(await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 10_000 }).apply()).toMatchObject({
        ok: true,
        handedOff: true
      })
      expect(runs).toHaveLength(1)
      const runId = argAfter(runs[0]!.args, '--handoff-run')!
      expect(runId).toMatch(new RegExp(`^desk-${process.pid}-[0-9a-z]+-[0-9a-f]{4}$`))
      const bridge = parseUpdateMarker(runs[0]!.bridgeAtSpawn ?? '')
      expect(bridge).toMatchObject({ pid: process.pid, run: runId })
      expect(bridge?.ct).not.toBeNull()
      expect(argAfter(runs[0]!.args, '--desktop-pid')).toBe(String(process.pid))
      expect(helperCalls(deps.hermesHome)).toEqual([])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('R5: a script that adopted the run and died before the ack is a failed hand-off', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'withdrawn')
    const runs = mockProtocol2Spawn(deps.hermesHome, 'adopts-then-dies')

    try {
      const result = await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 1_500 }).apply()
      await runs[0]!.claimant

      expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
      expect(deps.quit).not.toHaveBeenCalled()
      const runId = argAfter(runs[0]!.args, '--handoff-run')!
      expect(helperCalls(deps.hermesHome)).toEqual([
        `--marker-op withdraw --install-root ${root} --desktop-pid ${process.pid} --handoff-run ${runId}`
      ])
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  // Review 5411223284 regression 1: a bridge the helper could not withdraw
  // stays adoptable by a late (setsid, unkillable) daemon. Reporting "did not
  // start" and restarting the backend would run `hermes update` beside it.
  it.each(['busy', 'error'])(
    'a withdraw that stays `%s` keeps the bridge and quits instead of restarting the backend',
    async (answer: string): Promise<void> => {
      const { root, deps } = handoffFixture(false, fakeHelperScript())
      fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), answer === 'error' ? 'garbage' : answer)
      const runs = mockProtocol2Spawn(deps.hermesHome, 'never')
      const kill = vi.spyOn(updaterProcess, 'killHandoffTree')

      try {
        const result = await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 400 }).apply()

        expect(result).toMatchObject({ ok: true, handedOff: true })
        expect(deps.startHermes).not.toHaveBeenCalled()
        expect(kill).not.toHaveBeenCalled()
        expect(deps.markQuittingForHandoff).toHaveBeenCalled()
        // Re-asked only while the lock is busy (an error re-asked could cost
        // 3 x 20 s, review K132354 P3), and Electron left the bytes alone.
        expect(helperCalls(deps.hermesHome)).toHaveLength(answer === 'busy' ? 3 : 1)
        expect(fs.readFileSync(markerPath(deps.hermesHome), 'utf8')).toBe(runs[0]!.bridgeAtSpawn)
      } finally {
        fs.rmSync(root, { recursive: true, force: true })
      }
    }
  )

  it('a definitive `withdrawn` reports the failure and kills the spawned tree', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'withdrawn')
    mockProtocol2Spawn(deps.hermesHome, 'never')
    const kill = vi.spyOn(updaterProcess, 'killHandoffTree').mockResolvedValue(undefined)

    try {
      const result = await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 400 }).apply()

      expect(result).toMatchObject({ ok: false, error: 'updater-spawn-failed' })
      expect(kill).toHaveBeenCalledTimes(1)
      expect(helperCalls(deps.hermesHome)).toHaveLength(1)
      expect(deps.quit).not.toHaveBeenCalled()
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('`taken <pid>` from the withdraw helper is a late success', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'taken 31337')
    mockProtocol2Spawn(deps.hermesHome, 'never')

    try {
      expect(await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 300 }).apply()).toMatchObject({
        ok: true,
        handedOff: true
      })
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('a dead marker is reclaimed by the script helper, then the bridge is created once', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    fs.writeFileSync(markerPath(deps.hermesHome), `${await deadPid()}\n${Math.floor(Date.now() / 1000)}\nct:1.000\n`)
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'reclaimed')
    const runs = mockProtocol2Spawn(deps.hermesHome, 'adopts')

    try {
      expect(await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 10_000 }).apply()).toMatchObject({
        ok: true
      })
      expect(helperCalls(deps.hermesHome)).toEqual([
        `--marker-op reclaim --install-root ${root} --desktop-pid ${process.pid}`
      ])
      expect(parseUpdateMarker(runs[0]!.bridgeAtSpawn ?? '')?.pid).toBe(process.pid)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('R6: a dead marker whose checkout lock is still `held` refuses the hand-off and is left in place', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    const body = `${await deadPid()}\n${Math.floor(Date.now() / 1000)}\nct:1.000\n`
    fs.writeFileSync(markerPath(deps.hermesHome), body)
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'held')
    const runs = mockProtocol2Spawn(deps.hermesHome, 'adopts')

    try {
      expect(await createCheckoutStrategy(deps).apply()).toMatchObject({ ok: false, error: 'update-already-running' })
      expect(runs).toHaveLength(0)
      expect(fs.readFileSync(markerPath(deps.hermesHome), 'utf8')).toBe(body)
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('a stale bridge of THIS process is withdrawn with its own run before the new bridge', async (): Promise<void> => {
    const { root, deps } = handoffFixture(false, fakeHelperScript())
    const ct = (await import('../update-marker')).processCreateTime
    const own = await ct(process.pid)
    fs.writeFileSync(
      markerPath(deps.hermesHome),
      `${process.pid}\n${Math.floor(Date.now() / 1000)}\nct:${own!.toFixed(3)}\nrun:desk-old-run\n`
    )
    fs.writeFileSync(path.join(deps.hermesHome, 'helper-verdict'), 'withdrawn')
    const runs = mockProtocol2Spawn(deps.hermesHome, 'adopts')

    try {
      expect(await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 10_000 }).apply()).toMatchObject({
        ok: true
      })
      expect(helperCalls(deps.hermesHome)).toEqual([
        `--marker-op withdraw --install-root ${root} --desktop-pid ${process.pid} --handoff-run desk-old-run`
      ])
      expect(parseUpdateMarker(runs[0]!.bridgeAtSpawn ?? '')?.run).toBe(argAfter(runs[0]!.args, '--handoff-run'))
    } finally {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })
})

// SPEC 4b: an old script (no protocol line) writes its own claim
// unconditionally and knows no run id: the Desktop writes no bridge and
// passes no run argument.
it.skipIf(IS_WINDOWS)('a legacy script gets no bridge and no --handoff-run', async (): Promise<void> => {
  const { root, deps } = handoffFixture(false, '#!/usr/bin/env bash\necho legacy\n')
  const runs = mockProtocol2Spawn(deps.hermesHome, 'never')

  try {
    await createCheckoutStrategy({ ...deps, handoffClaimTimeoutMs: 200 }).apply()
    expect(runs).toHaveLength(1)
    expect(runs[0]!.bridgeAtSpawn).toBeNull()
    expect(runs[0]!.args).not.toContain('--handoff-run')
    expect(helperCalls(deps.hermesHome)).toEqual([])
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

// Windows protocol 2: the run id rides the wrapped PowerShell argv.
it('the Windows protocol-2 hand-off passes -HandoffRun with the bridged run id', async (): Promise<void> => {
  const { root, deps } = handoffFixture(false)
  fs.writeFileSync(path.join(root, 'scripts', 'desktop-update', 'windows.ps1'), '# hermes-handoff-protocol: 2\r\n')
  const resolveHandoff: typeof updaterProcess.resolveUpdateScriptHandoff = updaterProcess.resolveUpdateScriptHandoff
  vi.spyOn(updaterProcess, 'resolveUpdateScriptHandoff').mockImplementation(
    (updateRoot: string): updaterProcess.UpdateScriptHandoff | null => resolveHandoff(updateRoot, { isWindows: true })
  )
  const helper = vi.fn(async () => ({ kind: 'withdrawn' as const }))
  const branch = 'Tom & Jerry %TEMP% ^ | " < >'
  deps.readSourceUpdate = async () => ({ supported: true, branch, targetSha: 'a'.repeat(40), updateAvailable: true })
  const runs: string[][] = []
  const envs: NodeJS.ProcessEnv[] = []
  let bridge: string | null = null
  vi.spyOn(updaterProcess, 'spawnUpdaterProcess').mockImplementation(
    (_command: string, args: string[], options: { env?: NodeJS.ProcessEnv }) => {
      runs.push(args)
      envs.push(options.env ?? {})
      bridge = fs.readFileSync(markerPath(deps.hermesHome), 'utf8')

      return { unref: (): void => {} }
    }
  )
  // This Desktop was relaunched by the previous hand-off and inherited its run id.
  vi.stubEnv('HERMES_UPDATE_CORRELATION_ID', 'desk-1-previous-run')

  try {
    await createCheckoutStrategy({ ...deps, isWindows: true, markerHelper: helper, handoffClaimTimeoutMs: 200 }).apply()
    expect(runs[0]).not.toContain(branch)
    expect(runs[0]).not.toContain(root)
    const { parameters } = JSON.parse(envs[0]!.HERMES_UPDATE_HANDOFF!)
    const runId = parameters.HandoffRun
    expect(runId).toMatch(/^desk-\d+-[0-9a-z]+-[0-9a-f]{4}$/)
    expect(parseUpdateMarker(bridge ?? '')?.run).toBe(runId)
    // The update runs under THIS run's id, the one its close-holder consent is bound to.
    expect(envs[0]!.HERMES_UPDATE_CORRELATION_ID).toBe(runId)
    expect(parameters).toEqual({
      InstallRoot: root,
      Branch: branch,
      DesktopPid: process.pid,
      RelaunchExe: process.execPath,
      HandoffRun: runId
    })
    // Nothing adopted it: the bridge is withdrawn through the helper, with the run.
    expect(helper).toHaveBeenCalledWith(
      'withdraw',
      expect.objectContaining({ runId, desktopPid: process.pid, isWindows: true })
    )
  } finally {
    vi.unstubAllEnvs()
    fs.rmSync(root, { recursive: true, force: true })
  }
})
