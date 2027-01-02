// Before a packaged (MSIX) update quits the app, ask the gateways that run from this package to
// drain and exit: Windows refuses to replace a package while anything runs from it (0x80073D02),
// and the gateway `gateway ensure` started outlives the app by design. The request is the gateway's
// own update pause (restart when idle), so live turns, cron runs and messaging finish first; the
// relaunch waiter then waits for the paused gateways (packageGatewayPauseRecord) before the swap.

import { runAppInstallerChecker } from '../appinstaller-checker'
import { holdGatewayTicketBridges, releaseGatewayTicketBridges } from '../local-gateway-python'
import { WORKER_EXIT_MS } from '../worker-exit'

import { packageGatewayPauseRecord } from './relaunch-waiter'
import { UpdateFailure } from './update-failure'

export const PACKAGE_UPDATE_GATEWAYS_MODULE = 'hermes_cli.windows_package_update_gateways'
// A Store update installs while the app still runs, so before the relaunch waiter can release the
// package: the pause waits this long for the paused gateways to exit, else the update fails.
export const STORE_GATEWAY_EXIT_WAIT_SECONDS = 60
// Cancel may also wait for a gateway whose stop had begun to exit and start it again.
const PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS = { pause: 20_000, cancel: 90_000 } as const
// Only for the user's information: an update never waits longer than this for it.
const ACTIVE_WORK_TIMEOUT_MS = 5_000
/** The longest a Store update's pause (with its wait for the gateways to exit) may take. */
export const STORE_PAUSE_TIMEOUT_MS = PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS.pause + STORE_GATEWAY_EXIT_WAIT_SECONDS * 1000
/** The longest the Microsoft Store download or install step may take. */
export const STORE_INSTALL_TIMEOUT_MS = 1_830_000
// The waiter starts before ticket retirement. A separate Git launch may
// still be finishing at quit, after the pause and the install have run.
export const STORE_RELAUNCH_WAITER_SECONDS =
  Math.ceil((2 * WORKER_EXIT_MS + STORE_PAUSE_TIMEOUT_MS + STORE_INSTALL_TIMEOUT_MS) / 1000) + 60

export interface PackageUpdateGatewaysDeps {
  python: string
  pythonPath: string
  env: NodeJS.ProcessEnv
  hermesHome: string
  ownerPid: number
  log: (message: string) => void
  /** Stops this app's own backends before the swap. */
  teardown: () => void | Promise<void>
  /** Brings them back after an update that failed before the app quit. */
  restore: (mode?: 'store-rollback') => Promise<void>
  run?: typeof runAppInstallerChecker
  record?: string
  /** Wait this long for the package's paused gateways to exit, and fail if any is still running. */
  waitForExitSeconds?: number
}

export interface PackageUpdateHandoff {
  /** What the gateways this update will wait for are doing; empty when that cannot be told in time. */
  activeWork: () => Promise<readonly unknown[]>
  /** The app's backends, then a best-effort pause: an unpaused gateway gets the waiter's short grace. */
  teardown: () => Promise<void>
  /** The update failed before the app quit: the paused gateways keep serving (or start again), the backends return. */
  restore: () => Promise<void>
}

interface PauseResult {
  gateways?: { pid: number; paused: boolean }[]
  remaining?: { pid: number }[]
}

function unconfirmedPause({ gateways = [], remaining = [] }: PauseResult): boolean {
  return remaining.some(left => gateways.some(gateway => gateway.pid === left.pid && !gateway.paused))
}

export function packageUpdateGateways(deps: PackageUpdateGatewaysDeps): PackageUpdateHandoff {
  const run = deps.run ?? runAppInstallerChecker
  const record = deps.record ?? packageGatewayPauseRecord(deps.ownerPid)

  const wait = deps.waitForExitSeconds

  const call = async (verb: 'pause' | 'cancel', args: string[], extraMs = 0): Promise<string> => {
    const result = await run(deps.python, PACKAGE_UPDATE_GATEWAYS_MODULE, {
      args: [verb, ...args, '--record', record],
      env: { ...deps.env, PYTHONPATH: deps.pythonPath, HERMES_HOME: deps.hermesHome },
      timeoutMs: PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS[verb] + extraMs,
      waitForExit: true,
      onStderr: stderr => deps.log(`[updates] gateway ${verb} stderr: ${stderr.slice(0, 400)}`)
    })

    deps.log(`[updates] gateway ${verb} for the package update: exit ${result.code} ${result.stdout.trim().slice(0, 2000)}`)

    return result.code === 0 ? result.stdout : ''
  }

  return {
    activeWork: async () => {
      const result = await run(deps.python, PACKAGE_UPDATE_GATEWAYS_MODULE, {
        args: ['active-work'],
        env: { ...deps.env, PYTHONPATH: deps.pythonPath, HERMES_HOME: deps.hermesHome },
        timeoutMs: ACTIVE_WORK_TIMEOUT_MS,
        onStderr: stderr => deps.log(`[updates] gateway active-work stderr: ${stderr.slice(0, 400)}`)
      })

      try {
        const work = JSON.parse(result.stdout)?.active_work

        if (Array.isArray(work)) {
          return work
        }
      } catch {
        // Reported below, like any other answer that names no work.
      }

      deps.log(`[updates] could not tell what the package's gateways are doing: exit ${result.code}`)

      return []
    },
    teardown: async () => {
      await deps.teardown()
      // The app's ticket helper runs the payload's python.exe, so it holds the package like a gateway
      // does, and nothing but this app ends it. Held until restore: a retried request could start it again.
      await holdGatewayTicketBridges()

      if (!wait) {
        await call('pause', ['--owner-pid', String(deps.ownerPid)])

        return
      }

      const stdout = await call('pause', ['--owner-pid', String(deps.ownerPid), '--wait-seconds', String(wait)], wait * 1000)
      let released: unknown
      let refusal: unknown
      let unpaused = false

      try {
        const parsed = JSON.parse(stdout)
        released = parsed?.all_exited
        refusal = parsed?.error
        // Nothing was looked at without a package name; a gateway still up never confirmed its pause.
        unpaused = parsed?.package === null || unconfirmedPause(parsed)
      } catch {
        released = undefined
      }

      if (refusal === 'update_marker_unavailable') {
        // The helper answers this for an unwritable marker too, so it is no proof of a second update.
        throw new UpdateFailure('gateway_pause_failed', 'Another Hermes update is in progress. Retry the update once it has finished.')
      }

      if (released === false) {
        throw new UpdateFailure(
          unpaused ? 'gateway_pause_failed' : 'background_work_running',
          'Hermes is still finishing background work. Retry the update once it is done.'
        )
      }

      if (released !== true) {
        throw new UpdateFailure(
          'gateway_pause_failed',
          'Hermes could not confirm its background work had stopped, so the update was not installed. Retry the update.'
        )
      }
    },
    restore: async () => {
      releaseGatewayTicketBridges()

      const parse = (stdout: string) => {
        try {
          return JSON.parse(stdout) as { gateways?: { restarted?: boolean }[]; marker_withdrawn?: boolean }
        } catch {
          return undefined
        }
      }

      let result = parse(await call('cancel', []))

      // The pause's update marker still stands (a write that failed): while it does, no gateway
      // can start. The record kept it, so one more cancel can withdraw it before the restore.
      if (result?.marker_withdrawn === false) {
        result = parse(await call('cancel', []))
      }

      await deps.restore(wait ? 'store-rollback' : undefined)
      const gateways = result?.gateways

      if (result?.marker_withdrawn === false) {
        throw new Error('Hermes could not finish cancelling the update. Restart Hermes to bring its gateways back.')
      }

      if (!Array.isArray(gateways) || gateways.some(gateway => gateway?.restarted === false)) {
        throw new Error('A paused Hermes gateway could not be resumed. Restart Hermes to bring it back.')
      }
    }
  }
}
