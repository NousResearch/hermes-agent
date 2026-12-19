// Before a packaged (MSIX) update quits the app, ask the gateways that run from this package to
// drain and exit: Windows refuses to replace a package while anything runs from it (0x80073D02),
// and the gateway `gateway ensure` started outlives the app by design. The request is the gateway's
// own update pause (restart when idle), so live turns, cron runs and messaging finish first; the
// relaunch waiter then waits for the paused gateways (packageGatewayPauseRecord) before the swap.

import { runAppInstallerChecker } from '../appinstaller-checker'

import { packageGatewayPauseRecord } from './relaunch-waiter'

export const PACKAGE_UPDATE_GATEWAYS_MODULE = 'hermes_cli.windows_package_update_gateways'
// StoreContext runs installation while Electron is still alive, before the relaunch waiter
// enters Wait-PackageRelease. Wait for paused package gateways to exit before Store swaps
// the MSIX so the detached gateway does not hold the package open (0x80073D02).
export const STORE_GATEWAY_EXIT_WAIT_SECONDS = 60
// Cancel may also wait for a gateway whose stop had begun to exit and start it again.
const PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS = { pause: 20_000, cancel: 90_000 } as const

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
  restore: () => Promise<void>
  run?: typeof runAppInstallerChecker
  record?: string
  /**
   * When set (e.g. Microsoft Store updates, which run installation before the app quits and
   * therefore before the relaunch waiter runs Wait-PackageRelease), wait up to this many seconds
   * for paused package gateways to exit and fail closed if any remain alive.
   */
  waitForExitSeconds?: number
}

export interface PackageUpdateHandoff {
  /** The app's backends, then a best-effort pause: an unpaused gateway gets the waiter's short grace. */
  teardown: () => Promise<void>
  /** The update failed before the app quit: the paused gateways keep serving (or start again), the backends return. */
  restore: () => Promise<void>
}

interface PauseHelperResult {
  all_exited?: unknown
  verified?: unknown
  error?: unknown
}

function parsePauseHelperResult(stdout: string): PauseHelperResult | null {
  try {
    const parsed: unknown = JSON.parse(stdout)

    return parsed && typeof parsed === 'object' ? (parsed as PauseHelperResult) : null
  } catch {
    return null
  }
}

export function packageUpdateGateways(deps: PackageUpdateGatewaysDeps): PackageUpdateHandoff {
  const run = deps.run ?? runAppInstallerChecker
  const record = deps.record ?? packageGatewayPauseRecord(deps.ownerPid)
  const waitForExitSeconds =
    typeof deps.waitForExitSeconds === 'number' &&
    Number.isFinite(deps.waitForExitSeconds) &&
    deps.waitForExitSeconds > 0
      ? deps.waitForExitSeconds
      : undefined

  const call = async (
    verb: 'pause' | 'cancel',
    args: string[],
    timeoutMs?: number
  ): Promise<{ code: number; stdout: string }> => {
    const result = await run(deps.python, PACKAGE_UPDATE_GATEWAYS_MODULE, {
      args: [verb, ...args, '--record', record],
      env: { ...deps.env, PYTHONPATH: deps.pythonPath, HERMES_HOME: deps.hermesHome },
      timeoutMs: timeoutMs ?? PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS[verb],
      waitForExit: true,
      onStderr: stderr => deps.log(`[updates] gateway ${verb} stderr: ${stderr.slice(0, 400)}`)
    })

    deps.log(
      `[updates] gateway ${verb} for the package update: exit ${result.code} ${result.stdout.trim().slice(0, 2000)}`
    )

    return result
  }

  return {
    teardown: async () => {
      await deps.teardown()
      const pauseArgs = ['--owner-pid', String(deps.ownerPid)]
      let timeoutMs: number = PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS.pause

      if (waitForExitSeconds !== undefined) {
        pauseArgs.push('--wait-seconds', String(waitForExitSeconds))
        timeoutMs = Math.max(timeoutMs, Math.ceil((waitForExitSeconds + 20) * 1000))
      }

      const result = await call('pause', pauseArgs, timeoutMs)

      if (waitForExitSeconds !== undefined) {
        const parsed = parsePauseHelperResult(result.stdout)

        if (result.code === 0 && parsed?.all_exited === true) {
          return
        }

        if (result.code === 0 && parsed?.all_exited === false && parsed.verified !== false) {
          throw new Error(
            "A background Hermes gateway is still running from this package. Wait for active work to finish or run 'hermes gateway stop', then retry the update."
          )
        }

        throw new Error(
          'Hermes could not verify that background gateways for this package stopped before installing the update. Check the Hermes logs and retry the update.'
        )
      }
    },
    restore: async () => {
      await call('cancel', [])
      await deps.restore()
    }
  }
}
