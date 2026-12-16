// Before a packaged (MSIX) update quits the app, ask the gateways that run from this package to
// drain and exit: Windows refuses to replace a package while anything runs from it (0x80073D02),
// and the gateway `gateway ensure` started outlives the app by design. The request is the gateway's
// own update pause (restart when idle), so live turns, cron runs and messaging finish first; the
// relaunch waiter then waits for the paused gateways (packageGatewayPauseRecord) before the swap.

import { runAppInstallerChecker } from '../appinstaller-checker'

import { packageGatewayPauseRecord } from './relaunch-waiter'

export const PACKAGE_UPDATE_GATEWAYS_MODULE = 'hermes_cli.windows_package_update_gateways'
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
}

export interface PackageUpdateHandoff {
  /** The app's backends, then a best-effort pause: an unpaused gateway gets the waiter's short grace. */
  teardown: () => Promise<void>
  /** The update failed before the app quit: the paused gateways keep serving (or start again), the backends return. */
  restore: () => Promise<void>
}

export function packageUpdateGateways(deps: PackageUpdateGatewaysDeps): PackageUpdateHandoff {
  const run = deps.run ?? runAppInstallerChecker
  const record = deps.record ?? packageGatewayPauseRecord(deps.ownerPid)

  const call = async (verb: 'pause' | 'cancel', args: string[]): Promise<void> => {
    const result = await run(deps.python, PACKAGE_UPDATE_GATEWAYS_MODULE, {
      args: [verb, ...args, '--record', record],
      env: { ...deps.env, PYTHONPATH: deps.pythonPath, HERMES_HOME: deps.hermesHome },
      timeoutMs: PACKAGE_UPDATE_GATEWAYS_TIMEOUT_MS[verb],
      waitForExit: true,
      onStderr: stderr => deps.log(`[updates] gateway ${verb} stderr: ${stderr.slice(0, 400)}`)
    })

    deps.log(
      `[updates] gateway ${verb} for the package update: exit ${result.code} ${result.stdout.trim().slice(0, 2000)}`
    )
  }

  return {
    teardown: async () => {
      await deps.teardown()
      await call('pause', ['--owner-pid', String(deps.ownerPid)])
    },
    restore: async () => {
      await call('cancel', [])
      await deps.restore()
    }
  }
}
