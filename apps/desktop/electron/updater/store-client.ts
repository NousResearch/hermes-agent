import { APPINSTALLER_CHECK_TIMEOUT_MS, runAppInstallerChecker } from '../appinstaller-checker'

import { STORE_GATEWAY_EXIT_WAIT_SECONDS } from './package-update-gateways'
import { type StoreResult, StoreStrategy, type StoreStrategyDeps } from './store'

export const STORE_INSTALL_TIMEOUT_MS = 1_830_000
/**
 * Base Store relaunch waiter budget (1,830 s Store install allowance plus 30 s margin).
 * Callers add the pre-install gateway exit wait so a slow drain followed by a late
 * successful Store install still quits before the waiter times out.
 */
export const STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS = 1860

export function storeRelaunchWaiterTimeoutSeconds(
  gatewayExitWaitSeconds: number = STORE_GATEWAY_EXIT_WAIT_SECONDS
): number {
  const extraSeconds =
    typeof gatewayExitWaitSeconds === 'number' && Number.isFinite(gatewayExitWaitSeconds) && gatewayExitWaitSeconds > 0
      ? Math.ceil(gatewayExitWaitSeconds)
      : 0

  return STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS + extraSeconds
}

export interface StoreClientDeps extends Omit<StoreStrategyDeps, 'run'> {
  python: string
  module: string
  /** PYTHONPATH for the payload python: the bundled core code, then its dependencies. */
  pythonPath: string
  env: NodeJS.ProcessEnv
  windowHandle: () => Buffer | null
  run?: typeof runAppInstallerChecker
}

function parseResult(code: number, stdout: string): StoreResult {
  const unknown = (error: string): StoreResult => ({ available: null, packages: [], ok: false, error })
  let value: unknown

  try {
    value = JSON.parse(stdout)
  } catch {
    return unknown(`Microsoft Store returned invalid JSON (exit ${code})`)
  }

  if (!value || typeof value !== 'object') {
    return unknown('Microsoft Store returned no result')
  }

  const row = value as Partial<StoreResult>

  if (
    (code !== 0 && code !== 2) ||
    row.ok !== true ||
    typeof row.available !== 'boolean' ||
    !Array.isArray(row.packages) ||
    !row.packages.every(item => typeof item === 'string')
  ) {
    return unknown(typeof row.error === 'string' ? row.error : `Microsoft Store request failed (exit ${code})`)
  }

  return { ok: true, available: row.available, packages: row.packages }
}

export function createStoreStrategy(deps: StoreClientDeps): StoreStrategy {
  const run = deps.run ?? runAppInstallerChecker

  return new StoreStrategy({
    ...deps,
    run: async mode => {
      const env: NodeJS.ProcessEnv = { ...deps.env, PYTHONPATH: deps.pythonPath }
      delete env.PYTHONHOME
      delete env.VIRTUAL_ENV
      delete env.PYTHONEXECUTABLE
      delete env.__PYVENV_LAUNCHER__
      const handle = deps.windowHandle()

      if (mode !== 'check' && !handle) {
        throw new Error('A desktop window is required for Microsoft Store consent')
      }

      const args = ['--mode', mode]

      if (handle) {
        const hwnd = handle.length === 8 ? handle.readBigUInt64LE().toString() : handle.readUInt32LE().toString()
        args.push('--hwnd', hwnd)
      }

      const result = await run(deps.python, deps.module, {
        args,
        env,
        timeoutMs: mode === 'check' ? APPINSTALLER_CHECK_TIMEOUT_MS : STORE_INSTALL_TIMEOUT_MS,
        waitForExit: mode !== 'check'
      })

      if (mode !== 'check' && result.code !== 0) {
        const failed = parseResult(result.code, result.stdout)

        return { ...failed, ok: false, error: failed.error || `Microsoft Store ${mode} did not complete` }
      }

      return parseResult(result.code, result.stdout)
    }
  })
}
