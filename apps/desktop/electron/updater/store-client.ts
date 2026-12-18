import { APPINSTALLER_CHECK_TIMEOUT_MS, runAppInstallerChecker } from '../appinstaller-checker'

import { resolveChannelReleaseTag } from './channel-release-tag'
import { STORE_INSTALL_TIMEOUT_MS } from './package-update-gateways'
import { type StoreResult, StoreStrategy, type StoreStrategyDeps } from './store'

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
  const channel = deps.channel

  const resolveReleaseTag: StoreStrategyDeps['resolveReleaseTag'] =
    deps.resolveReleaseTag ??
    (channel
      ? windowsVersion => resolveChannelReleaseTag({ channel, windowsVersion, ignoreWindowsRevision: true })
      : undefined)

  return new StoreStrategy({
    ...deps,
    resolveReleaseTag,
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
