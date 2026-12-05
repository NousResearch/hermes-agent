import { BrowserWindow, ipcMain } from 'electron'

import { runGatewayEnsure } from './local-gateway'

/** `hermes gateway service-status --json`: whether this machine starts its gateway at login. */
export interface GatewayServiceStatus {
  available: boolean
  backend: 'launchd' | 'systemd' | 'windows' | null
  installed: boolean
  choice: 'decline' | 'install' | null
  managed: boolean
  reason: string | null
}

export interface GatewayServiceRunResult {
  code: number
  stdout: string
  stderr: string
}

/** Runs one bounded `hermes <args>` client against this machine's Hermes. */
export type GatewayServiceRunner = (
  args: string[],
  options: { label: string; timeoutMs: number }
) => Promise<GatewayServiceRunResult>

export interface GatewayServiceBackend {
  command: string | null
  args: string[]
  env?: NodeJS.ProcessEnv
  shell?: boolean
}

/** An older `hermes` without `service-status`, or no local Hermes at all: never offer the toggle. */
export const UNSUPPORTED_GATEWAY_SERVICE_STATUS: GatewayServiceStatus = Object.freeze({
  available: false,
  backend: null,
  installed: false,
  choice: null,
  managed: false,
  reason: 'unsupported'
})

const PROFILE_ARGS = ['--profile', 'default', 'gateway']
const STATUS_ARGS = [...PROFILE_ARGS, 'service-status', '--json']
const ENABLE_ARGS = [...PROFILE_ARGS, 'install', '--start-on-login', '--no-start-now']
const DECLINE_ARGS = [...PROFILE_ARGS, 'install', '--decline']
const UNINSTALL_ARGS = [...PROFILE_ARGS, 'uninstall', '--decline']

// service-status only reads state; install may write a unit, plist or Startup entry.
const STATUS_TIMEOUT_MS = 20_000
const CHANGE_TIMEOUT_MS = 90_000

const BACKENDS = new Set(['launchd', 'systemd', 'windows'])
const CHOICES = new Set(['decline', 'install'])

/** The last JSON object line on stdout, validated field by field; anything else is null. */
export function parseGatewayServiceStatus(stdout: string): GatewayServiceStatus | null {
  const line = stdout
    .trim()
    .split(/\r?\n/)
    .map(entry => entry.trim())
    .filter(entry => entry.startsWith('{'))
    .pop()

  if (!line) {
    return null
  }

  let raw: unknown

  try {
    raw = JSON.parse(line)
  } catch {
    return null
  }

  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }

  const value = raw as Record<string, unknown>

  if (typeof value.available !== 'boolean' || typeof value.installed !== 'boolean') {
    return null
  }

  return {
    available: value.available,
    backend: typeof value.backend === 'string' && BACKENDS.has(value.backend) ? (value.backend as GatewayServiceStatus['backend']) : null,
    installed: value.installed,
    choice: typeof value.choice === 'string' && CHOICES.has(value.choice) ? (value.choice as GatewayServiceStatus['choice']) : null,
    managed: value.managed === true,
    reason: typeof value.reason === 'string' && value.reason ? value.reason : null
  }
}

function failureReason(label: string, result: GatewayServiceRunResult): string {
  const detail = result.stderr.trim().split(/\r?\n/).filter(Boolean).pop()

  return `${label} failed (exit ${result.code})${detail ? `: ${detail}` : ''}`
}

/** Bounded CLI runner over the `gateway ensure` spawn helper: stdin closed, no shell parsing of args. */
export function gatewayServiceRunner(options: {
  resolveBackend: (args: string[]) => Promise<GatewayServiceBackend | null>
  cwd: () => string
  home: string
  parentEnv: () => NodeJS.ProcessEnv
}): GatewayServiceRunner {
  return async (args, { label, timeoutMs }) => {
    const backend = await options.resolveBackend(args)

    if (!backend?.command) {
      throw new Error('Hermes is not installed on this computer')
    }

    return runGatewayEnsure(backend, options.cwd(), options.home, options.parentEnv(), { label, timeoutMs })
  }
}

interface Options {
  run: GatewayServiceRunner
  log: (message: string) => void
  /** Defaults to every open window; injectable for tests. */
  broadcast?: (status: GatewayServiceStatus) => void
}

function broadcastToWindows(status: GatewayServiceStatus) {
  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed()) {
      win.webContents.send('hermes:gateway-service:changed', status)
    }
  }
}

/** This machine's gateway login service. Local only: the renderer never calls it for a remote route. */
export function createGatewayService(options: Options) {
  const broadcast = options.broadcast ?? broadcastToWindows
  let pending: Promise<unknown> = Promise.resolve()

  // Passive reads fail closed: a missing or older Hermes hides the toggle instead of erroring.
  async function readStatus(): Promise<GatewayServiceStatus> {
    try {
      const result = await options.run(STATUS_ARGS, { label: 'hermes gateway service-status', timeoutMs: STATUS_TIMEOUT_MS })
      const status = result.code === 0 ? parseGatewayServiceStatus(result.stdout) : null

      if (!status) {
        options.log(`[gateway-service] status unavailable: ${failureReason('hermes gateway service-status', result)}`)

        return { ...UNSUPPORTED_GATEWAY_SERVICE_STATUS }
      }

      return status
    } catch (error) {
      options.log(`[gateway-service] status unavailable: ${error instanceof Error ? error.message : String(error)}`)

      return { ...UNSUPPORTED_GATEWAY_SERVICE_STATUS }
    }
  }

  /** Waits for any in-flight set() so a newly mounted screen never reads stale pre-write state. */
  function get(): Promise<GatewayServiceStatus> {
    return pending.then(() => readStatus())
  }

  async function change(args: string[], label: string) {
    const result = await options.run(args, { label, timeoutMs: CHANGE_TIMEOUT_MS })

    if (result.code !== 0) {
      throw new Error(failureReason(label, result))
    }
  }

  async function apply(enabled: boolean): Promise<GatewayServiceStatus> {
    if (enabled) {
      await change(ENABLE_ARGS, 'hermes gateway install')
    } else if ((await readStatus()).installed) {
      await change(UNINSTALL_ARGS, 'hermes gateway uninstall')
    } else {
      await change(DECLINE_ARGS, 'hermes gateway install --decline')
    }

    const next = await readStatus()
    broadcast(next)

    return next
  }

  /** Serialized so a double-click or a peer window cannot interleave install and uninstall. */
  function set(enabled: boolean): Promise<GatewayServiceStatus> {
    const operation = pending.then(() => apply(enabled === true))
    pending = operation.catch(() => undefined)

    return operation
  }

  return { get, set, decline: () => set(false) }
}

export type GatewayService = ReturnType<typeof createGatewayService>

export function registerGatewayServiceIpc(service: GatewayService) {
  ipcMain.handle('hermes:gateway-service:get', () => service.get())
  ipcMain.handle('hermes:gateway-service:set', (_event, enabled) => service.set(enabled === true))
}
