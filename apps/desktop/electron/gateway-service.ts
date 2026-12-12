import { BrowserWindow, ipcMain } from 'electron'

import { LOCAL_CONNECTION_ID } from './connection-registry'
import type { GatewayServiceStatus } from './gateway-service-types'
import { runGatewayEnsure } from './local-gateway'
import type { WindowConnectionRoute } from './window-connection-route'

export type { GatewayServiceStatus } from './gateway-service-types'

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
  enabled: false,
  choice: null,
  managed: false,
  reason: 'unsupported'
})

const PROFILE_ARGS = ['--profile', 'default', 'gateway']
const STATUS_ARGS = [...PROFILE_ARGS, 'service-status', '--json']
const ENABLE_ARGS = [...PROFILE_ARGS, 'install', '--start-on-login', '--no-start-now']
const DECLINE_ARGS = [...PROFILE_ARGS, 'install', '--decline']
// --keep-running only turns off login auto-start: it never stops the live gateway or its chats.
const DISABLE_ARGS = [...PROFILE_ARGS, 'uninstall', '--decline', '--keep-running']

// service-status only reads state; install may write a unit, plist or Startup entry.
const STATUS_TIMEOUT_MS = 20_000
const CHANGE_TIMEOUT_MS = 90_000

const HERMES_NOT_INSTALLED = 'Hermes is not installed on this computer'
// The CLI's answer (exit 2) when it predates `gateway service-status`: Hermes' parser prints
// "hermes gateway: 'service-status' is not a `hermes gateway` command."; stock argparse wording is kept
// for builds older than that parser.
const OLDER_CLI_STDERR = /'service-status' is not a `[^`]*` command|invalid choice|unrecognized arguments/i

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
    backend:
      typeof value.backend === 'string' && BACKENDS.has(value.backend)
        ? (value.backend as GatewayServiceStatus['backend'])
        : null,
    installed: value.installed,
    // Older CLIs omit `enabled`; for them an installed unit was always an enabled one.
    enabled: typeof value.enabled === 'boolean' ? value.enabled : value.installed,
    choice:
      typeof value.choice === 'string' && CHOICES.has(value.choice)
        ? (value.choice as GatewayServiceStatus['choice'])
        : null,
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
      throw new Error(HERMES_NOT_INSTALLED)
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

/** This machine's gateway login service. Local only: IPC refuses any window not on the local gateway. */
export function createGatewayService(options: Options) {
  const broadcast = options.broadcast ?? broadcastToWindows
  let pending: Promise<unknown> = Promise.resolve()

  /** Only a missing local Hermes or a CLI without `service-status` reads as unsupported. Timeouts,
   *  spawn errors, other exits and malformed output throw, so Settings can offer Retry. */
  async function readStatus(): Promise<GatewayServiceStatus> {
    const label = 'hermes gateway service-status'
    let result: GatewayServiceRunResult

    try {
      result = await options.run(STATUS_ARGS, { label, timeoutMs: STATUS_TIMEOUT_MS })
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)

      if (message === HERMES_NOT_INSTALLED) {
        options.log(`[gateway-service] status unavailable: ${message}`)

        return { ...UNSUPPORTED_GATEWAY_SERVICE_STATUS }
      }

      throw error
    }

    if (result.code === 2 && OLDER_CLI_STDERR.test(result.stderr)) {
      options.log(`[gateway-service] status unavailable: ${failureReason(label, result)}`)

      return { ...UNSUPPORTED_GATEWAY_SERVICE_STATUS }
    }

    if (result.code !== 0) {
      throw new Error(failureReason(label, result))
    }

    const status = parseGatewayServiceStatus(result.stdout)

    if (!status) {
      throw new Error(`${label} returned an unreadable status`)
    }

    return status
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
    } else {
      const current = await readStatus()

      if (current.installed || current.enabled) {
        await change(DISABLE_ARGS, 'hermes gateway uninstall --keep-running')
      } else {
        await change(DECLINE_ARGS, 'hermes gateway install --decline')
      }
    }

    const next = await readStatus()

    // Every window learns the state the machine is actually in, even when the change did not land.
    broadcast(next)

    // A command can exit 0 yet leave login startup unchanged (e.g. a Startup entry it could not remove).
    if (next.enabled !== enabled) {
      throw new Error(
        `Start at login is still ${next.enabled ? 'on' : 'off'} after trying to turn it ${enabled ? 'on' : 'off'}`
      )
    }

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

/** Whether a window's connection is this computer's gateway. A registry-scoped route must name the
 *  local connection. Any other window, including one with no pinned route, falls through to
 *  `remoteRouteFor(profile)`: no remote route configured means local. Only a check that throws fails
 *  closed and counts as remote. */
export function windowTargetsLocalGateway(
  route: WindowConnectionRoute | null | undefined,
  remoteRouteFor: (profile: string | undefined) => unknown
): boolean {
  try {
    if (route?.registryScoped && route.connectionId) {
      return route.connectionId === LOCAL_CONNECTION_ID
    }

    return remoteRouteFor(route?.profile) == null
  } catch {
    return false
  }
}

/** main.ts wiring: the default profile's local CLI runner, and IPC gated on the window's route. */
export function registerLocalGatewayService(options: {
  log: (message: string) => void
  resolveBackend: (args: string[]) => Promise<GatewayServiceBackend & { bootstrap?: unknown }>
  cwd: () => string
  home: string
  parentEnv: () => NodeJS.ProcessEnv
  routeFor: (webContentsId: number) => WindowConnectionRoute | null | undefined
  remoteRouteFor: (profile: string | undefined) => unknown
}) {
  const run = gatewayServiceRunner({
    // A bootstrap backend means Hermes is not installed yet; the runner reports that as unsupported.
    resolveBackend: async args => {
      const backend = await options.resolveBackend(args)

      return backend.bootstrap ? null : backend
    },
    cwd: options.cwd,
    home: options.home,
    parentEnv: options.parentEnv
  })

  registerGatewayServiceIpc(createGatewayService({ log: options.log, run }), id =>
    windowTargetsLocalGateway(options.routeFor(id), options.remoteRouteFor)
  )
}

/** The main process, not the renderer, decides locality: a remote, SSH or cloud window never reads or
 *  changes this computer's login service, and no CLI command runs for it. */
export function registerGatewayServiceIpc(service: GatewayService, isLocalSender: (webContentsId: number) => boolean) {
  const assertLocal = (event: { sender?: { id?: unknown } } | undefined) => {
    const id = event?.sender?.id

    if (typeof id !== 'number' || !isLocalSender(id)) {
      throw new Error("Refused start-at-login access: this window is not connected to this computer's gateway")
    }
  }

  ipcMain.handle('hermes:gateway-service:get', event => {
    assertLocal(event)

    return service.get()
  })
  ipcMain.handle('hermes:gateway-service:set', (event, enabled) => {
    assertLocal(event)

    return service.set(enabled === true)
  })
}
