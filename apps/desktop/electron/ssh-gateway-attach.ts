import { BACKEND_BOOT_WAIT_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS } from '../../shared/src/desktop-wait-budgets'
import type { SshGatewayAttachErrorKind } from '../../shared/src/ssh-gateway-attach-errors'

export { sshGatewayAttachErrorKind, withSshGatewayAttachKind } from '../../shared/src/ssh-gateway-attach-errors'

import { GATEWAY_TICKET_PURPOSES, type GatewayEndpoint, type GatewayTicketPurpose } from './local-gateway'
/**
 * Desktop's SSH connection to the remote host's own Hermes gateway: the host commands
 * `hermes gateway tickets --probe|--serve --json` and `hermes gateway attach [--start] --json`
 * (hermes_cli/gateway_runtime_tickets.py, hermes_cli/gateway_runtime_cli.py).
 *
 * - The probe runs once per connect. Only a definite answer that the host lacks it (the command
 *   ran and exited non-zero, as an older Hermes without `tickets` does, or answered without
 *   protocol 1 and every ticket purpose Desktop mints) gets null, and the caller keeps today's
 *   private `serve --isolated` path. A probe that ends without an answer is retried, then fails
 *   the connect: it never selects the private serve.
 * - `attach --start` runs until this saved connection has attached once. A later connect is a reconnect
 *   nobody asked for: it asks `attach` first, and a gateway its operator stopped stays stopped
 *   (`gateway-stopped`) until the user starts it. One that crashed, or whose machine rebooted, is
 *   started as before; so is every one on an older Hermes, which cannot tell. A Windows host whose
 *   SSH login is in the service session (`windows_service_session`) is attached only, never started:
 *   a gateway started there would refuse the user's own apps.
 * - The tunnel forwards a local port to the gateway's loopback `api_origin`.
 * - One `tickets --serve` command stays open and mints a ticket per WebSocket dial (`interactive`,
 *   host-scoped) and per REST request (`native-http` and the profile grants, by profile name).
 * - `detach()` closes that command and the forward. It never stops the gateway or a turn.
 */
import { backendProfileArg } from './profile-id-guard'
import {
  assertRemoteInstallUpdateClear,
  expandRemotePath,
  locateHermes,
  probeHermesVersion,
  probeRemoteHermesHome
} from './remote-lifecycle'
import { controlSocketPath, SSH_ERROR, withRemoteTimeout } from './ssh-connection'
import { createSshLineChannel, type RemoteLineStream, type SshLineChannel } from './ssh-line-channel'
import { sshBootstrapFailure } from './ssh-machine-updating'

export const GATEWAY_TICKETS_PROTOCOL = 1
// The ticket channel can reopen on a warm descriptor OR be replaced by a full redial.
// Both routes must observe the same cooldown, even across replacement SSH masters.
type RetryWindow = { until: number; delay: number; message: string; kind?: string }
type RetryWindows = Map<string, RetryWindow>
const targetRetries: RetryWindows = new Map()
const anonymousRetries = new WeakMap<SshGatewayExec, RetryWindows>()

const sshHost = (ssh: SshGatewayExec) => (ssh.host ? JSON.stringify([ssh.user, ssh.host, ssh.port ?? 22]) : (ssh.connectionKey ?? ''))

/** Saved connections, each with its host, that attached in this app run. One SSH login can lead to several
 *  gateways, so what one connection did says nothing about another. */
const attachedRows = new Set<string>()
/** What each saved connection found stopped: its `attachedRows` key, and the retry windows that failure opened. */
const stoppedRows = new Map<string, { row: string; retries: Set<string> }>()

/** The user asked for the stopped gateway of this saved connection: its next connect starts it, at once. */
export function allowSshGatewayStart(connectionId: string): void {
  const stopped = stoppedRows.get(connectionId)

  if (stopped) {
    stoppedRows.delete(connectionId)
    attachedRows.delete(stopped.row)
    stopped.retries.forEach(key => targetRetries.delete(key))
  }
}

function gatewayRetry(ssh: SshGatewayExec, profile: string, now = Date.now) {
  const target = ssh.connectionKey ?? (ssh.host ? controlSocketPath(ssh.user, ssh.host, ssh.port ?? 22, undefined, ssh) : '')
  const key = JSON.stringify([target, profileArgs(profile)])
  // Without a target, only the transport itself identifies a connection.
  let retryWindows = targetRetries
  if (!target) {
    retryWindows = anonymousRetries.get(ssh) ?? new Map()
    anonymousRetries.set(ssh, retryWindows)
  }

  // Concurrent attempts admitted against one window count as one failure.
  let admitted: RetryWindow | undefined

  return {
    key,
    check(attach = false) {
      const retry = retryWindows.get(key)
      const remaining = retry ? retry.until - now() : 0
      if (retry && remaining > 0) {
        // The renderer translates this line after IPC. Keep the original reason and hint intact.
        const pause = `Retry paused for ${Math.ceil(remaining / 1000)} s.\n`
        if (attach && retry.kind === 'line-channel-timeout') {
          throw attachError(`${pause}Gateway ticket channel: ${retry.message}`, 'gateway-attach-retry')
        }
        throw Object.assign(new Error(pause + retry.message), { kind: retry.kind })
      }
      admitted = retry
    },
    failed(error: Error & { kind?: string }) {
      if (retryWindows.get(key) !== admitted) {
        return
      }
      const delay = Math.min(60_000, (admitted?.delay ?? 2_500) * 2)
      const until = now() + Math.floor(delay * (0.8 + Math.random() * 0.2))
      // Keep the displayed error and classification, not the payload or cause.
      const retry = { until, delay, message: error.message, kind: error.kind }
      retryWindows.set(key, retry)
      // Forget an idle/removed connection. A late timer must not clear a newer failure.
      setTimeout(() => {
        if (retryWindows.get(key) === retry) { retryWindows.delete(key) }
      }, 5 * 60_000).unref?.()
    },
    ready() {
      if (retryWindows.get(key) === admitted) {
        retryWindows.delete(key)
        admitted = undefined
      }
    }
  }
}

/** Rejects while this target's attach retry is paused. A connect asks before it dials: a pause found only
 *  after the handshake opened and closed a whole SSH connection on every retry (#181631). */
export async function assertSshGatewayRetryDue(ssh: SshGatewayExec, profile: string, now = Date.now): Promise<void> {
  try {
    gatewayRetry(ssh, profile, now).check(true)
  } catch (cause) {
    throw await sshBootstrapFailure(cause, ssh, ssh.host ?? '')
  }
}

/** What Desktop needs from `tickets --serve`: every purpose it mints (REST grants, the profile
 *  create/rename/delete grants and the host-scoped socket ticket), from the one list. */
export const REQUIRED_TICKET_PURPOSES = GATEWAY_TICKET_PURPOSES
// Probe budget. The first `hermes` call after an update prepares the install and has been seen to
// take about 50-60 s, so one attempt gets 75 s. Every attempt shares the connect deadline below.
export const PROBE_TIMEOUT_MS = 75_000
export const PROBE_ATTEMPTS = 2
/** The remote watchdog kills a hung CLI this long after the budget. */
export const PROBE_REMOTE_MARGIN_MS = 5_000
/** The local bound sits past the remote watchdog, so a hung CLI ends as a killed run there. */
export const PROBE_LOCAL_MARGIN_MS = 8_000
/** An attempt with less than this left of the deadline is not started. */
const PROBE_MIN_ATTEMPT_MS = 10_000

/** The SSH connect and platform check before the attach flow, and the error's way to the screen. */
export const SSH_GATEWAY_CONNECT_HEADROOM_MS = 15_000
/**
 * One deadline for the whole attach flow (probe attempts, attach, forward, ticket hello). Its
 * callers wait for the boot (main and renderer share one constant) or a source switch's dial; the
 * flow ends inside the shorter of them, so a slow host shows its own error rather than a caller's
 * generic timeout followed by a connect that lands anyway.
 */
export const SSH_GATEWAY_CONNECT_DEADLINE_MS =
  Math.min(BACKEND_BOOT_WAIT_TIMEOUT_MS, SOURCE_SWITCH_DIAL_TIMEOUT_MS) - SSH_GATEWAY_CONNECT_HEADROOM_MS

/** The longest one probe attempt can take locally. */
export function probeAttemptBoundMs(timeoutMs: number): number {
  return timeoutMs + PROBE_LOCAL_MARGIN_MS
}

/** `attach --start` may prepare Hermes after an update before its gateway answers. */
export const ATTACH_TIMEOUT_MS = 90_000
/** The remote `--timeout` is the local bound less this, so the verdict arrives before it. */
const ATTACH_REMOTE_MARGIN_MS = 15_000
/** Attach is not started with less than this left. */
const ATTACH_MIN_MS = ATTACH_REMOTE_MARGIN_MS + 5_000
/** What the flow keeps after attach: the forward (DEFAULT_FORWARD_TIMEOUT_MS, 15 s) and the ticket
 *  command's hello (20 s). */
export const ATTACH_FOLLOW_UP_RESERVE_MS = 35_000
const EXIT_MARKER = '__HERMES_DESKTOP_EXIT='

export const SERVICE_SESSION_NOT_RUNNING =
  "Hermes gateway is not running on that machine. Start Hermes from a normal (non-administrator) window on that machine's desktop."

export const GATEWAY_STOPPED = 'The Hermes gateway was stopped on that machine. Start it here, or run there: hermes gateway start'

export interface GatewayTicketsProbe {
  protocol: number
  purposes: string[]
  windowsServiceSession: boolean
}

export interface SshGatewayExec {
  connectionKey?: string
  keyPath?: string
  host?: string
  user?: string
  port?: number
  exec(command: string, options?: { timeoutMs?: number }): Promise<string>
  openLines(command: string): RemoteLineStream
}

/** The remote `hermes` argv prefix, already shell-safe (`expandRemotePath` output). */
export type RemoteHermesCommand = string

function lastJsonLine(stdout: string): any {
  const lines = String(stdout || '')
    .split(/\r?\n/)
    .map(line => line.trim())
    .filter(line => line.startsWith('{'))

  for (const line of lines.reverse()) {
    try {
      const value = JSON.parse(line)

      if (value && typeof value === 'object' && !Array.isArray(value)) {
        return value
      }
    } catch {
      continue
    }
  }

  return null
}

/** The probe's answer, or null when it is not one this Desktop can use. */
export function parseTicketsProbe(stdout: string): GatewayTicketsProbe | null {
  const payload = lastJsonLine(stdout)

  if (!payload || payload.protocol !== GATEWAY_TICKETS_PROTOCOL || !Array.isArray(payload.purposes)) {
    return null
  }

  const purposes = payload.purposes.filter((purpose: unknown) => typeof purpose === 'string')

  if (!REQUIRED_TICKET_PURPOSES.every(purpose => purposes.includes(purpose))) {
    return null
  }

  return { protocol: payload.protocol, purposes, windowsServiceSession: payload.windows_service_session === true }
}

function profileArgs(profile: string): string {
  // connection-config resolves the default profile to ''. Unlike `serve`, `gateway attach` and
  // `tickets --serve` follow the CLI's saved active_profile, so the default is named explicitly.
  const pinned = String(profile || '').trim() ? backendProfileArg(profile) : 'default'

  // Leaving `--profile` off would also follow the saved active_profile: refuse a name that is not one.
  if (!pinned) {
    throw attachError(`The remote Hermes profile '${String(profile).trim()}' is not a valid profile name. Select an existing remote profile.`, 'gateway-attach-refused', {}, { optOut: false })
  }

  // backendProfileArg only passes a profile slug, so it needs no quoting.
  return ` --profile ${pinned}`
}

/** How a probe ended. Only `unsupported` is an answer that selects the private serve path. */
export type ProbeOutcome =
  | { kind: 'supported'; probe: GatewayTicketsProbe }
  | { kind: 'unsupported'; reason: string }
  | { kind: 'indeterminate'; reason: string }

/**
 * Reads one probe run. A usable answer is supported. A command that ran and exited (non-zero: no
 * such verb; zero: an answer without protocol 1 and every purpose) is unsupported. Anything else
 * (no exit status: the shell or transport went away; a signal exit: the remote watchdog killed a
 * hung CLI) is indeterminate.
 */
export function classifyProbeOutput(stdout: string): ProbeOutcome {
  const probe = parseTicketsProbe(String(stdout || '').replace(/__HERMES_DESKTOP_EXIT=\d+/g, ''))

  if (probe) {
    return { kind: 'supported', probe }
  }

  const exit = /__HERMES_DESKTOP_EXIT=(\d+)/.exec(String(stdout || ''))

  if (!exit) {
    return { kind: 'indeterminate', reason: 'the probe reported no exit status' }
  }

  const code = Number(exit[1])

  if (code >= 128) {
    return { kind: 'indeterminate', reason: `the probe was killed (exit ${code})` }
  }

  return {
    kind: 'unsupported',
    reason: code === 0 ? 'it answered without the protocol and ticket purposes Desktop needs' : `it exited ${code}`
  }
}

export function probeCommand(hermes: RemoteHermesCommand, timeoutMs = PROBE_TIMEOUT_MS): string {
  // The remote watchdog outlives the budget slightly, so a hung CLI never orphans there; the
  // subshell keeps its `exit` from skipping the exit-status line.
  const remoteSecs = Math.ceil((timeoutMs + PROBE_REMOTE_MARGIN_MS) / 1000)

  return `(${withRemoteTimeout(`${hermes} gateway tickets --probe --json 2>/dev/null`, remoteSecs)}); echo "${EXIT_MARKER}$?"`
}

/**
 * `hermes gateway tickets --probe --json`: the probe for a usable host, null for a host whose
 * Hermes definitely lacks it. A run that ends without an answer (timeout, dropped transport,
 * killed CLI) is retried; if every attempt is indeterminate this throws
 * `gateway-probe-indeterminate`, so a slow host never gets a private serve beside its gateway.
 */
export async function probeSshGateway(
  ssh: SshGatewayExec,
  hermes: RemoteHermesCommand,
  {
    timeoutMs = PROBE_TIMEOUT_MS,
    attempts = PROBE_ATTEMPTS,
    assertCurrent,
    deadlineAt = Infinity,
    now = Date.now
  }: { timeoutMs?: number; attempts?: number; assertCurrent?: () => void; deadlineAt?: number; now?: () => number } = {}
): Promise<GatewayTicketsProbe | null> {
  let reason = ''

  for (let attempt = 1; attempt <= attempts; attempt++) {
    assertCurrent?.()
    // Each attempt, bounded locally, ends by the deadline; one too short to answer is not run.
    const budget = Math.min(timeoutMs, deadlineAt - now() - PROBE_LOCAL_MARGIN_MS)

    if (budget < PROBE_MIN_ATTEMPT_MS) {
      reason = reason ? `${reason}; no time was left to retry` : 'no time was left to run it'

      break
    }

    let outcome: ProbeOutcome

    try {
      outcome = classifyProbeOutput(await ssh.exec(probeCommand(hermes, budget), { timeoutMs: probeAttemptBoundMs(budget) }))
    } catch (error: any) {
      if (error?.kind === 'superseded') {
        throw error
      }

      outcome = { kind: 'indeterminate', reason: String(error?.message || error) }
    }

    if (outcome.kind === 'supported') {
      return outcome.probe
    }

    if (outcome.kind === 'unsupported') {
      return null
    }

    reason = outcome.reason
  }

  throw attachError(
    `Could not tell whether Hermes on this host can attach Desktop to its gateway (${reason}). ` +
      'Desktop did not start a private session instead. Check the SSH connection and retry.',
    'gateway-probe-indeterminate'
  )
}

export function attachCommand(hermes: RemoteHermesCommand, profile: string, start: boolean, timeoutMs = ATTACH_TIMEOUT_MS): string {
  const waitSeconds = Math.max(1, Math.floor((timeoutMs - ATTACH_REMOTE_MARGIN_MS) / 1000))

  // stdout carries the verdict even when attach exits non-zero; the marker keeps that code
  // without turning a refusal into a transport failure.
  return (
    `${hermes}${profileArgs(profile)} gateway attach${start ? ' --start' : ''} --json --timeout ${waitSeconds} 2>/dev/null; ` +
    `echo "${EXIT_MARKER}$?"`
  )
}

export function ticketsServeCommand(hermes: RemoteHermesCommand, profile: string): string {
  return `${hermes}${profileArgs(profile)} gateway tickets --serve --json`
}

/** The way out of an attach failure on a host the private `serve --isolated` path would serve. */
export const SSH_GATEWAY_ATTACH_OPT_OUT = 'To connect without the host gateway, launch Desktop with --no-ssh-gateway-attach.'

// Every attach failure but a Windows service session (never attached), a stopped gateway (its way out is
// to start it) and a refused profile name
// (refused on either path) ends with the opt-out: the private serve path still serves that host.
function attachError(
  message: string,
  kind: SshGatewayAttachErrorKind,
  extra: Record<string, unknown> = {},
  { optOut = kind !== 'gateway-not-running' && kind !== 'gateway-stopped' }: { optOut?: boolean } = {}
): Error {
  return Object.assign(new Error(optOut ? `${message}\n${SSH_GATEWAY_ATTACH_OPT_OUT}` : message), { kind, ...extra })
}

/** Loopback-only, bare-origin, session-authority endpoint (the same rule as a local one). */
export function validateRemoteEndpoint(endpoint: any): GatewayEndpoint {
  let origin: URL

  try {
    origin = new URL(endpoint?.api_origin)
  } catch {
    throw attachError('The remote gateway named no usable address.', 'gateway-attach-protocol')
  }

  if (
    origin.protocol !== 'http:' ||
    !['127.0.0.1', '[::1]', 'localhost'].includes(origin.hostname) ||
    origin.username ||
    origin.password ||
    origin.pathname !== '/' ||
    origin.search ||
    origin.hash ||
    !origin.port ||
    endpoint.runtime_protocol !== 1 ||
    typeof endpoint.instance_id !== 'string' ||
    !endpoint.instance_id ||
    typeof endpoint.profile_id !== 'string' ||
    !endpoint.profile_id ||
    !Array.isArray(endpoint.capabilities) ||
    !endpoint.capabilities.includes('session-authority-v1')
  ) {
    throw attachError('The remote gateway named an address Desktop cannot reach through SSH.', 'gateway-attach-protocol')
  }

  return { ...endpoint, transport: 'ssh' }
}

/** A restart's after-turn wait that still hands out its endpoint is attachable (local rule). */
function attachable(payload: any): boolean {
  return payload?.state === 'ready' || (payload?.state === 'draining' && payload?.reason_code === 'restart_wait')
}

/**
 * `hermes gateway attach [--start] --json`. Resolves the endpoint it attached to; rejects with the
 * gateway's own message. `kind`: `gateway-not-running` (nothing running, and not asked to start it),
 * `gateway-attach-retry` (still starting, going away, command could not finish: try again as a lost
 * connection), `gateway-attach-refused` (any other refusal: shown as is).
 */
export async function attachSshGateway(
  ssh: SshGatewayExec,
  hermes: RemoteHermesCommand,
  { profile = '', start = true, timeoutMs = ATTACH_TIMEOUT_MS }: { profile?: string; start?: boolean; timeoutMs?: number } = {}
): Promise<{ endpoint: GatewayEndpoint; payload: any }> {
  const command = attachCommand(hermes, profile, start, timeoutMs)
  let stdout: string

  try {
    stdout = await ssh.exec(command, { timeoutMs })
  } catch (cause: any) {
    throw attachError(`Could not run hermes gateway attach: ${cause?.message || cause}`, 'gateway-attach-retry', { cause })
  }

  const code = Number(/__HERMES_DESKTOP_EXIT=(\d+)/.exec(stdout)?.[1] ?? NaN)
  const payload = lastJsonLine(stdout.replace(/__HERMES_DESKTOP_EXIT=\d+/, ''))

  if (!payload) {
    throw attachError(`hermes gateway attach gave no answer (exit ${Number.isNaN(code) ? 'unknown' : code}).`, 'gateway-attach-retry')
  }

  if (code === 0 && attachable(payload) && payload.endpoint) {
    return { endpoint: validateRemoteEndpoint(payload.endpoint), payload }
  }

  if (!start && payload.state === 'absent') {
    throw attachError(SERVICE_SESSION_NOT_RUNNING, 'gateway-not-running', { payload })
  }

  const message = typeof payload.message === 'string' && payload.message.trim() ? payload.message.trim() : `Gateway ${payload.state || 'inaccessible'} (${payload.reason_code || 'attach_failed'}).`
  const retry = payload.state === 'starting' || payload.state === 'absent' || payload.reason_code === 'ticket_unavailable'

  throw attachError(message, retry ? 'gateway-attach-retry' : 'gateway-attach-refused', { payload })
}

/** Mints tickets on one open `tickets --serve`; `profile` names a sibling profile by name. */
export interface SshGatewayTickets {
  mint(purpose: GatewayTicketPurpose, profile?: null | string): Promise<string>
  close(): Promise<void>
}

/**
 * Errors from minting read as the local ones a redial understands (`Gateway ticket …`): the
 * cached descriptor is forgotten and the next connect attaches again. A profile the gateway
 * refuses keeps the gateway's own words and is not a redial.
 */
export function createSshGatewayTickets(
  ssh: SshGatewayExec,
  hermes: RemoteHermesCommand,
  endpoint: GatewayEndpoint,
  { profile = '', requestTimeoutMs, helloTimeoutMs, now }: { profile?: string; now?: () => number; requestTimeoutMs?: number; helloTimeoutMs?: number } = {}
): SshGatewayTickets & { channel: SshLineChannel } {
  const retry = gatewayRetry(ssh, profile, now)
  const channel = createSshLineChannel({
    open: () => {
      retry.check()

      return ssh.openLines(ticketsServeCommand(hermes, profile))
    },
    onTimeout: retry.failed,
    helloTimeoutMs,
    requestTimeoutMs,
    onHello: hello => {
      if (hello?.type === 'error') {
        throw attachError(`Gateway ticket channel refused: ${hello.error?.message || hello.error?.code || 'unknown'}`, 'gateway-changed')
      }

      if (hello?.type !== 'hello' || hello.protocol !== GATEWAY_TICKETS_PROTOCOL) {
        throw attachError('Gateway ticket channel answered with an unknown hello.', 'gateway-changed')
      }

      if (hello.endpoint?.instance_id !== endpoint.instance_id) {
        throw attachError('Gateway ticket channel reached another gateway than attach did.', 'gateway-changed')
      }

      retry.ready()
    }
  })

  return {
    channel,
    async mint(purpose, profileName = null) {
      const body: Record<string, unknown> = { purpose }

      if (purpose !== 'interactive' && profileName) {
        body.profile = profileName
      }

      let reply: any

      try {
        // The host ends an idle ticket command (exit 0), possibly just as a request reaches it: ask a new one.
        reply = await channel.request(body).catch(cause => {
          if (cause?.exitCode !== 0) { throw cause }

          return channel.request(body)
        })
      } catch (cause: any) {
        const message = String(cause?.message || cause)

        throw Object.assign(new Error(message.startsWith('Gateway ticket') ? message : `Gateway ticket channel: ${message}`), {
          kind: cause?.kind || 'line-channel-closed',
          cause
        })
      }

      if (reply?.ok === true && typeof reply.ticket === 'string' && reply.ticket) {
        return reply.ticket
      }

      const code = reply?.error?.code
      const message = String(reply?.error?.message || 'the gateway refused the ticket')

      if (code === 'unknown_profile' || code === 'profile_not_served' || code === 'invalid_request') {
        throw Object.assign(new Error(message), { kind: 'gateway-profile-refused', code })
      }

      throw Object.assign(new Error(`Gateway ticket refused: ${message}`), { kind: 'gateway-ticket-refused', code })
    },
    close: () => channel.close()
  }
}

export interface SshGatewayConnection {
  baseUrl: string
  localPort: number
  remotePort: number
  /** The loopback host the gateway advertised, as `ssh -L` takes it (`[::1]` bracketed). */
  remoteHost: string
  endpoint: GatewayEndpoint
  probe: GatewayTicketsProbe
  started: boolean
  tickets: SshGatewayTickets
  /** Closes the ticket command and the forward. Never stops the gateway or a turn. */
  detach(): Promise<void>
}

export interface ConnectSshGatewayDeps {
  ssh: SshGatewayExec
  hermes: RemoteHermesCommand
  profile?: string
  /** The saved connection this connect is for (`allowSshGatewayStart`). */
  connectionId?: string
  probe?: GatewayTicketsProbe | null
  openForward: (remotePort: number, remoteHost: string) => Promise<number>
  cancelForward: (localPort: number, remotePort: number, remoteHost: string) => Promise<void>
  rememberLog?: (message: string) => void
  assertCurrent?: () => void
  attachTimeoutMs?: number
  /** When the whole flow must have ended (default: SSH_GATEWAY_CONNECT_DEADLINE_MS from now). */
  deadlineAt?: number
  now?: () => number
}

/** The attach of a connect nobody asked for: whatever is not running, and was not stopped, is started. */
async function reattachSshGateway(deps: ConnectSshGatewayDeps, options: { profile?: string; timeoutMs: number }, now: () => number) {
  const deadlineAt = now() + options.timeoutMs

  try {
    return await attachSshGateway(deps.ssh, deps.hermes, { ...options, start: false })
  } catch (error: any) {
    if (error?.payload?.reason_code === 'stopped') {
      throw attachError(GATEWAY_STOPPED, 'gateway-stopped', { payload: error.payload })
    }

    // No payload: the command itself failed, which starting would only repeat.
    if (!error?.payload) {
      throw error
    }
  }

  deps.assertCurrent?.()

  return attachSshGateway(deps.ssh, deps.hermes, { ...options, start: true, timeoutMs: Math.max(ATTACH_MIN_MS, deadlineAt - now()) })
}

/**
 * Attach to the host's gateway for one connect: probe (unless the caller already did), attach,
 * forward, open the ticket command and check its hello names the same gateway. Null: the host has
 * no usable `gateway tickets`, keep the old path.
 */
export async function connectSshGateway(deps: ConnectSshGatewayDeps): Promise<null | SshGatewayConnection> {
  const log = (message: string) => deps.rememberLog?.(`[ssh-gateway] ${message}`)
  const now = deps.now ?? Date.now
  // An invalid profile is refused before anything runs on the host.
  const retry = gatewayRetry(deps.ssh, deps.profile ?? '', now)
  retry.check(true)
  const deadlineAt = deps.deadlineAt ?? now() + SSH_GATEWAY_CONNECT_DEADLINE_MS

  const probe =
    deps.probe === undefined ? await probeSshGateway(deps.ssh, deps.hermes, { assertCurrent: deps.assertCurrent, deadlineAt, now }) : deps.probe

  if (!probe) {
    log('host has no usable hermes gateway tickets; keeping the private serve path')

    return null
  }

  deps.assertCurrent?.()
  const start = !probe.windowsServiceSession

  if (!start) {
    log('SSH login is in the Windows service session: attaching only, never starting')
  }

  // Attach gets what is left of the deadline after keeping room for the forward and the hello.
  const attachTimeoutMs = Math.min(deps.attachTimeoutMs ?? ATTACH_TIMEOUT_MS, deadlineAt - now() - ATTACH_FOLLOW_UP_RESERVE_MS)

  if (attachTimeoutMs < ATTACH_MIN_MS) {
    const error = attachError('Hermes on this host took too long to answer before Desktop could attach. Retry the connection.', 'gateway-attach-retry')
    retry.failed(error)
    throw error
  }

  const connectionId = deps.connectionId ?? ''
  const host = sshHost(deps.ssh)
  const row = JSON.stringify([connectionId, host])
  const options = { profile: deps.profile, timeoutMs: attachTimeoutMs }

  const attaching =
    start && attachedRows.has(row)
      ? reattachSshGateway(deps, options, now)
      : attachSshGateway(deps.ssh, deps.hermes, { ...options, start })

  const { endpoint } = await attaching.catch(error => {
    deps.assertCurrent?.()
    if (error?.kind === 'gateway-stopped') {
      const { retries } = stoppedRows.get(connectionId) ?? { retries: new Set<string>() }
      stoppedRows.set(connectionId, { row, retries: retries.add(retry.key) })
      retry.failed(error)
    }
    const excluded = ['superseded', SSH_ERROR.AUTH_FAILED, SSH_ERROR.HOST_KEY_CHANGED, SSH_ERROR.INTERACTIVE_AUTH]
    if (error?.kind === 'gateway-attach-retry' && !excluded.includes(error.cause?.kind)) {
      retry.failed(error)
    }
    throw error
  })
  deps.assertCurrent?.()
  if (host) {
    attachedRows.add(row)
  }
  // The forward targets the address the gateway listens on: an IPv6 loopback (`[::1]`, already
  // bracketed as `ssh -L` takes it) is not reachable through 127.0.0.1.
  const origin = new URL(endpoint.api_origin)
  const remotePort = Number(origin.port)
  const remoteHost = origin.hostname
  const localPort = await deps.openForward(remotePort, remoteHost)
  const tickets = createSshGatewayTickets(deps.ssh, deps.hermes, endpoint, { profile: deps.profile, now })

  const detach = async () => {
    await tickets.close().catch(() => undefined)
    await deps.cancelForward(localPort, remotePort, remoteHost).catch(() => undefined)
  }

  try {
    await tickets.channel.hello()
    deps.assertCurrent?.()
  } catch (error) {
    await detach()
    throw error
  }

  log(`attached to gateway ${endpoint.instance_id} at ${remoteHost}:${remotePort} (local ${localPort})`)

  return {
    baseUrl: `http://127.0.0.1:${localPort}`,
    localPort,
    remotePort,
    remoteHost,
    endpoint,
    probe,
    started: start,
    tickets,
    detach
  }
}

export interface PosixSshGatewayResult {
  gateway: SshGatewayConnection
  hermesPath: string
  hermesHome: string
  hermesVersion: string
}

/**
 * The gateway path of a Linux/macOS SSH connect: the same update-marker gate and `hermes` lookup
 * as the private serve path, then `connectSshGateway`. Null: keep the private serve path.
 */
export async function connectPosixSshGateway(
  deps: Omit<ConnectSshGatewayDeps, 'hermes' | 'ssh'> & { ssh: any; remoteHermesPath?: string }
): Promise<null | PosixSshGatewayResult> {
  const { ssh } = deps
  // The deadline covers the lookups below too.
  const deadlineAt = deps.deadlineAt ?? (deps.now ?? Date.now)() + SSH_GATEWAY_CONNECT_DEADLINE_MS
  const hermesHome = await probeRemoteHermesHome(ssh)
  await assertRemoteInstallUpdateClear(ssh, hermesHome)
  const hermesPath = await locateHermes(ssh, deps.remoteHermesPath || '')
  await assertRemoteInstallUpdateClear(ssh, hermesHome, hermesPath)
  const gateway = await connectSshGateway({ ...deps, ssh, hermes: expandRemotePath(hermesPath), deadlineAt })

  if (!gateway) {
    return null
  }

  const hermesVersion = (await probeHermesVersion(ssh, hermesPath).catch(() => '')) || ''

  return { gateway, hermesPath, hermesHome, hermesVersion }
}

/** The bootstrap result main publishes for an attached connection: no owned process, no token. */
export function sshGatewayBootstrapResult(attached: PosixSshGatewayResult, platform: unknown, ownershipId: string) {
  return {
    gateway: attached.gateway,
    baseUrl: attached.gateway.baseUrl,
    localPort: attached.gateway.localPort,
    remotePort: attached.gateway.remotePort,
    remoteHost: attached.gateway.remoteHost,
    platform,
    hermesPath: attached.hermesPath,
    hermesHome: attached.hermesHome,
    hermesVersion: attached.hermesVersion,
    ownershipId,
    reused: false
  }
}

/** The connection descriptor of an attached SSH host: native auth, data only (it crosses IPC). */
export function sshGatewayConnectionDescriptor({
  baseUrl,
  endpoint,
  source,
  hostLabel,
  ownershipId
}: {
  baseUrl: string
  endpoint: GatewayEndpoint
  source: unknown
  hostLabel: string
  ownershipId: string
}) {
  return {
    baseUrl,
    mode: 'remote',
    source,
    authMode: 'native',
    remoteHost: hostLabel || undefined,
    remoteIdentity: ownershipId,
    remoteKind: 'ssh',
    headers: {},
    token: '',
    wsUrl: `${baseUrl.replace(/^http/, 'ws')}/api/ws?native_dial=unminted`,
    gatewayEndpoint: endpoint
  }
}

/**
 * The remote half of tearing down an attached connection (disconnect, quit, profile removal, a
 * replaced attachment): forget its minter and close its ticket command. It runs no remote command,
 * so the gateway and every turn on it keep running; the caller drops the forward and transport.
 */
export async function releaseSshGatewayState(state: { gateway?: SshGatewayConnection; unregisterGatewayTickets?: () => void }) {
  try {
    state.unregisterGatewayTickets?.()
  } finally {
    await state.gateway?.tickets.close().catch(() => undefined)
  }
}

/**
 * Discard `scope`'s SSH state whose transport is dead. An attachment is released first, as a
 * disconnect does (its ticket issuer unregistered, its ticket command closed), so a request still
 * holding the old descriptor reads as a gone owner and never mints, or reopens a ticket command,
 * through the discarded transport. A state without one goes exactly as before: close, stop its
 * keepalive, drop it.
 */
export async function discardDeadSshState<TState extends { ssh?: { close: () => Promise<unknown> }; gateway?: SshGatewayConnection; unregisterGatewayTickets?: () => void }>(
  states: Map<string, TState>,
  scope: string,
  stopKeepalive: (scope: string) => void,
  expectedState?: TState
): Promise<void> {
  const state = states.get(scope)

  if (!state || (expectedState && state !== expectedState)) {
    return
  }

  if (state.gateway) {
    await releaseSshGatewayState(state).catch(() => undefined)
  }

  try {
    await state.ssh?.close()
  } catch {
    void 0
  }

  if (states.get(scope) === state) {
    stopKeepalive(scope)
    states.delete(scope)
  }
}
