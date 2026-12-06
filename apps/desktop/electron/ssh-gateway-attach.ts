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
 * - `attach --start` runs on every connect and reconnect. A Windows host whose SSH login is in the
 *   service session (`windows_service_session`) is attached only, never started: a gateway started
 *   there would refuse the user's own apps.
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
import { withRemoteTimeout } from './ssh-connection'
import { createSshLineChannel, type RemoteLineStream, type SshLineChannel } from './ssh-line-channel'

export const GATEWAY_TICKETS_PROTOCOL = 1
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

export interface GatewayTicketsProbe {
  protocol: number
  purposes: string[]
  windowsServiceSession: boolean
}

export interface SshGatewayExec {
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

// Every attach failure but a Windows service session (never attached) and a refused profile name
// (refused on either path) ends with the opt-out: the private serve path still serves that host.
function attachError(
  message: string,
  kind: SshGatewayAttachErrorKind,
  extra: Record<string, unknown> = {},
  { optOut = kind !== 'gateway-not-running' }: { optOut?: boolean } = {}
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
 * gateway's own message. `kind`: `gateway-not-running` (service session, nothing running),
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
  // A getter lets the command open before attach has answered (connectSshGateway's parallel mode):
  // a hello that arrives while it returns null skips the gateway check, which that caller then
  // makes itself; every hello after that is checked here.
  endpoint: GatewayEndpoint | (() => GatewayEndpoint | null),
  { profile = '', requestTimeoutMs, helloTimeoutMs }: { profile?: string; requestTimeoutMs?: number; helloTimeoutMs?: number } = {}
): SshGatewayTickets & { channel: SshLineChannel } {
  const expected = () => (typeof endpoint === 'function' ? endpoint() : endpoint)

  const channel = createSshLineChannel({
    open: () => ssh.openLines(ticketsServeCommand(hermes, profile)),
    helloTimeoutMs,
    requestTimeoutMs,
    onHello: hello => {
      if (hello?.type === 'error') {
        throw attachError(`Gateway ticket channel refused: ${hello.error?.message || hello.error?.code || 'unknown'}`, 'gateway-changed')
      }

      if (hello?.type !== 'hello' || hello.protocol !== GATEWAY_TICKETS_PROTOCOL) {
        throw attachError('Gateway ticket channel answered with an unknown hello.', 'gateway-changed')
      }

      const known = expected()

      if (known && hello.endpoint?.instance_id !== known.instance_id) {
        throw attachError('Gateway ticket channel reached another gateway than attach did.', 'gateway-changed')
      }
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
        reply = await channel.request(body)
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
  probe?: GatewayTicketsProbe | null
  openForward: (remotePort: number, remoteHost: string) => Promise<number>
  cancelForward: (localPort: number, remotePort: number, remoteHost: string) => Promise<void>
  rememberLog?: (message: string) => void
  assertCurrent?: () => void
  attachTimeoutMs?: number
  /** When the whole flow must have ended (default: SSH_GATEWAY_CONNECT_DEADLINE_MS from now). */
  deadlineAt?: number
  now?: () => number
  /**
   * Run probe, `attach --start` and `tickets --serve` together instead of one after another. Only
   * for a Linux/macOS host (never a Windows service session, so attach always asks to start, as
   * the sequential path does there). Ignored when the caller already probed.
   */
  parallel?: boolean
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
  profileArgs(deps.profile ?? '')
  const deadlineAt = deps.deadlineAt ?? now() + SSH_GATEWAY_CONNECT_DEADLINE_MS

  if (deps.parallel && deps.probe === undefined) {
    return connectSshGatewayParallel(deps, deadlineAt, now, log)
  }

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
    throw attachError('Hermes on this host took too long to answer before Desktop could attach. Retry the connection.', 'gateway-attach-retry')
  }

  const { endpoint } = await attachSshGateway(deps.ssh, deps.hermes, { profile: deps.profile, start, timeoutMs: attachTimeoutMs })
  deps.assertCurrent?.()
  // The forward targets the address the gateway listens on: an IPv6 loopback (`[::1]`, already
  // bracketed as `ssh -L` takes it) is not reachable through 127.0.0.1.
  const origin = new URL(endpoint.api_origin)
  const remotePort = Number(origin.port)
  const remoteHost = origin.hostname
  const localPort = await deps.openForward(remotePort, remoteHost)
  const tickets = createSshGatewayTickets(deps.ssh, deps.hermes, endpoint, { profile: deps.profile })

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

/**
 * connectSshGateway's parallel mode. On a slow host every `hermes` call spends seconds starting
 * Python before it answers, and probe, attach and the ticket command need nothing from each other
 * to begin, so they start together; the connect then waits for the slowest instead of their sum.
 * The verdicts keep the sequential path's order: a probe that is not `supported` still decides
 * (null keeps the private serve, indeterminate fails the connect), attach's endpoint is what gets
 * forwarded, and the ticket command's hello must name that same gateway; a hello that came too
 * early (no gateway yet, or another one) is opened again once attach has answered.
 */
async function connectSshGatewayParallel(
  deps: ConnectSshGatewayDeps,
  deadlineAt: number,
  now: () => number,
  log: (message: string) => void
): Promise<null | SshGatewayConnection> {
  const began = now()
  const took = () => `${now() - began} ms`
  const attachTimeoutMs = Math.min(deps.attachTimeoutMs ?? ATTACH_TIMEOUT_MS, deadlineAt - now() - ATTACH_FOLLOW_UP_RESERVE_MS)

  if (attachTimeoutMs < ATTACH_MIN_MS) {
    throw attachError('Hermes on this host took too long to answer before Desktop could attach. Retry the connection.', 'gateway-attach-retry')
  }

  let attached: GatewayEndpoint | null = null
  const probeRun = probeSshGateway(deps.ssh, deps.hermes, { assertCurrent: deps.assertCurrent, deadlineAt, now })
  const attachRun = attachSshGateway(deps.ssh, deps.hermes, { profile: deps.profile, start: true, timeoutMs: attachTimeoutMs })
  let tickets = createSshGatewayTickets(deps.ssh, deps.hermes, () => attached, { profile: deps.profile })
  const earlyHello = tickets.channel.hello()
  // Each is awaited below or settled on the way out; none may surface as an unhandled rejection.
  probeRun.catch(() => undefined)
  attachRun.catch(() => undefined)
  earlyHello.catch(() => undefined)

  const abandon = async () => {
    await tickets.close().catch(() => undefined)
    await attachRun.catch(() => undefined)
  }

  let probe: GatewayTicketsProbe | null

  try {
    probe = await probeRun
  } catch (error) {
    await abandon()
    throw error
  }

  if (!probe) {
    await abandon()
    log('host has no usable hermes gateway tickets; keeping the private serve path')

    return null
  }

  if (probe.windowsServiceSession) {
    // Not a Linux/macOS host after all: never keep a gateway this mode asked to start there.
    await abandon()
    throw attachError('The host reported a Windows service session to a Linux/macOS connect. Retry the connection.', 'gateway-attach-retry')
  }

  let endpoint: GatewayEndpoint

  try {
    deps.assertCurrent?.()
    ;({ endpoint } = await attachRun)
    deps.assertCurrent?.()
  } catch (error) {
    await tickets.close().catch(() => undefined)
    throw error
  }

  attached = endpoint
  log(`probe and attach answered (${took()})`)
  const origin = new URL(endpoint.api_origin)
  const remotePort = Number(origin.port)
  const remoteHost = origin.hostname
  let localPort: number

  try {
    localPort = await deps.openForward(remotePort, remoteHost)
  } catch (error) {
    await tickets.close().catch(() => undefined)
    throw error
  }

  const detach = async () => {
    await tickets.close().catch(() => undefined)
    await deps.cancelForward(localPort, remotePort, remoteHost).catch(() => undefined)
  }

  try {
    const hello = await earlyHello.catch(() => null)

    if (hello?.endpoint?.instance_id !== endpoint.instance_id) {
      log('ticket command answered before attach named its gateway; opening it again')
      await tickets.close().catch(() => undefined)
      tickets = createSshGatewayTickets(deps.ssh, deps.hermes, endpoint, { profile: deps.profile })
      await tickets.channel.hello()
    }

    deps.assertCurrent?.()
  } catch (error) {
    await detach()
    throw error
  }

  log(`attached to gateway ${endpoint.instance_id} at ${remoteHost}:${remotePort} (local ${localPort}, ${took()})`)

  return {
    baseUrl: `http://127.0.0.1:${localPort}`,
    localPort,
    remotePort,
    remoteHost,
    endpoint,
    probe,
    started: true,
    // Final by now: a reopen only happens above.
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
  const now = deps.now ?? Date.now
  const began = now()
  // The deadline covers the lookups below too.
  const deadlineAt = deps.deadlineAt ?? now() + SSH_GATEWAY_CONNECT_DEADLINE_MS
  // Each ssh call is its own connection on Windows (no ControlMaster), so the two read-only
  // lookups go together, and the update gate runs once, after them, over the install root AND the
  // located checkout (a superset of the root-only gate the private serve path also runs first).
  const [hermesHome, hermesPath] = await Promise.all([probeRemoteHermesHome(ssh), locateHermes(ssh, deps.remoteHermesPath || '')])
  await assertRemoteInstallUpdateClear(ssh, hermesHome, hermesPath)
  deps.rememberLog?.(`[ssh-gateway] host checks done (${now() - began} ms)`)
  // Only feeds the connection log line: it runs beside the attach instead of after it.
  const versionRun = probeHermesVersion(ssh, hermesPath).catch(() => '')
  const gateway = await connectSshGateway({ ...deps, ssh, hermes: expandRemotePath(hermesPath), deadlineAt, parallel: true })

  if (!gateway) {
    return null
  }

  const hermesVersion = (await versionRun) || ''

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
  stopKeepalive: (scope: string) => void
): Promise<void> {
  const state = states.get(scope)

  if (state?.gateway) {
    await releaseSshGatewayState(state).catch(() => undefined)
  }

  try {
    await state?.ssh?.close()
  } catch {
    void 0
  }

  stopKeepalive(scope)
  states.delete(scope)
}
