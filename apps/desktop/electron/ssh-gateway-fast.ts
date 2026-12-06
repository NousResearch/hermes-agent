/**
 * The fast reconnect to an SSH host's gateway: no `hermes` process on the host at all.
 *
 * A full attach (ssh-gateway-attach.ts) starts the host's `hermes` CLI three or four times: probe,
 * `attach --start`, `tickets --serve`, `--version`. On a slow host each start costs seconds, and
 * all of them only relay to two things that are already running: the gateway's HTTP port and its
 * private control socket (`<home>/gateway.sock`, same-user only: hermes_cli/gateway_client.py
 * `private_control_query`). This path forwards both through SSH (a TCP forward and an OpenSSH
 * streamlocal forward, opened together) and speaks the control socket's own line protocol:
 * `identify` once, then one `session-ticket` per ticket, exactly as Desktop's local connection does
 * (local-gateway.ts `mintLocalGatewayTicket`).
 *
 * It only runs from what an earlier full attach to the same connection learned (FastAttachCache):
 * the home, the API origin and the hermes path/version. Anything it does not recognise (no answer,
 * another API origin, a gateway not ready, the profile not served) returns null and the caller
 * takes the full path, which starts a stopped gateway, runs the update gate and rewrites the cache.
 * A ticket is a credential: it is returned to the caller only, never logged.
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import net from 'node:net'
import path from 'node:path'

import { GATEWAY_TICKET_PURPOSES, type GatewayEndpoint, type GatewayTicketPurpose } from './local-gateway'
import { type PosixSshGatewayResult, type SshGatewayConnection, type SshGatewayTickets, validateRemoteEndpoint } from './ssh-gateway-attach'

export const FAST_ATTACH_CACHE_VERSION = 1
/** One control-socket exchange (identify or a ticket). */
export const CONTROL_QUERY_TIMEOUT_MS = 5_000
const MAX_CONTROL_REPLY_BYTES = 512 * 1024
const PROFILE_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
const REMOTE_PATH_RE = /^\/[A-Za-z0-9._/-]+$/

/** What a full attach learned about one connection, enough to reconnect without the host's CLI. */
export interface FastAttachCache {
  v: number
  /** The connected profile's home (the endpoint's profile_id). */
  profileHome: string
  /** The gateway's own home: its control socket lives there (endpoint control_home, else profile_id). */
  controlHome: string
  apiOrigin: string
  hermesHome: string
  hermesPath: string
  hermesVersion: string
  platform: { os: string; arch: string }
  savedAt: string
}

/** The cache key: the connection's config fingerprint and the profile, never the host's secrets. */
export function fastAttachKey(fingerprint: string, profile: string): string {
  return crypto.createHash('sha256').update(`${fingerprint}\0${profile || ''}`).digest('hex').slice(0, 32)
}

/** The cache entry a full attach yields, or null when it is not one this path can reuse. */
export function fastAttachCacheFrom(attached: PosixSshGatewayResult, platform: any, savedAt = new Date().toISOString()): FastAttachCache | null {
  const { endpoint } = attached.gateway
  const controlHome = endpoint.control_home || endpoint.profile_id

  if (!REMOTE_PATH_RE.test(endpoint.profile_id) || !REMOTE_PATH_RE.test(controlHome) || !attached.hermesPath) {
    return null
  }

  if (platform?.os !== 'Linux' && platform?.os !== 'Darwin') {
    return null
  }

  return {
    v: FAST_ATTACH_CACHE_VERSION,
    profileHome: endpoint.profile_id,
    controlHome,
    apiOrigin: endpoint.api_origin,
    hermesHome: attached.hermesHome,
    hermesPath: attached.hermesPath,
    hermesVersion: attached.hermesVersion || '',
    platform: { os: platform.os, arch: String(platform.arch || '') },
    savedAt
  }
}

function validCache(entry: any): entry is FastAttachCache {
  return (
    entry?.v === FAST_ATTACH_CACHE_VERSION &&
    typeof entry.profileHome === 'string' &&
    REMOTE_PATH_RE.test(entry.profileHome) &&
    typeof entry.controlHome === 'string' &&
    REMOTE_PATH_RE.test(entry.controlHome) &&
    typeof entry.apiOrigin === 'string' &&
    typeof entry.hermesPath === 'string' &&
    (entry.platform?.os === 'Linux' || entry.platform?.os === 'Darwin')
  )
}

/** A small JSON file of entries by key. Unreadable or malformed reads as empty: the full path runs. */
export function createFastAttachStore(file: string, fsImpl: Pick<typeof fs, 'readFileSync' | 'writeFileSync' | 'renameSync' | 'mkdirSync'> = fs) {
  const readAll = (): Record<string, unknown> => {
    try {
      const parsed = JSON.parse(String(fsImpl.readFileSync(file, 'utf8')))

      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
    } catch {
      return {}
    }
  }

  return {
    read(key: string): FastAttachCache | null {
      const entry = readAll()[key]

      return validCache(entry) ? entry : null
    },
    write(key: string, entry: FastAttachCache | null): void {
      const all = readAll()

      if (entry) {
        all[key] = entry
      } else {
        delete all[key]
      }

      fsImpl.mkdirSync(path.dirname(file), { recursive: true })
      const tmp = `${file}.${process.pid}.tmp`
      fsImpl.writeFileSync(tmp, JSON.stringify(all, null, 2))
      fsImpl.renameSync(tmp, file)
    }
  }
}

/** One request line to the forwarded control socket; its first reply line, parsed. */
export function queryControlSocket(
  connect: () => net.Socket,
  request: Record<string, unknown>,
  timeoutMs = CONTROL_QUERY_TIMEOUT_MS
): Promise<any> {
  return new Promise((resolve, reject) => {
    const socket = connect()
    let buffer = ''
    let settled = false

    const finish = (error: Error | null, value?: any) => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      socket.destroy()

      if (error) {
        reject(error)
      } else {
        resolve(value)
      }
    }

    const timer = setTimeout(() => finish(new Error('control socket did not answer in time')), timeoutMs)
    timer.unref?.()
    socket.on('connect', () => socket.write(`${JSON.stringify(request)}\n`))
    socket.on('error', error => finish(new Error(`control socket: ${error.message}`)))
    socket.on('close', () => finish(new Error('control socket closed without an answer')))
    socket.on('data', chunk => {
      buffer += chunk.toString('utf8')

      if (buffer.length > MAX_CONTROL_REPLY_BYTES) {
        return finish(new Error('control socket answer is too large'))
      }

      const newline = buffer.indexOf('\n')

      if (newline < 0) {
        return
      }

      try {
        finish(null, JSON.parse(buffer.slice(0, newline)))
      } catch {
        finish(new Error('control socket answered without JSON'))
      }
    })
  })
}

/** A ready (or restart-wait) gateway's `identify` result, as the endpoint a full attach returns. */
export function endpointFromIdentify(identify: any, cache: FastAttachCache): GatewayEndpoint | null {
  const result = identify?.ok === true && identify.protocol === 1 && identify.id === 1 ? identify.result : null

  if (!result || result.kind !== 'hermes-gateway') {
    return null
  }

  const attachable = result.state === 'ready' || (result.state === 'draining' && result.reason_code === 'restart_wait')

  if (!attachable || result.api_origin !== cache.apiOrigin || !servedHomes(result).includes(cache.profileHome)) {
    return null
  }

  try {
    return validateRemoteEndpoint({
      api_origin: result.api_origin,
      authority_epoch: result.authority_epoch,
      capabilities: Array.isArray(result.capabilities) ? [...result.capabilities].sort() : result.capabilities,
      code_sha: result.code_sha,
      control_home: cache.controlHome === cache.profileHome ? null : cache.controlHome,
      instance_id: result.instance_id,
      profile_id: cache.profileHome,
      runtime_protocol: result.runtime_protocol,
      supervisor: result.supervisor
    })
  } catch {
    return null
  }
}

function servedHomes(identifyResult: any): string[] {
  const entries = Array.isArray(identifyResult?.served_profiles) ? identifyResult.served_profiles : []

  return entries.map((entry: any) => entry?.profile_id).filter((home: unknown): home is string => typeof home === 'string' && Boolean(home))
}

/**
 * Tickets minted on the forwarded control socket, with tickets --serve's rules: `interactive` is
 * host-scoped and takes no profile; any other purpose is for the named profile's home (default:
 * the connected one). A profile the gateway does not serve is refused by name, before any I/O.
 * Transport failures read as `Gateway ticket channel: …`, which the redial treats as a stale owner.
 */
export function createControlSocketTickets(
  connect: () => net.Socket,
  endpoint: GatewayEndpoint,
  { hermesHome, served }: { hermesHome: string; served: string[] }
): SshGatewayTickets {
  let closed = false

  const homeOf = (profile: null | string | undefined): string => {
    const name = String(profile || '').trim()

    if (!name) {
      return endpoint.profile_id
    }

    if (!PROFILE_NAME_RE.test(name)) {
      throw Object.assign(new Error('profile must be a profile name'), { kind: 'gateway-profile-refused', code: 'invalid_request' })
    }

    return name === 'default' ? hermesHome : `${hermesHome}/profiles/${name}`
  }

  return {
    async mint(purpose: GatewayTicketPurpose, profile: null | string = null): Promise<string> {
      if (closed) {
        throw Object.assign(new Error('Gateway ticket channel is closed'), { kind: 'line-channel-closed' })
      }

      if (!(GATEWAY_TICKET_PURPOSES as readonly string[]).includes(purpose)) {
        throw Object.assign(new Error(`Gateway ticket refused: unsupported purpose ${purpose}`), { kind: 'gateway-ticket-refused' })
      }

      const home = purpose === 'interactive' ? endpoint.profile_id : homeOf(profile)

      if (purpose !== 'interactive' && !served.includes(home)) {
        throw Object.assign(new Error('the running gateway does not serve this profile'), { kind: 'gateway-profile-refused', code: 'profile_not_served' })
      }

      const params = { profile_id: home, instance_id: endpoint.instance_id, purpose, ...(purpose === 'interactive' ? { scope: 'host' } : {}) }
      let reply: any

      try {
        reply = await queryControlSocket(connect, { protocol: 1, id: 1, verb: 'session-ticket', params })
      } catch (cause: any) {
        throw Object.assign(new Error(`Gateway ticket channel: ${cause?.message || cause}`), { kind: 'line-channel-closed', cause })
      }

      const grant = reply?.ok === true && reply.protocol === 1 && reply.id === 1 ? reply.result : null

      if (grant?.instance_id !== endpoint.instance_id || grant?.profile_id !== home || typeof grant?.ticket !== 'string' || !grant.ticket) {
        const message = typeof reply?.error === 'string' ? reply.error.slice(0, 200) : 'the gateway refused the ticket'

        throw Object.assign(new Error(`Gateway ticket refused: ${message}`), { kind: 'gateway-ticket-refused' })
      }

      return grant.ticket
    },
    async close() {
      closed = true
    }
  }
}

export interface FastAttachDeps {
  cache: FastAttachCache
  /** Opens a local TCP forward to the gateway's API port; resolves the local port. */
  openForward: (remotePort: number, remoteHost: string) => Promise<number>
  /** Opens a local TCP forward to a remote unix socket; resolves the local port. */
  openSocketForward: (remotePath: string) => Promise<number>
  cancelForward: (localPort: number, remotePort: number, remoteHost: string) => Promise<void>
  cancelSocketForward: (localPort: number, remotePath: string) => Promise<void>
  connectLocal?: (port: number) => net.Socket
  rememberLog?: (message: string) => void
  assertCurrent?: () => void
  now?: () => number
}

/**
 * Forward the API port and the control socket together, identify the gateway on the socket, and
 * hand back the same shape a full attach does. Null: not recognised, take the full path (nothing
 * of this attempt is left open). A superseded boot rethrows after cleaning up.
 */
export async function connectSshGatewayFast(deps: FastAttachDeps): Promise<null | PosixSshGatewayResult> {
  const log = (message: string) => deps.rememberLog?.(`[ssh-gateway-fast] ${message}`)
  const now = deps.now ?? Date.now
  const began = now()
  const { cache } = deps
  const connectLocal = deps.connectLocal ?? ((port: number) => net.createConnection(port, '127.0.0.1'))
  const origin = new URL(cache.apiOrigin)
  const remotePort = Number(origin.port)
  const remoteHost = origin.hostname
  const socketPath = `${cache.controlHome}/gateway.sock`

  const [api, control] = await Promise.allSettled([deps.openForward(remotePort, remoteHost), deps.openSocketForward(socketPath)])

  const cleanup = async () => {
    if (api.status === 'fulfilled') {
      await deps.cancelForward(api.value, remotePort, remoteHost).catch(() => undefined)
    }

    if (control.status === 'fulfilled') {
      await deps.cancelSocketForward(control.value, socketPath).catch(() => undefined)
    }
  }

  if (api.status === 'rejected' || control.status === 'rejected') {
    const reason = api.status === 'rejected' ? api.reason : (control as PromiseRejectedResult).reason
    await cleanup()

    if (reason?.kind === 'superseded') {
      throw reason
    }

    // A transport that cannot authenticate or reach the host fails the same way on the full path:
    // surface it as itself instead of paying for a second attempt.
    if (['auth-failed', 'interactive-auth', 'host-key-changed', 'unreachable'].includes(reason?.kind)) {
      throw reason
    }

    log(`forwards failed (${String(reason?.message || reason).slice(0, 200)}); taking the full attach`)

    return null
  }

  const controlPort = control.value
  let identify: any

  try {
    deps.assertCurrent?.()
    identify = await queryControlSocket(() => connectLocal(controlPort), { protocol: 1, verb: 'identify', id: 1 })
    deps.assertCurrent?.()
  } catch (error: any) {
    await cleanup()

    if (error?.kind === 'superseded') {
      throw error
    }

    log(`identify failed (${String(error?.message || error).slice(0, 200)}); taking the full attach`)

    return null
  }

  const endpoint = endpointFromIdentify(identify, cache)

  if (!endpoint) {
    await cleanup()
    const r = identify?.result
    log(`gateway not recognised (state ${r?.state ?? '?'}, api ${r?.api_origin ?? '?'}); taking the full attach`)

    return null
  }

  const localPort = api.value
  const tickets = createControlSocketTickets(() => connectLocal(controlPort), endpoint, { hermesHome: cache.hermesHome, served: servedHomes(identify.result) })

  const detach = async () => {
    await tickets.close().catch(() => undefined)
    await cleanup()
  }

  log(`attached to gateway ${endpoint.instance_id} without the host CLI (${now() - began} ms)`)

  const gateway: SshGatewayConnection = {
    baseUrl: `http://127.0.0.1:${localPort}`,
    localPort,
    remotePort,
    remoteHost,
    endpoint,
    probe: { protocol: 1, purposes: [...GATEWAY_TICKET_PURPOSES], windowsServiceSession: false },
    started: false,
    tickets,
    detach
  }

  return { gateway, hermesPath: cache.hermesPath, hermesHome: cache.hermesHome, hermesVersion: cache.hermesVersion }
}

/** A connect's fast-attach plan: the cache key, what an earlier full attach left there, and whether
 *  the transport's `open()` was deferred to the fast attach's forwards. */
export interface SshFastAttachPlan {
  key: string
  cache: FastAttachCache | null
  openDeferred: boolean
}

export const NO_SSH_FAST_ATTACH: SshFastAttachPlan = { key: '', cache: null, openDeferred: false }

/** The SshConnection surface a fast attach drives (ssh-connection.ts). */
export interface SshFastAttachTransport {
  readonly multiplexed: boolean
  open(options: { signal?: AbortSignal }): Promise<unknown>
  forward(localPort: number, remotePort: number | null, remoteHost?: string): Promise<unknown>
  cancelForward(localPort: number, remotePort: number | null, remoteHost?: string): Promise<unknown>
  adoptOpenedByForward(): void
}

/** The reconnect cache main keeps (one JSON file, keyed per connection fingerprint + profile). */
export function createSshFastAttach(file: () => string, rememberLog: (message: string) => void) {
  let store: ReturnType<typeof createFastAttachStore> | null = null
  const cacheStore = () => (store ??= createFastAttachStore(file()))

  return {
    /** The plan for a connect; empty when attaching is off. */
    plan(enabled: boolean, fingerprint: string, profile: string): SshFastAttachPlan {
      const key = enabled ? fastAttachKey(fingerprint, profile) : ''

      return { key, cache: key ? cacheStore().read(key) : null, openDeferred: false }
    },
    /** Open a transport this connect created. On a no-mux transport with a cache the fast attach's
     *  forwards prove what `open()` would (auth, reach), so `open()` runs only on a fall-through. */
    async open(ssh: SshFastAttachTransport, plan: SshFastAttachPlan, signal?: AbortSignal): Promise<SshFastAttachPlan> {
      if (plan.cache && !ssh.multiplexed) {
        return { ...plan, openDeferred: true }
      }

      await ssh.open({ signal })

      return plan
    },
    /** What the next connect may skip to; a host that kept the private serve has nothing to skip to. */
    remember(plan: SshFastAttachPlan, attached: PosixSshGatewayResult | null, platform: any) {
      if (!plan.key) {
        return
      }

      try {
        cacheStore().write(plan.key, attached ? fastAttachCacheFrom(attached, platform) : null)
      } catch (error: any) {
        rememberLog(`[ssh-gateway-fast] could not save the reconnect cache: ${error?.message || error}`)
      }
    }
  }
}

/**
 * The fast attach over `ssh` for a plan with a cache: the result on success; null (after running a
 * deferred `open()`) when the caller must take the full path.
 */
export async function trySshFastAttach(
  ssh: SshFastAttachTransport,
  plan: SshFastAttachPlan,
  deps: Pick<FastAttachDeps, 'rememberLog' | 'assertCurrent'> & {
    signal?: AbortSignal
    /** remote-lifecycle.ts `openForward`: picks a local port, retrying bind collisions. */
    openForward: (spec: { forward: (localPort: number) => Promise<unknown>; pickLocalPort: () => Promise<any> }, remotePort: number) => Promise<number>
    pickLocalPort: () => Promise<any>
  }
): Promise<null | PosixSshGatewayResult> {
  if (!plan.cache) {
    return null
  }

  const viaForward = (forward: (localPort: number) => Promise<unknown>, remotePort: number) =>
    deps.openForward({ forward, pickLocalPort: deps.pickLocalPort }, remotePort)

  const quick = await connectSshGatewayFast({
    cache: plan.cache,
    openForward: (remotePort, remoteHost) => viaForward(localPort => ssh.forward(localPort, remotePort, remoteHost), remotePort),
    openSocketForward: remotePath => viaForward(localPort => ssh.forward(localPort, null, remotePath), 0),
    cancelForward: async (localPort, remotePort, remoteHost) => void (await ssh.cancelForward(localPort, remotePort, remoteHost)),
    cancelSocketForward: async (localPort, remotePath) => void (await ssh.cancelForward(localPort, null, remotePath)),
    rememberLog: deps.rememberLog,
    assertCurrent: deps.assertCurrent
  })

  if (quick) {
    ssh.adoptOpenedByForward()

    return quick
  }

  if (plan.openDeferred) {
    await ssh.open({ signal: deps.signal })
  }

  return null
}
