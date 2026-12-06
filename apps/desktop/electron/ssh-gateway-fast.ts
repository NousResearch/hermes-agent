/**
 * The fast reconnect to an SSH host's gateway: no `hermes` process on the host at all.
 *
 * A full attach (ssh-gateway-attach.ts) starts the host's `hermes` CLI three or four times: probe,
 * `attach --start`, `tickets --serve`, `--version`. On a slow host each start costs seconds, and
 * all of them only relay to two things that are already running: the gateway's HTTP port and its
 * private control socket (`<home>/gateway.sock`, same-user only: hermes_cli/gateway_client.py
 * `private_control_query`). This path forwards the HTTP port and, beside it, runs a few lines of
 * stdlib Python on the host (CONTROL_RELAY_PY, ~40 ms to start where the CLI takes seconds) that
 * speaks the control socket's own line protocol over the SSH command's stdio: `identify` once, in
 * its hello, then one `session-ticket` per ticket, exactly as Desktop's local connection does
 * (local-gateway.ts `mintLocalGatewayTicket`).
 *
 * The control socket is never forwarded to a local port: a loopback listener is open to every
 * local user and process, which would hand them the socket's same-user boundary. The relay's stdio
 * belongs to this SSH session alone (the same boundary `tickets --serve` has), and it relays
 * `session-ticket` and nothing else.
 *
 * It only runs from what an earlier full attach to the same connection learned (FastAttachCache):
 * the home, the API origin and the hermes path/version. Anything it does not recognise (no answer,
 * another API origin, a gateway not ready, the profile not served) returns null and the caller
 * takes the full path, which starts a stopped gateway, runs the update gate and rewrites the cache.
 * A ticket is a credential: it is returned to the caller only, never logged.
 */
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { GATEWAY_TICKET_PURPOSES, type GatewayEndpoint, type GatewayTicketPurpose } from './local-gateway'
import { type PosixSshGatewayResult, type SshGatewayConnection, type SshGatewayTickets, validateRemoteEndpoint } from './ssh-gateway-attach'
import { createSshLineChannel, type RemoteLineStream } from './ssh-line-channel'

export const FAST_ATTACH_CACHE_VERSION = 1
/** The relay's hello: the SSH login, a Python start and one `identify`. Past it, the full attach. */
export const CONTROL_RELAY_HELLO_TIMEOUT_MS = 10_000
export const CONTROL_RELAY_PROTOCOL = 1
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

/**
 * The control relay run on the host (stdlib only, `python3 -S`). Its argument is the socket path.
 * First line out: `{"type":"hello","protocol":1,"identify":<the socket's identify reply>}` (or
 * `{"type":"error",...}`). Then per stdin line `{"id":N,"request":{...}}` it opens the socket, sends
 * the request, and answers `{"id":N,"reply":{...}}` or `{"id":N,"error":"..."}`. Only
 * `session-ticket` requests are relayed.
 */
export const CONTROL_RELAY_PY = `import json, socket, sys

SOCK = sys.argv[1]
LIMIT = 512 * 1024


def ask(request):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(10)
    try:
        s.connect(SOCK)
        s.sendall((json.dumps(request) + "\\n").encode())
        data = b""
        while b"\\n" not in data:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
            if len(data) > LIMIT:
                raise ValueError("control socket answer is too large")
        return json.loads(data.split(b"\\n")[0])
    finally:
        s.close()


def say(message):
    sys.stdout.write(json.dumps(message) + "\\n")
    sys.stdout.flush()


try:
    say({"type": "hello", "protocol": ${CONTROL_RELAY_PROTOCOL}, "identify": ask({"protocol": 1, "verb": "identify", "id": 1})})
except Exception as error:
    say({"type": "error", "error": str(error)[:200]})
    sys.exit(0)

for line in sys.stdin:
    try:
        message = json.loads(line)
        rid, request = message["id"], message["request"]
    except Exception:
        continue
    if not isinstance(request, dict) or request.get("verb") != "session-ticket":
        say({"id": rid, "error": "only session-ticket is relayed"})
        continue
    try:
        say({"id": rid, "reply": ask(request)})
    except Exception as error:
        say({"id": rid, "error": str(error)[:200]})
`

const SAFE_SOCKET_PATH_RE = /^\/[A-Za-z0-9._/-]+$/

/** The remote shell command that runs CONTROL_RELAY_PY against `socketPath` (base64: no quoting). */
export function controlRelayCommand(socketPath: string): string {
  if (!SAFE_SOCKET_PATH_RE.test(socketPath)) {
    throw new Error('control socket path is not a plain absolute path')
  }

  const program = Buffer.from(CONTROL_RELAY_PY, 'utf8').toString('base64')

  return `exec python3 -S -c 'import base64; exec(base64.b64decode("${program}"))' '${socketPath}'`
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
 * The gateway's reply to one request through the control relay. A relay that failed, answered
 * `{error}` or nothing reads as `Gateway ticket channel: …` (a stale owner to the redial); a relay
 * reopened onto another gateway keeps its `gateway-changed` kind.
 */
async function relayedReply(relay: (request: Record<string, unknown>) => Promise<any>, request: Record<string, unknown>): Promise<any> {
  try {
    const answer = await relay(request)

    if (typeof answer?.error === 'string' || !answer?.reply) {
      throw new Error(String(answer?.error || 'the control relay answered without a reply').slice(0, 200))
    }

    return answer.reply
  } catch (cause: any) {
    const message = String(cause?.message || cause)

    throw Object.assign(new Error(message.startsWith('Gateway ticket') ? message : `Gateway ticket channel: ${message}`), {
      kind: cause?.kind === 'gateway-changed' ? 'gateway-changed' : 'line-channel-closed',
      cause
    })
  }
}

/**
 * Tickets minted through the control relay, with tickets --serve's rules: `interactive` is
 * host-scoped and takes no profile; any other purpose is for the named profile's home (default:
 * the connected one). A profile the gateway does not serve is refused by name, before any I/O.
 * Transport failures read as `Gateway ticket channel: …`, which the redial treats as a stale owner.
 * `relay` sends one control request and resolves with the relay's `{reply}` or `{error}` line.
 */
export function createControlSocketTickets(
  relay: (request: Record<string, unknown>) => Promise<any>,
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
      const reply = await relayedReply(relay, { protocol: 1, id: 1, verb: 'session-ticket', params })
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
  cancelForward: (localPort: number, remotePort: number, remoteHost: string) => Promise<void>
  /** Runs a remote command over SSH with its stdio as lines (SshConnection.openLines). */
  openLines: (remoteCommand: string) => RemoteLineStream
  rememberLog?: (message: string) => void
  assertCurrent?: () => void
  now?: () => number
}

const TRANSPORT_FAILURES = ['auth-failed', 'interactive-auth', 'host-key-changed', 'unreachable']

/**
 * Forward the API port and start the control relay together, identify the gateway from the
 * relay's hello, and hand back the same shape a full attach does. Null: not recognised, take the
 * full path (nothing of this attempt is left open). A superseded boot rethrows after cleaning up.
 */
export async function connectSshGatewayFast(deps: FastAttachDeps): Promise<null | PosixSshGatewayResult> {
  const log = (message: string) => deps.rememberLog?.(`[ssh-gateway-fast] ${message}`)
  const now = deps.now ?? Date.now
  const began = now()
  const { cache } = deps
  const origin = new URL(cache.apiOrigin)
  const remotePort = Number(origin.port)
  const remoteHost = origin.hostname
  let endpoint: GatewayEndpoint | null = null

  const channel = createSshLineChannel({
    open: () => deps.openLines(controlRelayCommand(`${cache.controlHome}/gateway.sock`)),
    helloTimeoutMs: CONTROL_RELAY_HELLO_TIMEOUT_MS,
    onHello: hello => {
      if (hello?.type === 'error') {
        throw Object.assign(new Error(`control relay: ${String(hello.error || 'unknown').slice(0, 200)}`), { kind: 'line-channel-protocol' })
      }

      if (hello?.type !== 'hello' || hello.protocol !== CONTROL_RELAY_PROTOCOL) {
        throw Object.assign(new Error('control relay answered with an unknown hello'), { kind: 'line-channel-protocol' })
      }

      // A relay reopened later (after a sleep or a dropped connection) must reach the same gateway.
      if (endpoint && hello.identify?.result?.instance_id !== endpoint.instance_id) {
        throw Object.assign(new Error('Gateway ticket channel reached another gateway than attach did.'), { kind: 'gateway-changed' })
      }
    }
  })

  const [api, relay] = await Promise.allSettled([deps.openForward(remotePort, remoteHost), channel.hello()])

  const cleanup = async () => {
    await channel.close().catch(() => undefined)

    if (api.status === 'fulfilled') {
      await deps.cancelForward(api.value, remotePort, remoteHost).catch(() => undefined)
    }
  }

  const giveUp = async (what: string, reason: any): Promise<null> => {
    await cleanup()

    // Superseded: the boot is gone. A transport that cannot authenticate or reach the host fails
    // the same way on the full path: surface it as itself instead of paying for a second attempt.
    if (reason?.kind === 'superseded' || TRANSPORT_FAILURES.includes(reason?.kind)) {
      throw reason
    }

    log(`${what} (${String(reason?.message || reason).slice(0, 200)}); taking the full attach`)

    return null
  }

  if (api.status === 'rejected') {
    return giveUp('API forward failed', api.reason)
  }

  if (relay.status === 'rejected') {
    return giveUp('control relay failed', relay.reason)
  }

  try {
    deps.assertCurrent?.()
  } catch (error) {
    return giveUp('superseded', error)
  }

  const identify = relay.value.identify
  endpoint = endpointFromIdentify(identify, cache)

  if (!endpoint) {
    const r = identify?.result

    return giveUp('gateway not recognised', `state ${r?.state ?? '?'}, api ${r?.api_origin ?? '?'}`)
  }

  const localPort = api.value

  const tickets = createControlSocketTickets(request => channel.request({ request }), endpoint, {
    hermesHome: cache.hermesHome,
    served: servedHomes(identify.result)
  })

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
  forward(localPort: number, remotePort: number, remoteHost?: string): Promise<unknown>
  cancelForward(localPort: number, remotePort: number, remoteHost?: string): Promise<unknown>
  openLines(remoteCommand: string): RemoteLineStream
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
     *  API forward proves what `open()` would (auth, reach), so `open()` runs only on a fall-through. */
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

  const quick = await connectSshGatewayFast({
    cache: plan.cache,
    openForward: (remotePort, remoteHost) =>
      deps.openForward({ forward: localPort => ssh.forward(localPort, remotePort, remoteHost), pickLocalPort: deps.pickLocalPort }, remotePort),
    cancelForward: async (localPort, remotePort, remoteHost) => void (await ssh.cancelForward(localPort, remotePort, remoteHost)),
    openLines: remoteCommand => ssh.openLines(remoteCommand),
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
