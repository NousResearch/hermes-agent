import { spawn } from 'node:child_process'
import crypto from 'node:crypto'

import { SAVED_STATE_REFUSED } from './backend-start-failure'
import { profileCollectionRoute, profileRouteSuffix } from './profile-routes'
import { mountFreeEnv } from './relaunch-target'
import { hiddenWindowsChildOptions, windowsShellCommand } from './windows-child-options'

// `hermes gateway ensure` answers with a protocol verdict (ready, or `starting: deadline`) within
// its own startup deadline: `--timeout` defaults to 60 s (hermes_cli/gateway_runtime.py
// DEFAULT_ENSURE_TIMEOUT). The client is killed only after that deadline plus interpreter start
// and verdict output, so a slow-but-valid cold start is never reported as "produced no result".
const GATEWAY_ENSURE_PROTOCOL_DEADLINE_MS = 60_000
const GATEWAY_ENSURE_CLIENT_GRACE_MS = 15_000

/** Run one bounded `hermes ... gateway <verb>` client (`ensure` by default; `restart` for a stale owner). */
export function runGatewayEnsure(
  backend, cwd: string, home: string, parentEnv: NodeJS.ProcessEnv = process.env,
  { timeoutMs = GATEWAY_ENSURE_PROTOCOL_DEADLINE_MS + GATEWAY_ENSURE_CLIENT_GRACE_MS, label = 'hermes gateway ensure', execPath = process.execPath }: { timeoutMs?: number; label?: string; execPath?: string } = {}
): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    // The gateway this starts outlives a dev session and Desktop reaches it without an Origin
    // (main-process HTTP, Origin-stripped socket dials): it never trusts the dev renderer.
    const { HERMES_DESKTOP_DEV_SERVER: _devServer, ...env } = mountFreeEnv({ ...parentEnv, HERMES_HOME: home, ...backend.env }, backend.command, execPath)
    // shell: true hands cmd.exe one command line it cuts at the first unquoted space,
    // so an install under `C:\Users\John Doe\...` must arrive quoted (#74064).
    const child = spawn(windowsShellCommand(backend.command, Boolean(backend.shell)), backend.args, hiddenWindowsChildOptions({ cwd, env, shell: backend.shell, stdio: ['ignore', 'pipe', 'pipe'] }))
    let stdout = ''
    let stderr = ''
    let expired: Error | undefined
    let forceTimer: ReturnType<typeof setTimeout> | undefined

    const expire = (message: string) => {
      if (expired) { return }
      expired = new Error(message)
      child.kill()
      forceTimer = setTimeout(() => { child.kill('SIGKILL'); reject(expired) }, 1000)
    }

    // Only the bounded CLI client is ours. Never retain/kill its detached owner.
    const timer = setTimeout(() => expire(`${label} timed out`), timeoutMs)
    child.stdout?.on('data', data => { stdout += data.toString();

 if (stdout.length > 65536) { stdout = stdout.slice(0, 65536); expire(`${label} output exceeded limit`) } })
    // Diagnostics only (never protocol): an older `hermes` without the subcommand, a missing
    // profile or an import crash explain themselves here while stdout stays empty.
    child.stderr?.on('data', data => { stderr = (stderr + data.toString()).slice(-4096) })
    child.on('error', () => { clearTimeout(timer); clearTimeout(forceTimer); reject(new Error(`Could not run ${label}`)) })
    // A client that exits on SIGTERM still resolves (callers such as restartLocalGatewayOwner log a
    // non-zero exit; a stale-owner ensure then refuses to attach if the owner is still stale). Only
    // one that outlives the force-kill deadline rejects. An expired run never reads as success, and
    // its last diagnostic line names the deadline.
    child.on('close', code => {
      clearTimeout(timer)
      clearTimeout(forceTimer)

      if (expired) { resolve({ code: code || 7, stdout, stderr: `${stderr}\n${expired.message}`.trim() }) }
      else { resolve({ code: code ?? 7, stdout, stderr }) }
    })
  })
}

import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'

import type { GatewayEndpoint } from './gateway-endpoint'

export type { GatewayEndpoint }

/** Whether `endpoint` is this machine's gateway. Only such an endpoint may reach a local-only action:
 *  its control socket, its profile homes on this disk, its owner restart, its loopback origin. */
export function isLocalGatewayEndpoint(endpoint: GatewayEndpoint | null | undefined): endpoint is GatewayEndpoint {
  return Boolean(endpoint) && endpoint!.transport === undefined
}

/** Throws unless `endpoint` is this machine's gateway (`isLocalGatewayEndpoint`). */
export function assertLocalGatewayAction(endpoint: GatewayEndpoint, action: string): void {
  if (!isLocalGatewayEndpoint(endpoint)) {
    throw new Error(`Refused ${action}: the gateway endpoint is not on this machine`)
  }
}

/** Outcome of `hermes gateway restart`. Desktop owner restarts return this so a refused restart
 *  (live sessions, no TTY) cannot be mistaken for success. */
export type GatewayOwnerRestartResult = { code: number; stdout: string; stderr: string }

/** Requests a restart of a ready owner whose code differs from this client's. Resolves as soon as the
 *  restart is requested: `{ done }` settles when the restart client exits; null when none was requested.
 *  Never awaited to completion before re-discovery: a supervised restart waits for the old owner to
 *  drain, and a turn parked on approval/clarify there waits for an answer only this window can give. */
export type StaleGatewayRestart = (endpoint: GatewayEndpoint, stale: { gateway: string; client: string }) => Promise<null | { done: Promise<GatewayOwnerRestartResult | void>; broken: boolean }>

/** The profile whose `hermes --profile P gateway restart` replaces the process behind `endpoint`:
 *  the multiplexer root (`default`) for a served secondary, else the endpoint's own profile home. */
export function gatewayOwnerProfile(endpoint: GatewayEndpoint): string {
  assertLocalGatewayAction(endpoint, 'a local gateway owner restart')
  const home = endpoint.control_home || endpoint.profile_id

  return path.basename(path.dirname(home)) === 'profiles' ? path.basename(home) : 'default'
}

// `hermes gateway restart` drains in-flight turns before the owner exits; the CLI client is
// bounded so a wedged drain cannot hang Restart. The gateway's own drain is unaffected by the kill.
export const GATEWAY_RESTART_CLIENT_TIMEOUT_MS = 120_000

/** One diagnostic line from a restart client's output. Prefer the live-session refusal: Desktop used
 *  to log only the last combined line, which hid that refusal behind a later stderr hint (#168592). */
export function gatewayRestartDiagnostic(result: { stdout?: string; stderr?: string }): string {
  const lines = `${result.stdout ?? ''}\n${result.stderr ?? ''}`.split(/\r?\n/).map(line => line.trim()).filter(Boolean)
  const refusal = lines.find(line => /live session\(s\) would be interrupted/i.test(line))

  return (refusal || lines.slice(-3).join(' ')).replace(/\.+$/, '')
}

function ownerRestartFailed(outcome: GatewayOwnerRestartResult | void): outcome is GatewayOwnerRestartResult {
  return Boolean(outcome && outcome.code !== 0)
}

const OWNER_RESTART_FLAGS = ['--when-idle', '--detach'] as const
const FORCED_RESTART_FLAGS = ['--yes', '--detach'] as const

/** Flags argparse named on an exit-2 `unrecognized arguments:` line. */
function unrecognizedRestartFlags(stderr: string): Set<string> {
  const match = stderr.match(/unrecognized arguments:(.*)$/m)

  return new Set((match?.[1] ?? '').trim().split(/\s+/).filter(Boolean))
}

/** Home directory that owns the gateway process behind `endpoint`. */
export function gatewayOwnerHome(endpoint: GatewayEndpoint): string {
  return endpoint.control_home || endpoint.profile_id
}

function isWindowsLaunchPath(item: string): boolean {
  return /^[a-zA-Z]:[\\/]/.test(item) || item.startsWith('\\\\')
}

/** Launch executable and script only. Later argv entries and Windows slash flags (`/c`, `/Q`) are not install paths. */
export function ownerLaunchPaths(argv: unknown, platform: NodeJS.Platform = process.platform): string[] {
  if (!Array.isArray(argv)) {return []}
  const items = argv.filter((item): item is string => typeof item === 'string')
  const paths: string[] = []
  const launch = (item: string | undefined) => {
    if (!item || item.startsWith('-')) {return}
    if (platform === 'win32' ? isWindowsLaunchPath(item) : path.posix.isAbsolute(item)) {paths.push(item)}
  }

  launch(items[0])
  if (items[1] && !items[1].startsWith('-')) {launch(items[1])}

  return paths
}

async function pathMissing(item: string): Promise<boolean> {
  try { await fs.access(item); return false } catch { return true }
}

async function recordedIdentityReplaced(identity: unknown): Promise<boolean> {
  if (!identity || typeof identity !== 'object') {return false}
  for (const key of ['executable', 'package'] as const) {
    const stamp = (identity as Record<string, any>)[key]
    if (!stamp || typeof stamp.path !== 'string') {continue}
    // A path stamped missing at boot is broken whether or not a file later appears there.
    if (stamp.missing === true) {return true}
    try {
      const info = await fs.stat(stamp.path, { bigint: true })
      if (stamp.ino != null && info.ino !== BigInt(stamp.ino)) {return true}
      if (stamp.dev != null && info.dev !== BigInt(stamp.dev)) {return true}
      if (stamp.mtime_ns != null && info.mtimeNs !== BigInt(stamp.mtime_ns)) {return true}
      if (stamp.size != null && info.size !== BigInt(stamp.size)) {return true}
    } catch {
      return true
    }
  }

  return false
}

async function linuxExecutableDeleted(pid: unknown): Promise<boolean> {
  if (process.platform !== 'linux' || typeof pid !== 'number' || !Number.isInteger(pid) || pid <= 0) {return false}
  try {
    return (await fs.readlink(`/proc/${pid}/exe`)).endsWith(' (deleted)')
  } catch {
    return false
  }
}

/** True when the live owner's install is gone or was replaced under it (#168592, #171355).
 *  A code-sha mismatch with the boot files still in place is a healthy stale owner. */
export async function ownerInstallMissing(home: string): Promise<boolean> {
  try {
    const record = JSON.parse(await fs.readFile(path.join(home, 'gateway_state.json'), 'utf8'))

    if (await recordedIdentityReplaced(record?.install_identity)) {return true}
    if (await linuxExecutableDeleted(record?.pid)) {return true}
    for (const item of ownerLaunchPaths(record?.argv)) {
      if (await pathMissing(item)) {return true}
    }

    return false
  } catch {
    return false
  }
}

/** Healthy stale owner: `gateway restart --when-idle --detach` (no interrupt). Broken owner whose
 *  install paths are gone: `--yes --detach`. Without a service, `--detach` keeps the replacement
 *  out of this bounded client. Flags an older runtime rejects are dropped and the restart retried. */
export async function runGatewayOwnerRestart(
  run: (args: string[]) => Promise<{ code: number; stdout: string; stderr: string }>,
  ownerProfile: string,
  opts: { force?: boolean } = {}
): Promise<{ code: number; stdout: string; stderr: string }> {
  const base = ['--profile', ownerProfile, 'gateway', 'restart']
  let flags = [...(opts.force ? FORCED_RESTART_FLAGS : OWNER_RESTART_FLAGS)]

  for (;;) {
    const result = await run([...base, ...flags])

    if (result.code !== 2) {return result}
    const unknown = unrecognizedRestartFlags(result.stderr)
    const next = flags.filter(flag => !unknown.has(flag))

    if (next.length === flags.length) {return result}
    flags = next
  }
}

/** The Models page's "Restart Hermes" for the descriptor `connection` resolved to: restarts the owner
 *  only when it is this machine's gateway. Returns whether a restart ran. */
export async function restartLocalGatewayBehind(
  connection: { gatewayEndpoint?: GatewayEndpoint } | null | undefined,
  restart: (ownerProfile: string, opts?: { force?: boolean }) => Promise<unknown>
): Promise<boolean> {
  const endpoint = connection?.gatewayEndpoint

  if (!isLocalGatewayEndpoint(endpoint)) {return false}
  // The Models page asked for a restart. A healthy owner waits until idle; a missing or
  // replaced install is forced, the same split as a stale-owner restart.
  await restart(gatewayOwnerProfile(endpoint), { force: await ownerInstallMissing(gatewayOwnerHome(endpoint)) })

  return true
}

/** One restart per (owner process, stale gateway, client) per Desktop process. An owner a restart cannot move
 *  (a service unit pinned to another checkout) is then attached as-is instead of being restarted
 *  on every dial. */
export function createStaleGatewayRestarter(
  restart: (ownerProfile: string, opts?: { force?: boolean }) => Promise<GatewayOwnerRestartResult | void>,
  log: (message: string) => void
): StaleGatewayRestart {
  // Concurrent dials (primary + a served profile) that see the same stale owner share ONE restart.
  // A dial after a successful restart that could not move the owner (a unit pinned to another
  // checkout) attaches as-is. A refused or failed restart is retried: attaching would pin Desktop
  // to a gateway whose package may already be gone (#168592).
  const restarts = new Map<string, { done: boolean; ok: boolean; broken: boolean; promise: Promise<GatewayOwnerRestartResult | void>; ready: Promise<void> }>()

  return async (endpoint, stale) => {
    const key = `${gatewayOwnerProfile(endpoint)}\n${stale.gateway}\n${stale.client}`.toLowerCase()
    const pending = restarts.get(key)

    if (pending && !pending.done) {
      await pending.ready

      return { done: pending.promise, broken: pending.broken }
    }

    if (pending?.ok) {
      log(`[gateway] owner still runs ${stale.gateway} (this Hermes is ${stale.client}) after a restart; attaching as-is`)

      return null
    }

    // Publish the in-flight entry before the install check so a concurrent ensure shares it.
    let release = () => {}
    const entry = {
      done: false,
      ok: false,
      broken: false,
      promise: Promise.resolve() as Promise<GatewayOwnerRestartResult | void>,
      ready: new Promise<void>(resolve => { release = resolve })
    }
    restarts.set(key, entry)

    try {
      entry.broken = await ownerInstallMissing(gatewayOwnerHome(endpoint))
      log(`[gateway] owner runs ${stale.gateway} but this Hermes is ${stale.client}; restarting it`)
      entry.promise = restart(gatewayOwnerProfile(endpoint), { force: entry.broken }).then(
        outcome => outcome,
        error => ({ code: 1, stdout: '', stderr: error instanceof Error ? error.message : String(error) })
      )
      void entry.promise.then(outcome => {
        entry.done = true
        entry.ok = !ownerRestartFailed(outcome)
      })

      return { done: entry.promise, broken: entry.broken }
    } catch (error) {
      restarts.delete(key)
      throw error
    } finally {
      release()
    }
  }
}

/** The single-line JSON `hermes gateway ensure --json` prints, or a diagnosis of why there is none.
 *
 * Every protocol outcome (ready/starting/incompatible/...) is JSON on stdout. Empty or
 * non-JSON stdout means the command never reached the protocol boundary: an older `hermes`
 * on PATH that has no `ensure` subcommand, a profile that does not exist, an interpreter
 * crash. A bare JSON.parse there surfaced as "Unexpected end of JSON input" with the real
 * reason discarded on stderr. */
export function parseGatewayEnsureOutput(result: { code: number; stdout: string; stderr?: string }): Record<string, any> {
  try {
    const payload = JSON.parse(result.stdout)

    if (payload && typeof payload === 'object' && !Array.isArray(payload)) {return payload}
  } catch { /* diagnosed below */ }

  const reason = String(result.stderr ?? '').trim().split(/\r?\n/).filter(Boolean).pop()

  throw new Error(`hermes gateway ensure produced no result (exit ${result.code})${reason ? `: ${reason}` : ''}. Update Hermes or check the profile, then retry.`)
}

/** `{ gateway, client }` commits when a ready owner provably runs other code than the ensure
 *  client (a gateway that outlived `hermes update` answers model calls 503 "Restart required");
 *  null when they match or either side cannot name its code. */
export function staleGatewayCode(payload: Record<string, any>): { gateway: string; client: string } | null {
  const gateway = payload?.endpoint?.code_sha
  const client = payload?.client_code_sha

  if (typeof gateway !== 'string' || !gateway || typeof client !== 'string' || !client) {return null}

  return gateway.toLowerCase() === client.toLowerCase() ? null : { gateway, client }
}

/** Loopback-only, bare-origin, session-authority endpoint or throw. */
function assertLocalGatewayEndpoint(endpoint: GatewayEndpoint): void {
  const origin = new URL(endpoint.api_origin)

  if (!['http:', 'https:'].includes(origin.protocol) || !['127.0.0.1', '[::1]'].includes(origin.hostname)
      || origin.username || origin.password || origin.pathname !== '/' || origin.search || origin.hash
      || !origin.port || endpoint.runtime_protocol !== 1 || !endpoint.instance_id || !endpoint.profile_id
      || !endpoint.capabilities.includes('session-authority-v1')) {
    throw new Error('Invalid local gateway endpoint')
  }
}

/** Poll interval while a requested stale-owner restart is in flight. */
export const STALE_RESTART_POLL_MS = 1000

/** `gateway ensure`'s drain_reason for a restart's after-turn wait (gateway/drain_control.py RESTART_WAIT_REASON). */
const RESTART_WAIT_REASON = 'restart_wait'

/** A restart's after-turn wait that still hands out its endpoint: attachable, like Python's `attachable()`. */
function isRestartWait(payload: Record<string, any>): boolean {
  return payload.state === 'draining' && payload.reason_code === RESTART_WAIT_REASON && Boolean(payload.endpoint)
}

/** Re-ensure while a stale-owner restart runs, without waiting for it to finish (#139041): the first
 *  answer that is no longer the stale owner wins — its restart wait (attach to answer a parked
 *  prompt), or a replacement. Once the restart client exits, whatever answers next is final. */
async function reensureDuringRestart(
  run: () => Promise<{ code: number; stdout: string; stderr?: string }>,
  done: Promise<void>,
  staleInstance: string
): Promise<{ result: { code: number; stdout: string; stderr?: string }; payload: Record<string, any> }> {
  let finished = false
  void done.then(() => { finished = true })

  for (;;) {
    const last = finished
    const result = await run()
    const payload = parseGatewayEnsureOutput(result)
    const restartWait = isRestartWait(payload)
    const replaced = payload.state === 'ready' && payload.endpoint?.instance_id !== staleInstance
    const refused = payload.reason_code === SAVED_STATE_REFUSED // another ensure only starts it again

    if (last || restartWait || replaced || refused) {return { result, payload }}
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([done, new Promise(resolve => { timer = setTimeout(resolve, STALE_RESTART_POLL_MS) })])
    clearTimeout(timer)
  }
}

/** After a forced restart of a broken owner, a still-ready owner on the old code is a boot error.
 *  A healthy stale owner is allowed to keep serving while its idle restart is pending. */
async function refuseFailedStaleRestart(
  done: Promise<GatewayOwnerRestartResult | void>,
  result: { code: number },
  payload: Record<string, any>
): Promise<void> {
  if (isRestartWait(payload)) {return}
  // A ready replacement (or any answer that is no longer the stale owner) must not wait for the
  // restart client: that wait can last GATEWAY_RESTART_CLIENT_TIMEOUT_MS, and on an older runtime
  // without `--detach` the timeout kill would take down the live replacement it just started.
  const stillStale = result.code === 0 && payload.state === 'ready' ? staleGatewayCode(payload) : null

  if (!stillStale) {return}
  const outcome = await done

  if (!ownerRestartFailed(outcome)) {return}
  const detail = gatewayRestartDiagnostic(outcome)

  throw new Error(`Gateway restart failed (exit ${outcome.code})${detail ? `: ${detail}` : ''}. Owner still runs ${stillStale.gateway} but this Hermes is ${stillStale.client}. The forced restart did not replace it.`)
}

/** A healthy stale owner may keep serving while an idle restart is pending. A failed schedule is
 *  retried on the next ensure; it is not a boot failure. A broken owner still refuses attach. */
async function refuseBrokenStaleRestart(
  done: Promise<GatewayOwnerRestartResult | void>,
  result: { code: number },
  payload: Record<string, any>,
  broken: boolean
): Promise<void> {
  if (!broken) {return}
  await refuseFailedStaleRestart(done, result, payload)
}

export function primaryGatewayLaunch(restartStale: StaleGatewayRestart, mode?: 'store-rollback') {
  const args = ['gateway', 'ensure', '--json']

  // A new owner may have won the race after the update marker was withdrawn. Neither
  // Python's protocol upgrade nor Desktop's code-version check should restart it.
  if (mode === 'store-rollback') {return { args: [...args, '--no-replace'], restartStale: undefined }}

  return { args, restartStale }
}

export async function ensureLocalGateway(
  run: () => Promise<{ code: number; stdout: string; stderr?: string }>,
  beforeEnsure?: () => Promise<void>,
  restartStale?: StaleGatewayRestart
) {
  await beforeEnsure?.()
  let result = await run()
  let payload = parseGatewayEnsureOutput(result)
  const stale = restartStale && result.code === 0 && payload.state === 'ready' ? staleGatewayCode(payload) : null

  // Attaching would pin a stale owner (503 "Restart required" forever): replace it once, then
  // take whatever answers the re-ensure. A healthy stale owner may keep serving while an idle
  // restart is pending. A failed forced restart of a broken owner is a boot failure (#168592, #171355).
  const restart = stale ? await restartStale!(payload.endpoint, stale) : null

  if (restart) {
    ({ result, payload } = await reensureDuringRestart(run, restart.done.then(() => undefined), payload.endpoint.instance_id))
    await refuseBrokenStaleRestart(restart.done, result, payload, restart.broken)
  }

  // A graceful restart's after-turn wait still owns its turns (#139041): attach to it so a turn parked
  // on approval/clarify can be answered; new input queues for the next owner, and the next dial after
  // the owner exits reaches its replacement.
  const restartWait = isRestartWait(payload)

  if (!restartWait && (result.code !== 0 || payload.state !== 'ready')) {
    // A refused replacement (another install's or a newer Hermes's gateway) names its remedy in
    // `detail`; a start that died carries its own output there. Either beats a pointer elsewhere.
    const detail = typeof payload.detail === 'string' && payload.detail.trim() ? ` ${payload.detail.trim().split(/\r?\n/)[0]}.` : ''
    const recovery = payload.reason_code === 'update_paused' ? 'restart' : 'status'

    throw Object.assign(
      new Error(`Gateway ${payload.state || 'inaccessible'} (${payload.reason_code || 'ensure_failed'}).${detail} Use hermes gateway ${recovery} for recovery.`),
      { reasonCode: payload.reason_code }
    )
  }

  return localGatewayConnection(payload.endpoint)
}

/** The connection descriptor of this machine's gateway at `endpoint`, which must pass `assertLocalGatewayEndpoint`. */
export function localGatewayConnection(endpoint: GatewayEndpoint) {
  assertLocalGatewayEndpoint(endpoint)

  return { baseUrl: endpoint.api_origin, wsUrl: `${endpoint.api_origin.replace(/^http/, 'ws')}/api/ws?native_dial=unminted`, mode: 'local', source: 'local', authMode: 'native', token: '', gatewayEndpoint: endpoint }
}

// The cached connection descriptor pins the gateway instance that answered the
// first `gateway ensure`. When that owner is gone (crash, `gateway stop`,
// update restart) every ticket mint against the stale control socket fails and
// the renderer's reconnect backoff would loop on the dead descriptor forever.
// Forget the cached descriptor exactly once and re-run the canonical ensure;
// a second failure is a real error and surfaces to the caller. A pointer mid-rewrite
// or left by an earlier owner, and a profile home moved since caching, may recover.
// Unsafe path permissions or types require repair, not another ensure of the same home.
const STALE_CONTROL_ERRORS = new Set(['Invalid gateway ticket response', 'Invalid gateway control pointer', 'Noncanonical gateway profile'])

// The live owner refusing a profile it does not serve (`gateway.standalone: true`, a parked profile)
// is an answer, not a stale owner: re-ensuring cannot make it serve that profile, and forgetting the
// shared descriptor on every refused request re-ensures it in a loop and fails the requests of every
// profile it does serve. gateway/runtime_bootstrap.py `TicketStore.mint`.
const TICKET_BINDING_REJECTED = 'PermissionError: bootstrap binding rejected'
// The same refusal as the runtime ticket client (Windows, a group-writable home) names it:
// hermes_cli/gateway_client.py `_session_ticket`.
const PYTHON_TICKET_BINDING_REJECTED = 'ticket_binding_rejected'

const unservedProfileError = (home: string) => new Error(`The gateway does not serve profile '${path.basename(home)}' (${home})`)

export function isStaleLocalGatewayError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return message.startsWith('Gateway ticket') || STALE_CONTROL_ERRORS.has(message)
}

export async function redialLocalGateway<TEndpoint, TResult>(deps: {
  ensure: () => Promise<TEndpoint>
  /** Retires `failed`, the descriptor whose owner is gone, and nothing else. */
  forget: (failed: TEndpoint) => Promise<void> | void
  use: (endpoint: TEndpoint) => Promise<TResult>
}): Promise<TResult> {
  const first = await deps.ensure()

  try {
    return await deps.use(first)
  } catch (error) {
    if (!isStaleLocalGatewayError(error)) {throw error}
    await deps.forget(first)

    return deps.use(await deps.ensure())
  }
}

/** A fresh one-use local dial: mint `purpose` for the routed profile's home and hand it to
 *  `prepare`, re-ensuring once when the cached owner is gone (`redialLocalGateway`). */
export function localGatewayDial<T extends { baseUrl: string; gatewayEndpoint?: GatewayEndpoint }>(opts: {
  ensure: () => Promise<T>
  forget: (failed: T) => Promise<void> | void
  launchHome: string
  mint?: typeof mintLocalGatewayTicket
  prepare: (baseUrl: string, ticket: string) => string
  profile: string
  purpose?: 'interactive' | 'native-http'
}): Promise<string> {
  const { mint = mintLocalGatewayTicket, purpose = 'interactive' } = opts

  return redialLocalGateway({
    ensure: opts.ensure,
    forget: opts.forget,
    // A shared-primary descriptor answers for a sibling profile too: the ticket must name
    // THAT profile's home or its sessions are another owner's.
    use: async current => {
      // Callers check the first descriptor; a re-ensure may still answer without one.
      if (!current.gatewayEndpoint) {throw new Error('Local gateway connection has no gateway endpoint')}

      // Another host's gateway mints over its own ticket command; the socket ticket is host-scoped.
      if (isRemoteGatewayDescriptor(current)) {
        const profile = purpose === 'interactive' ? null : remoteTicketProfile(opts.profile)

        return opts.prepare(current.baseUrl, await remoteTicketsOf(current as RemoteGatewayDescriptor).mint(purpose, profile))
      }

      return opts.prepare(current.baseUrl, await mint(await routedTicketEndpoint(current.gatewayEndpoint, opts.profile, opts.launchHome), purpose))
    }
  })
}

function dialOf(url: string): { nonce: string; origin: string; pathname: string } | null {
  try {
    const parsed = new URL(url)
    const nonce = parsed.searchParams.get('native_dial')

    return nonce ? { nonce, origin: parsed.origin, pathname: parsed.pathname } : null
  } catch {
    return null
  }
}

// Voice sockets dial their own fresh `/api/ws` reservation on a sibling path (sibling-ws-url.ts).
const VOICE_DIAL_PATHS = new Set(['/api/audio/speak-stream', '/api/audio/transcribe-stream'])

// A one-use ticket crosses private IPC, then leaves the URL before dialing.
// Public descriptors and persisted connection state never contain credentials.
// A plugin socket's native-http grant never enters a URL at all: main attaches
// it as the header its REST twin sends, to that one dial only.
export function createLocalGatewayDials() {
  const pending = new Map<string, { ticket: string; webContentsId: number; expires: number; origin: string; pathname: string; header: boolean }>()

  const reserve = (url: URL, ticket: string, webContentsId: number, header: boolean) => {
    for (const [key, value] of pending) {if (value.expires <= Date.now()) {pending.delete(key)}}

    if (pending.size >= 100) {throw new Error('Too many pending gateway dials')}
    // Keyed by the one-use nonce, not the full URL: a loopback proxy the app dials
    // through (tests, tunnels) rewrites host:port but carries the query through.
    // A header grant is the exception: main attaches it, so it is bound to its origin.
    const nonce = crypto.randomUUID()
    url.searchParams.set('native_dial', nonce)
    pending.set(nonce, { ticket, webContentsId, expires: Date.now() + 25_000, origin: url.origin, pathname: url.pathname, header })

    return url.toString()
  }

  return {
    prepare(origin: string, ticket: string, webContentsId: number) {
      return `${reserve(new URL(`${origin.replace(/^http/, 'ws')}/api/ws`), ticket, webContentsId, false)}&ticket=${encodeURIComponent(ticket)}`
    },
    /** `path`: an `/api/plugins/<id>/...` path (query allowed) the caller already validated. */
    preparePlugin(origin: string, path: string, ticket: string, webContentsId: number) {
      return reserve(new URL(path, origin.replace(/^http/, 'ws')), ticket, webContentsId, true)
    },
    headers(details: { url: string; webContentsId?: number; resourceType: string; requestHeaders?: Record<string, string> }) {
      const dial = dialOf(details.url)
      const grant = dial ? pending.get(dial.nonce) : undefined

      const voice = grant && !grant.header && grant.pathname === '/api/ws' && dial && VOICE_DIAL_PATHS.has(dial.pathname)

      if (!dial || !grant || (grant.pathname !== dial.pathname && !voice) || grant.webContentsId !== details.webContentsId
          || details.resourceType !== 'webSocket' || (grant.header && grant.origin !== dial.origin)) {return null}

      pending.delete(dial.nonce)

      if (grant.expires <= Date.now()) {return null}
      const headers = { ...details.requestHeaders }

      for (const key of Object.keys(headers)) {
        if (['origin', 'x-hermes-gateway-ticket'].includes(key.toLowerCase())) {delete headers[key]}
      }

      return grant.header ? { ...headers, 'X-Hermes-Gateway-Ticket': grant.ticket } : headers
    }
  }
}

// A profile home keeps the operator's mode (Python `home_mode_unsafe`: HERMES_HOME_MODE 0750/0701,
// a 0755 home): read/search bits grant nothing against the 0600 socket; only write by another user
// could swap it. Group-write is safe only for a proven-private group without an ACL, which Node
// cannot establish (no xattrs/NSS): a group-writable home returns true so the caller hands the
// ticket to the Python bridge, which applies that exact policy. The socket, pointer and fallback
// directory stay owner-only.
export async function privateNode(file: string, kind: 'directory' | 'socket' | 'file' | 'home'): Promise<boolean> {
  const node = await fs.lstat(file)
  const valid = { directory: node.isDirectory(), home: node.isDirectory(), socket: node.isSocket(), file: node.isFile() }[kind]
  const uid = process.getuid?.()
  const quoted = shellQuote(file)

  // Not stale (a re-ensure of the same home would hit the same refusal): name the repair.
  if (!valid) {
    const found = node.isSymbolicLink() ? 'a symlink' : node.isDirectory() ? 'a directory' : node.isFile() ? 'a regular file' : node.isSocket() ? 'a socket' : 'another file type'

    // The socket, pointer and fallback directory are the gateway's to recreate; a home is not.
    throw new Error(kind === 'home'
      ? `Unsafe gateway control path: profile home ${quoted} is ${found}, not a directory: move it aside and recreate the profile`
      : `Unsafe gateway control path: ${quoted} should be a ${kind} but is ${found}: remove it, then run hermes gateway restart`)
  }

  if (node.uid !== uid) {
    throw new Error(`Unsafe gateway control path: ${quoted} is owned by uid ${node.uid}, not this user (uid ${uid}): run sudo chown ${uid} ${quoted}`)
  }

  if (kind === 'home' && node.mode & 0o002) {
    throw new Error(`Unsafe gateway control path: profile home ${quoted} is writable by other users (mode ${(node.mode & 0o777).toString(8)}): run chmod o-w ${quoted}`)
  }

  if (kind !== 'home' && node.mode & 0o077) {
    throw new Error(`Unsafe gateway control path: ${quoted} is accessible to other users (mode ${(node.mode & 0o777).toString(8)}): run chmod go-rwx ${quoted}`)
  }

  return kind === 'home' && Boolean(node.mode & 0o020)
}

function shellQuote(file: string): string {
  return `'${file.replace(/'/g, `'\\''`)}'`
}

/** The batched sidebar names its owner in `recents_profile`. A named profile route carries its
 *  owner in the first path segment (method-aware: `PATCH /api/profiles/active` renames the profile
 *  named `active`); all other profile-scoped routes use `profile`. */
function scopedProfileOf(url: URL, method?: string): null | string {
  const collection = profileCollectionRoute(url.pathname, method)

  if (collection === 'sessions/sidebar') {
    return url.searchParams.get('recents_profile')
  }

  const segment = profileRouteSuffix(url.pathname).split('/', 1)[0]

  if (segment && !collection) {
    try {
      return decodeURIComponent(segment)
    } catch {
      return null
    }
  }

  return url.searchParams.get('profile')
}

/** The endpoint a `?profile=<name>` request is scoped to on a shared host descriptor: the same
 *  daemon, ticket minted for the sibling profile's home (`profiles/<name>` under the launch root).
 *  The gateway refuses a ticket whose profile it does not serve, so a bad name fails closed. */
export function routedGatewayEndpoint(endpoint: GatewayEndpoint, urlOrProfile: string, _launchHome: string, method?: string): GatewayEndpoint {
  assertLocalGatewayAction(endpoint, 'local profile routing')
  const profile = (/^[a-z]+:\/\//.test(urlOrProfile) ? scopedProfileOf(new URL(urlOrProfile), method) : urlOrProfile)?.trim()

  if (!profile || profile === 'current') {return endpoint}
  const own = path.basename(endpoint.profile_id)
  const ownName = path.basename(path.dirname(endpoint.profile_id)) === 'profiles' ? own : 'default'

  if (profile === ownName) {return endpoint}

  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(profile)) {throw new Error('Invalid profile route')}
  // The root home is the endpoint's own profile_id (Python resolved it); the raw launch HERMES_HOME
  // may be a symlink, and a ticket for an unresolved sibling home fails 'Noncanonical' (B2-17).
  const root = path.basename(path.dirname(endpoint.profile_id)) === 'profiles' ? path.dirname(path.dirname(endpoint.profile_id)) : endpoint.profile_id
  const home = profile === 'default' ? root : path.join(root, 'profiles', profile)

  return { ...endpoint, profile_id: home, control_home: endpoint.control_home || endpoint.profile_id }
}

/** `routedGatewayEndpoint` bound to the home the gateway reserved for the routed profile. It serves
 *  `profiles/<name>` at that directory's resolved home, so a symlinked or junction-linked named
 *  profile mints for its target; the gateway still refuses a home it does not serve. */
export async function routedTicketEndpoint(endpoint: GatewayEndpoint, urlOrProfile: string, launchHome: string, method?: string): Promise<GatewayEndpoint> {
  assertLocalGatewayAction(endpoint, 'local profile resolution')
  const routed = routedGatewayEndpoint(endpoint, urlOrProfile, launchHome, method)

  // The endpoint's own home and the root it was routed from are advertised: they keep their checks.
  if (routed.profile_id === endpoint.profile_id || routed.profile_id === routed.control_home) {return routed}

  const home = await reservedHome(routed.profile_id).catch(error => {
    // Not stale: re-ensuring the shared connection cannot bring a deleted profile back.
    if (isMissingNodeError(error)) {throw new Error(`Profile '${path.basename(routed.profile_id)}' does not exist: no directory at ${routed.profile_id}`)}
    throw error
  })

  return { ...routed, profile_id: home }
}

/** Every purpose a Desktop mints a gateway ticket for (gateway/runtime_bootstrap.py). A host
 *  reached over SSH must offer all of them (ssh-gateway-attach.ts REQUIRED_TICKET_PURPOSES). */
export const GATEWAY_TICKET_PURPOSES = ['interactive', 'native-http', 'native-profile-create', 'native-profile-registry'] as const

export type GatewayTicketPurpose = (typeof GATEWAY_TICKET_PURPOSES)[number]

/** The native grant a REST request needs. Creating a profile and renaming/deleting the one a path
 *  names are registry operations with grants of their own; every other route is `native-http`. */
export function nativeGrantPurpose(url: string, method = 'GET'): GatewayTicketPurpose {
  const verb = method.toUpperCase()
  const pathname = new URL(url).pathname.replace(/\/+$/, '')

  if (verb === 'POST' && pathname === '/api/profiles') {return 'native-profile-create'}
  const suffix = profileRouteSuffix(pathname)

  // Method-aware: PATCH/DELETE of `/api/profiles/active|import|sessions` is the profile of that name.
  if ((verb === 'PATCH' || verb === 'DELETE') && suffix && !suffix.includes('/') && !profileCollectionRoute(pathname, verb)) {
    return 'native-profile-registry'
  }

  return 'native-http'
}

/** What a native grant is minted for: the URL's own profile selector or, when it names none, a
 *  JSON body's `profile`. The gateway checks both against the grant, and a session write such as
 *  `PATCH /api/sessions/<id>` names its owner in the body alone. */
export function nativeGrantRoute(url: string, body?: unknown, method?: string): string {
  if (scopedProfileOf(new URL(url), method)?.trim()) {return url}
  const profile = body && typeof body === 'object' && !Array.isArray(body) ? (body as { profile?: unknown }).profile : undefined

  return typeof profile === 'string' && profile.trim() ? profile : url
}

/** Mints the tickets of a gateway another host runs, over that host's `hermes gateway tickets
 *  --serve` (ssh-gateway-attach.ts). `profile` is a profile NAME on that host; null: its own. */
export interface RemoteGatewayTickets {
  mint(purpose: GatewayTicketPurpose, profile?: null | string): Promise<string>
}

// Descriptors cross IPC to the renderer and are copied with spreads in main, so they carry only
// data. The minter of the tunnel at `baseUrl` to gateway instance `instance_id` lives here, set
// while that SSH connection is attached and cleared when it detaches.
const remoteGatewayTickets = new Map<string, RemoteGatewayTickets>()

function remoteTicketsKey(baseUrl: string, endpoint: GatewayEndpoint): string {
  return `${new URL(baseUrl).origin}\n${endpoint.instance_id}`
}

export function registerRemoteGatewayTickets(baseUrl: string, endpoint: GatewayEndpoint, tickets: RemoteGatewayTickets): () => void {
  assertRemoteGatewayEndpoint(endpoint)
  const key = remoteTicketsKey(baseUrl, endpoint)
  remoteGatewayTickets.set(key, tickets)

  return () => {
    if (remoteGatewayTickets.get(key) === tickets) {remoteGatewayTickets.delete(key)}
  }
}

function assertRemoteGatewayEndpoint(endpoint: GatewayEndpoint): void {
  if (endpoint?.transport !== 'ssh') {throw new Error('Not a remote gateway endpoint')}
}

/** A descriptor whose gateway is another host's, reached through a tunnel at `baseUrl`. */
export interface RemoteGatewayDescriptor {
  baseUrl: string
  gatewayEndpoint: GatewayEndpoint
}

export function isRemoteGatewayDescriptor(descriptor: unknown): boolean {
  const candidate = descriptor as Partial<RemoteGatewayDescriptor> | null | undefined

  return Boolean(candidate?.gatewayEndpoint?.transport === 'ssh' && typeof candidate.baseUrl === 'string')
}

/** The attached minter for `descriptor`; a detached one reads as a gone owner, so a redial attaches again. */
function remoteTicketsOf(descriptor: RemoteGatewayDescriptor): RemoteGatewayTickets {
  const tickets = remoteGatewayTickets.get(remoteTicketsKey(descriptor.baseUrl, descriptor.gatewayEndpoint))

  if (!tickets) {throw new Error('Gateway ticket channel is closed')}

  return tickets
}

/** The profile a remote ticket names for `urlOrProfile`: null for no selector (the endpoint's own),
 *  else the name, which the host's `tickets --serve` resolves (its own name included: a linked or
 *  custom-root home does not carry its name in its path) and the gateway checks. */
export function remoteTicketProfile(urlOrProfile: string, method?: string): null | string {
  const profile = (/^[a-z]+:\/\//.test(urlOrProfile) ? scopedProfileOf(new URL(urlOrProfile), method) : urlOrProfile)?.trim()

  if (!profile || profile === 'current') {return null}

  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(profile)) {throw new Error('Invalid profile route')}

  return profile
}

/** A remote gateway's REST grant: the URL must be the tunnel's, the ticket comes from the host. */
export async function remoteGatewayHttpHeaders(descriptor: RemoteGatewayDescriptor, url: string, method = 'GET', body?: unknown) {
  if (new URL(url).origin !== new URL(descriptor.baseUrl).origin) {
    throw new Error('Native gateway HTTP origin mismatch')
  }

  const purpose = nativeGrantPurpose(url, method)

  return { 'X-Hermes-Gateway-Ticket': await remoteTicketsOf(descriptor).mint(purpose, remoteTicketProfile(nativeGrantRoute(url, body, method), method)) }
}

export async function nativeGatewayHttpHeaders(descriptor: { gatewayEndpoint: GatewayEndpoint; baseUrl: string }, url: string, launchHome = descriptor.gatewayEndpoint.profile_id, method = 'GET', body?: unknown) {
  if (isRemoteGatewayDescriptor(descriptor)) {
    return remoteGatewayHttpHeaders(descriptor as RemoteGatewayDescriptor, url, method, body)
  }

  assertLocalGatewayAction(descriptor.gatewayEndpoint, 'local native HTTP headers')

  if (new URL(url).origin !== descriptor.gatewayEndpoint.api_origin || descriptor.baseUrl !== descriptor.gatewayEndpoint.api_origin) {
    throw new Error('Native gateway HTTP origin mismatch')
  }

  const purpose = nativeGrantPurpose(url, method)

  return { 'X-Hermes-Gateway-Ticket': await mintLocalGatewayTicket(await routedTicketEndpoint(descriptor.gatewayEndpoint, nativeGrantRoute(url, body, method), launchHome, method), purpose) }
}

// The installed runtime's own ticket client: every Windows mint (SID-validated pipe), and a POSIX
// home whose group-write only Python can prove private.
let pythonTicketClient: ((endpoint: GatewayEndpoint, purpose: GatewayTicketPurpose) => Promise<string>) | undefined

export function configurePythonGatewayTicketClient(client: NonNullable<typeof pythonTicketClient>) {
  pythonTicketClient = client
}

/** A Python-minted ticket, with the owner's refusal of an unserved profile named as the socket path names it. */
async function mintThroughPython(client: NonNullable<typeof pythonTicketClient>, endpoint: GatewayEndpoint, purpose: GatewayTicketPurpose) {
  try {
    return await client(endpoint, purpose)
  } catch (error) {
    if ((error as { reason?: string })?.reason === PYTHON_TICKET_BINDING_REJECTED) {throw unservedProfileError(endpoint.profile_id)}
    throw error
  }
}

async function mintGroupWritableHome(endpoint: GatewayEndpoint, purpose: GatewayTicketPurpose, homes: string[]) {
  if (!pythonTicketClient) {throw new Error(`Unsafe gateway control path: profile home is group-writable and this Desktop cannot verify the group is private: run chmod g-w ${homes.map(shellQuote).join(' ')}`)}

  try {
    return await mintThroughPython(pythonTicketClient, endpoint, purpose)
  } catch (error) {
    if ((error as { reason?: string })?.reason !== 'unsafe_control_permissions') {throw error}
    const quoted = homes.map(shellQuote).join(' ')

    throw new Error(`Profile home is writable by a group other accounts share: run chmod g-w ${quoted}`)
  }
}

function isMissingNodeError(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException)?.code

  return code === 'ENOENT' || code === 'ENOTDIR'
}

/** Python's `posixpath.realpath`: each ordinary component keeps the spelling it was given, and a
 *  symlink is replaced by its target text, joined onto the prefix resolved so far (an absolute
 *  target restarts from `/`). Unlike Python it throws for a missing component instead of keeping it. */
async function posixRealpath(dir: string): Promise<string> {
  const rest = dir.split('/').reverse()
  let resolved = dir.startsWith('/') ? '/' : process.cwd()
  let links = 0

  while (rest.length) {
    const name = rest.pop()

    if (!name || name === '.') {continue}

    if (name === '..') {
      resolved = resolved.slice(0, resolved.lastIndexOf('/')) || '/'

      continue
    }

    const next = resolved === '/' ? `/${name}` : `${resolved}/${name}`

    if (!(await fs.lstat(next)).isSymbolicLink()) {
      resolved = next

      continue
    }

    if (++links > 40) {throw Object.assign(new Error(`Too many levels of symbolic links: ${dir}`), { code: 'ELOOP' })}
    const target = await fs.readlink(next)

    if (target.startsWith('/')) {resolved = '/'}
    rest.push(...target.split('/').reverse())
  }

  return resolved
}

/** The home the gateway reserves for `dir`: its `Path.resolve()`. On POSIX that keeps the given
 *  spelling of every ordinary component, where macOS realpath(3) answers a case-insensitive volume
 *  in its stored letter case (#138754). Windows mints through the runtime bridge, whose
 *  `Path.resolve()` is the final on-disk path, as Node's realpath is. */
export async function reservedHome(dir: string): Promise<string> {
  return process.platform === 'win32' ? fs.realpath(dir) : posixRealpath(dir)
}

export async function resolveControlSocket(home: string): Promise<string> {
  const socketPath = path.join(home, 'gateway.sock')

  try { await privateNode(socketPath, 'socket') } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {throw error}
    const pointer = path.join(home, 'gateway.sock.path')
    await privateNode(pointer, 'file')
    const target = (await fs.readFile(pointer, 'utf8')).trim()
    const hash = crypto.createHash('sha256').update(home).digest('hex').slice(0, 16)

    if (!path.isAbsolute(target) || path.basename(path.dirname(target)) !== `hermes-gw-${hash}` || path.basename(target) !== 'control.sock') {throw new Error('Invalid gateway control pointer')}
    await privateNode(path.dirname(target), 'directory')
    await privateNode(target, 'socket')

    return target
  }

  return socketPath
}

/** The Desktop's interactive socket is the one shared-primary route: its renderer selects every
 *  served sibling with a `profile` param, so it asks for a host-scoped grant explicitly. Every
 *  other ticket (and every other client's) stays bound to the one profile it names. */
export function ticketScope(purpose: GatewayTicketPurpose): { scope?: 'host' } {
  return purpose === 'interactive' ? { scope: 'host' } : {}
}

export async function mintLocalGatewayTicket(endpoint: GatewayEndpoint, purpose: GatewayTicketPurpose = 'interactive'): Promise<string> {
  assertLocalGatewayAction(endpoint, 'a local control-socket ticket')

  if (process.platform === 'win32') {
    if (!pythonTicketClient) {throw new Error('Gateway ticket client is not configured')}

    return mintThroughPython(pythonTicketClient, endpoint, purpose)
  }

  const home = endpoint.profile_id
  // A served secondary has no socket of its own: the default multiplexer's control socket
  // mints its tickets (bound to the secondary's profile_id). Same rule as
  // hermes_cli.gateway_runtime.control_home_for.
  const controlHome = endpoint.control_home || home

  const groupWritable: string[] = []

  for (const dir of new Set([home, controlHome])) {
    // Identity, not spelling: an advertised home is refused only when it leads somewhere else.
    if (await reservedHome(dir) !== dir) {throw new Error('Noncanonical gateway profile')}

    if (await privateNode(dir, 'home')) {groupWritable.push(dir)}
  }

  if (groupWritable.length) {return mintGroupWritableHome(endpoint, purpose, groupWritable)}

  let socketPath: string

  try { socketPath = await resolveControlSocket(controlHome) } catch (error) {
    // `gateway stop` unlinks both the socket and its pointer: the owner is gone,
    // which the redial must treat as stale rather than as a raw filesystem error.
    if (isMissingNodeError(error)) {throw new Error('Gateway ticket control socket missing')}
    throw error
  }

  return new Promise((resolve, reject) => {
    const socket = net.createConnection(socketPath)
    let buffer = ''
    const deadline = setTimeout(() => socket.destroy(new Error('Gateway ticket deadline')), 5000)
    socket.on('error', () => reject(new Error('Gateway ticket bootstrap failed')))
    socket.on('close', () => { clearTimeout(deadline); reject(new Error('Gateway ticket connection closed')) })
    socket.on('connect', () => socket.write(JSON.stringify({ protocol: 1, id: 1, verb: 'session-ticket', params: { profile_id: home, instance_id: endpoint.instance_id, purpose, ...ticketScope(purpose) } }) + '\n'))
    socket.on('data', chunk => {
      buffer += chunk.toString()

      if (buffer.length > 65536) {return socket.destroy(new Error('Oversized gateway ticket response'))}

      if (!buffer.includes('\n')) {return}

      try {
        const reply = JSON.parse(buffer.split('\n')[0])
        const grant = reply.result

        if (reply.ok === false && reply.error === TICKET_BINDING_REJECTED) {
          reject(unservedProfileError(home))
        } else if (!reply.ok || reply.protocol !== 1 || reply.id !== 1 || grant?.instance_id !== endpoint.instance_id || grant?.profile_id !== home || typeof grant?.ticket !== 'string') {
          throw new Error('Invalid gateway ticket')
        } else {
          resolve(grant.ticket)
        }
      } catch { reject(new Error('Invalid gateway ticket response')) }

      socket.destroy()
    })
  })
}
