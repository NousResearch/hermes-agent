/**
 * Attach a launch to the gateway that is already running, by asking its control socket.
 *
 * The gateway outlives the app, so most launches find it up. `hermes gateway ensure` reaches the
 * same verdict through two Python starts (the default-plugins preflight, then the client); the
 * public `resolve-profile` verb answers it in one round trip
 * (`apps/docs/content/en/developer-guide/gateway-internals.md`, "Local control socket").
 *
 * Only a verdict that leaves `ensure` nothing to do is taken: a ready, full gateway of this profile
 * home, running the commit this Hermes is installed at, with no update in progress. Every other
 * answer, and every failed check, is null: the caller runs `ensure`, which starts, replaces, waits
 * and words the errors.
 */

import { execFile } from 'node:child_process'
import { existsSync } from 'node:fs'
import fs from 'node:fs/promises'
import net from 'node:net'
import path from 'node:path'
import { promisify } from 'node:util'

import { type GatewayEndpoint, localGatewayConnection, privateNode, reservedHome, resolveControlSocket } from './local-gateway'

/** A gateway too busy to answer in this long is `ensure`'s to wait for. */
export const ATTACH_DEADLINE_MS = 1_000
const MAX_REPLY_CHARS = 512 * 1024
const PROFILE_NAME = /^[a-z0-9][a-z0-9_-]{0,63}$/

export interface RunningGatewayQuery {
  hermesHome: string
  /** The profile `--profile` names; null follows the saved `active_profile`, as the CLI does. */
  profile: null | string
  /** The install root of the backend this app would start. */
  installRoot: null | string | undefined
  git: () => null | string
}

/** The home `hermes [--profile P]` runs, or null when only the CLI can say. */
async function profileHome(hermesHome: string, profile: null | string): Promise<null | string> {
  if (path.basename(path.dirname(hermesHome)) === 'profiles') {return null}
  const name = profile || (await fs.readFile(path.join(hermesHome, 'active_profile'), 'utf8').catch(() => '')).trim() || 'default'

  if (!PROFILE_NAME.test(name)) {return null}

  return reservedHome(name === 'default' ? hermesHome : path.join(hermesHome, 'profiles', name))
}

/** A plugin runs some profile outside this host. Python alone matches such a marker to a linked home. */
async function anyProfileRunsElsewhere(hermesHome: string): Promise<boolean> {
  return (await fs.readdir(path.join(hermesHome, 'profiles_run_elsewhere')).catch(() => [])).length > 0
}

/** The commit installed at `root`, as `hermes_cli.version_info.installed_commit_sha` names it: the
 *  build stamp's, or the live HEAD of a git checkout. */
export async function installedCommit(root: string, git: () => null | string): Promise<null | string> {
  const stamp = await fs.readFile(path.join(root, 'install-stamp.json'), 'utf8').then(JSON.parse).catch(() => null)
  const checkout = existsSync(path.join(root, '.git'))

  if (typeof stamp?.commit === 'string' && /[^0]/.test(stamp.commit) && !(stamp.source === 'git' && checkout)) {return stamp.commit}
  const binary = checkout ? git() : null

  return binary && (await promisify(execFile)(binary, ['-C', root, 'rev-parse', 'HEAD'], { timeout: ATTACH_DEADLINE_MS })).stdout.trim()
}

async function hasControlSocketEntry(dir: string): Promise<boolean> {
  for (const name of ['gateway.sock', 'gateway.sock.path']) {
    try {
      await fs.lstat(path.join(dir, name))

      return true
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {throw error}
    }
  }

  return false
}

async function isOwnerOnlyDir(dir: string): Promise<boolean> {
  const node = await fs.lstat(dir)

  return node.isDirectory() && node.uid === process.getuid?.() && (node.mode & 0o077) === 0
}

/** The control socket that answers for `home`: its own, or that of the default agent whose gateway serves it. */
async function controlSocketFor(home: string, rootHome: string): Promise<string> {
  const profilesDir = path.dirname(home)
  const root = path.basename(profilesDir) === 'profiles' && path.dirname(profilesDir) === rootHome ? rootHome : null

  for (const candidate of root ? [home, root] : [home]) {
    if (await privateNode(candidate, 'home')) {
      // Never trust a socket inside a group-writable folder, and never skip past a standalone
      // profile's own socket. Only when a non-default profile is group-writable (e.g. umask 0002)
      // inside a strict 0700 Hermes root and holds no socket/pointer may we fall through to root.
      if (candidate !== home || !root || await hasControlSocketEntry(home) || !await isOwnerOnlyDir(root)) {
        break
      }

      await privateNode(profilesDir, 'home')

      continue
    }

    try {
      return await resolveControlSocket(candidate)
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') {throw error}
    }
  }

  throw new Error('no gateway control socket')
}

async function resolveProfile(socketPath: string, home: string): Promise<Record<string, any>> {
  const socket = net.createConnection({ path: socketPath, signal: AbortSignal.timeout(ATTACH_DEADLINE_MS) } as net.NetConnectOpts)
  let reply = ''
  socket.setEncoding('utf8')
  socket.write(`${JSON.stringify({ protocol: 1, id: 1, verb: 'resolve-profile', params: { home } })}\n`)

  for await (const chunk of socket) {
    reply += chunk

    if (reply.includes('\n') || reply.length > MAX_REPLY_CHARS) {break}
  }

  const { ok, protocol, id, result, error } = JSON.parse(reply.split('\n')[0])

  if (!ok || protocol !== 1 || id !== 1 || result?.resolve_protocol !== 1) {throw new Error(String(error || 'invalid resolve-profile reply'))}

  return result
}

/** Why `verdict` still needs `ensure`, or null when attaching to it is all `ensure` would do. */
function attachRefusal(verdict: Record<string, any>, home: string, commit: null | string): null | string {
  const { endpoint } = verdict

  if (verdict.state !== 'ready' || !verdict.attachable || !endpoint) {return `gateway ${verdict.state} (${verdict.reason_code})`}

  if (verdict.update_fenced) {return 'an update is in progress'}

  if (endpoint.sessions_only) {return 'the running gateway serves sessions only'}

  if (endpoint.profile_id !== home) {return 'the gateway names another profile home'}

  if (!commit || endpoint.code_sha !== commit || verdict.install_code_sha !== commit) {return 'the running gateway is not known to run this Hermes'}

  return null
}

/** The connection of the gateway already running for `query`'s profile (`onAttach` runs first), or null when
 *  `hermes gateway ensure` must decide. */
export async function attachRunningLocalGateway(query: RunningGatewayQuery, log: (message: string) => void, onAttach?: () => void) {
  // Node cannot verify whose Windows pipe answers.
  if (process.platform === 'win32' || !query.installRoot) {return null}

  try {
    const [home, rootHome] = await Promise.all([
      profileHome(query.hermesHome, query.profile),
      reservedHome(query.hermesHome)
    ])

    if (!home || await anyProfileRunsElsewhere(query.hermesHome)) {return null}

    const [verdict, commit] = await Promise.all([
      controlSocketFor(home, rootHome).then(socketPath => resolveProfile(socketPath, home)),
      installedCommit(query.installRoot, query.git)
    ])

    const refusal = attachRefusal(verdict, home, commit)

    if (refusal) {throw new Error(refusal)}
    const { ws_url: _url, ws_protocol: _protocol, ticket_protocol_prefix: _prefix, ...endpoint } = verdict.endpoint

    const connection = localGatewayConnection(endpoint as GatewayEndpoint)
    onAttach?.()

    return connection
  } catch (error) {
    log(`[gateway] not attaching directly: ${error instanceof Error ? error.message : String(error)}`)

    return null
  }
}
