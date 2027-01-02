import type { ConnectionState } from '@hermes/shared'
import { atom } from 'nanostores'

/** What this window's own sockets to a saved connection say about it right now. */
export type ConnectionSocketState = 'closed' | 'connecting' | 'open'

interface SocketReport {
  connectionId: string
  state: ConnectionSocketState
}

/** Connection ids are label slugs (`constructor`, `tostring`), so the record has no prototype:
 *  every id reads and writes its own entry. */
function socketRecord(): Record<string, ConnectionSocketState> {
  return Object.create(null) as Record<string, ConnectionSocketState>
}

/**
 * Per saved connection, the live state of the pooled (secondary) sockets this window holds to it,
 * as the sockets themselves report it: open while any of them is open, connecting while one dials,
 * closed once they all dropped. The fleet roster is asked only on demand, so between two asks it
 * keeps saying a gateway that has since stopped is reachable; a socket that dropped is the newer
 * word (machine-status.ts reads it before the roster).
 *
 * A connection whose sockets were all torn down keeps its last settled state until the roster
 * answers again (`noteRosterAnswered`), so pruning an idle socket to a stopped gateway does not
 * hand the machine back to the roster's older "reachable".
 */
export const $connectionSockets = atom<Readonly<Record<string, ConnectionSocketState>>>(socketRecord())

/** Connections with a pooled socket open NOW. `$connectionSockets` also keeps the last state of a
 *  torn-down socket, which does not say the machine still answers. */
export const $openConnectionSockets = atom<ReadonlySet<string>>(new Set<string>())

// Keyed by the socket's own gateway object, never its scope: a redial replaces a scope's entry, and
// tearing the old one down must not erase the new one's report.
const live = new Map<object, SocketReport>()
const settled = new Map<string, { at: number; state: ConnectionSocketState }>()

const SOCKET_STATE: Partial<Record<ConnectionState, ConnectionSocketState>> = {
  closed: 'closed',
  connecting: 'connecting',
  error: 'closed',
  open: 'open'
}

const RANK: Record<ConnectionSocketState, number> = { closed: 0, connecting: 1, open: 2 }

function publish(): void {
  const next = socketRecord()

  for (const { connectionId, state } of live.values()) {
    const seen = next[connectionId]

    if (!seen || RANK[state] > RANK[seen]) {
      next[connectionId] = state
    }
  }

  // A pending dial takes precedence over a retired socket, even when that socket was open.
  for (const [connectionId, { state }] of settled) {
    next[connectionId] ??= state
  }

  const current = $connectionSockets.get()
  const keys = Object.keys(next)

  if (keys.length !== Object.keys(current).length || keys.some(key => current[key] !== next[key])) {
    $connectionSockets.set(next)
  }

  // Set apart from the record above: retiring an open socket leaves that record unchanged.
  const open = [...live.values()].filter(entry => entry.state === 'open').map(entry => entry.connectionId)
  const before = $openConnectionSockets.get()
  const opened = new Set(open)

  if (opened.size !== before.size || open.some(connectionId => !before.has(connectionId))) {
    $openConnectionSockets.set(opened)
  }
}

/** Pooled socket *socket* (serving saved connection *connectionId*) moved to *state*. */
export function reportConnectionSocket(socket: object, connectionId: null | string, state: ConnectionState): void {
  const mapped = SOCKET_STATE[state]

  if (!connectionId || !mapped) {
    return
  }

  live.set(socket, { connectionId, state: mapped })

  // A cancelled dial tells us nothing new. Keep the last result until the dial settles or the roster answers.
  if (mapped !== 'connecting') {
    settled.delete(connectionId)
  }

  publish()
}

/** Pooled socket *socket* was torn down. Its connection's last settled state stands until the
 *  roster answers again; cancelling a pending dial leaves the previous result intact. */
export function retireConnectionSocket(socket: object): void {
  const entry = live.get(socket)

  if (!entry) {
    return
  }

  live.delete(socket)

  const rest = [...live.values()].some(other => other.connectionId === entry.connectionId)

  if (!rest && entry.state !== 'connecting') {
    settled.set(entry.connectionId, { at: Date.now(), state: entry.state })
  }

  publish()
}

/** A fleet roster asked at *askedAt* (epoch ms) answered with *sources*: it is the newer word on
 *  each connection it actually checked whose sockets settled before that ask. A source it deferred
 *  (`connect-on-demand`: an SSH box, This device behind a remote primary) was not asked, so that
 *  connection keeps what its own socket last said. */
export function noteRosterAnswered(
  askedAt: number,
  sources: readonly { connectionId: null | string; error?: string }[]
): void {
  let cleared = false

  for (const { connectionId, error } of sources) {
    const id = connectionId || 'local'
    const record = settled.get(id)

    if (record && record.at <= askedAt && error !== 'connect-on-demand') {
      settled.delete(id)
      cleared = true
    }
  }

  if (cleared) {
    publish()
  }
}

export function _resetConnectionSocketsForTests(): void {
  live.clear()
  settled.clear()
  $connectionSockets.set(socketRecord())
  $openConnectionSockets.set(new Set<string>())
}
