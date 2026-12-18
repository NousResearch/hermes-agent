import { host } from '@hermes/plugin-sdk'

import type { ProfileRoute, RosterRow } from './types'

interface RemoteRosterSnapshot {
  install_id?: string
  profiles?: RosterRow[]
}

interface LiveSessions {
  sessions?: { id?: string; session_key?: string; status?: string }[]
}

// The SDK's RPC timeout starts AFTER a dial. Bound the optional read too, so
// a stuck dial cannot park the whole roster (and all future polls) behind it.
const READ_BUDGET_MS = 2000

async function readRemote<T>(route: ProfileRoute, method: string, params: Record<string, unknown>) {
  let timer: ReturnType<typeof setTimeout> | undefined

  try {
    return await Promise.race([
      host.requestProfile<T>(route, method, params, READ_BUDGET_MS),
      new Promise<null>(resolve => {
        timer = setTimeout(() => resolve(null), READ_BUDGET_MS)
      })
    ])
  } catch {
    return null
  } finally {
    clearTimeout(timer)
  }
}

function readyRemote(row: RosterRow) {
  return row.remoteSource && row.sourceScoped && row.sourceReachable === true && !row.sourceError && !row.retained
}

// Reuse the inventory socket. A host-scoped gateway can answer for a sibling
// by profile; a legacy peer may lack the method or know only its own sessions.
async function readTurn(route: ProfileRoute, profile: string, id: string): Promise<RosterRow['remoteTurn']> {
  const live = await readRemote<LiveSessions>(route, 'session.active_list', { profile })
  if (!Array.isArray(live?.sessions)) {
    return 'unknown'
  }

  const entry = live.sessions.find(session => (session?.session_key || session?.id) === id)

  if (!entry || entry.status === 'idle') {
    return undefined
  }

  if (entry.status === 'waiting') {
    return 'needs-input'
  }

  return entry.status === 'working' || entry.status === 'starting' ? 'working' : 'unknown'
}

export function botUnreadProfile(bot: RosterRow): string {
  return bot.route?.targetProfile || bot.targetProfile || bot.name
}

export function botUnreadConnection(bot: RosterRow) {
  return bot.route?.connectionId || bot.connectionId || undefined
}

function ownerProfile(row: RosterRow, snapshot: RemoteRosterSnapshot | null | undefined) {
  if (
    !Array.isArray(snapshot?.profiles) ||
    (row.installId && snapshot.install_id && row.installId !== snapshot.install_id)
  ) {
    return undefined
  }

  return snapshot.profiles.find(profile => profile?.name === botUnreadProfile(row))
}

/** A whole turn may have finished between polls. Sample before resume,
 * never after: a later reply is not part of what the click acknowledged. */
export async function remoteReadThrough(bot: RosterRow) {
  if (!bot.route || !readyRemote(bot)) {
    return bot.canonical_session
  }

  const snapshot = await readRemote<RemoteRosterSnapshot>(bot.route, 'profiles.list', {})

  return ownerProfile(bot, snapshot)?.canonical_session ?? bot.canonical_session
}

/** One roster read per ready gateway, not a dial per profile. Keep the union's
 * identity and routing; only session summaries come from the remote owner. */
export async function hydrateRemoteRoster(rows: RosterRow[], checkOwner: () => void): Promise<RosterRow[]> {
  const routes = new Map<string, ProfileRoute>()

  for (const row of rows) {
    const route = row.route

    if (readyRemote(row) && route && (!routes.has(route.connectionId) || route.targetProfile === 'default')) {
      routes.set(route.connectionId, route)
    }
  }

  const snapshots = new Map(
    [...routes].map(([id, route]) => [id, readRemote<RemoteRosterSnapshot>(route, 'profiles.list', {})])
  )

  return Promise.all(
    rows.map(async row => {
      if (!readyRemote(row) || !row.route) {
        return row
      }

      const route = routes.get(row.route.connectionId)
      const snapshot = await snapshots.get(row.route.connectionId)
      checkOwner()

      const remote = ownerProfile(row, snapshot)

      if (!route || !remote) {
        return row
      }

      // null means explicitly empty; older gateways may omit the field altogether.
      const { canonical_session, last_session, worker_session } = remote

      const id = canonical_session?.resolved_id || canonical_session?.id
      const remoteTurn = id ? await readTurn(route, botUnreadProfile(row), id) : undefined

      return { ...row, canonical_session, last_session, worker_session, remoteTurn }
    })
  )
}
