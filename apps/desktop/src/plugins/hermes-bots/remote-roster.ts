import { host } from '@hermes/plugin-sdk'

import type { ProfileRoute, RosterRow } from './types'

interface RemoteRosterSnapshot {
  install_id?: string
  profiles?: RosterRow[]
}

// The SDK's RPC timeout starts AFTER a dial. Bound the optional read too, so
// a stuck dial cannot park the whole roster (and all future polls) behind it.
const READ_BUDGET_MS = 2000

async function readRoster(route: ProfileRoute) {
  let timer: ReturnType<typeof setTimeout> | undefined

  try {
    return await Promise.race([
      host.requestProfile<RemoteRosterSnapshot>(route, 'profiles.list', {}, READ_BUDGET_MS),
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

/** One read per reachable gateway, not a dial per profile. Keep the union's
 * identity and routing: only the three session summaries belong to this poll. */
export async function hydrateRemoteRoster(rows: RosterRow[]): Promise<RosterRow[]> {
  const routes = new Map<string, ProfileRoute>()

  for (const row of rows) {
    const route = row.route

    if (readyRemote(row) && route && (!routes.has(route.connectionId) || route.targetProfile === 'default')) {
      routes.set(route.connectionId, route)
    }
  }

  const snapshots = new Map<string, RemoteRosterSnapshot | null>()
  await Promise.all([...routes].map(async ([id, route]) => {
    snapshots.set(id, await readRoster(route))
  }))

  return rows.map(row => {
    if (!readyRemote(row) || !row.route) {
      return row
    }

    const snapshot = snapshots.get(row.route.connectionId)

    if (!Array.isArray(snapshot?.profiles) || (row.installId && snapshot.install_id && row.installId !== snapshot.install_id)) {
      return row
    }

    const target = row.route.targetProfile || row.targetProfile || row.name
    const remote = snapshot.profiles.find(profile => profile?.name === target)

    if (!remote) {
      return row
    }

    // null means explicitly empty; older gateways may omit the field altogether.
    const { canonical_session, last_session, worker_session } = remote

    return { ...row, canonical_session, last_session, worker_session }
  })
}
