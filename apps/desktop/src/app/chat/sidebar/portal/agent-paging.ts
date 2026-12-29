import type { SessionInfo } from '@/hermes'
import { normalizeSessionSource } from '@/lib/session-source'
import { messagingTotalsKey } from '@/store/profile'
import { distinctChatCount } from '@/store/session-messaging-pages'

/** Which agents' lists page in a messaging platform's unloaded chats (HADESK-268). `owners` are the
 *  profiles known to hold some; `maybe` the profiles a platform whose split is unknown was loaded
 *  from, standing in for every agent until a page reports each profile's share. */
export interface MessagingPageOwners {
  owners: ReadonlySet<string>
  maybe: ReadonlySet<string>
  unknown: boolean
}

const rowProfile = (row: SessionInfo) => row.profile || 'default'

/** A platform's per-profile totals: a concrete scope's total is its own profile's, and the
 *  all-profiles view stores each profile's share of a page under that profile's key. */
function platformShares(platform: string, scope: string, totals: Readonly<Record<string, number>>) {
  if (scope !== 'all') {
    return new Map([[scope, Number.POSITIVE_INFINITY]])
  }

  const suffix = messagingTotalsKey('', platform)

  return new Map(
    Object.entries(totals)
      .filter(([key]) => key.endsWith(suffix) && key !== messagingTotalsKey('all', platform))
      .map(([key, total]) => [key.slice(0, -suffix.length), total])
  )
}

export function messagingPageOwners(params: {
  messaging: readonly SessionInfo[]
  platforms: readonly string[]
  scope: string
  totals: Readonly<Record<string, number>>
}): MessagingPageOwners {
  const owners = new Set<string>()
  const maybe = new Set<string>()

  for (const platform of params.platforms) {
    const rows = params.messaging.filter(row => normalizeSessionSource(row.source) === platform)
    const shares = platformShares(platform, params.scope, params.totals)

    if (shares.size === 0) {
      rows.forEach(row => maybe.add(rowProfile(row)))

      continue
    }

    for (const [profile, total] of shares) {
      if (distinctChatCount(rows.filter(row => rowProfile(row) === profile)) < total) {
        owners.add(profile)
      }
    }
  }

  return { maybe, owners, unknown: maybe.size > 0 }
}

/** The saved connections whose recents window came back full. The sidebar list windows each
 *  connection's chats to the page size on its own, and only the window's own connection reports
 *  per-profile truncation, so a full window is the one sign another machine holds older chats: without
 *  it a remote agent's list ended at its first page with no way to page (HADESK-489). Each connection
 *  is judged against the page size its rows were last read at (`windows`), else `limit`. A bare row
 *  belongs to `owner`. */
export function fullWindowConnections(
  rows: readonly SessionInfo[],
  windows: Readonly<Record<string, number>>,
  limit: number,
  owner: null | string
): ReadonlySet<string> {
  const counts = new Map<string, number>()

  for (const row of rows) {
    const connection = row.connection_id || owner || ''
    counts.set(connection, (counts.get(connection) ?? 0) + 1)
  }

  return new Set(
    [...counts]
      .filter(([connection, count]) => count >= (windows[connection] ?? limit))
      .map(([connection]) => connection)
  )
}
