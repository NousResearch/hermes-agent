import { normalizeSessionSource } from '@/lib/session-source'
import { sessionPinId } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { sessionOwnerKey } from './simplified-session-identity'

/**
 * Index sessions by every id a pin might be stored under.
 *
 * The sidebar fetches three independent slices — recents, cron, and messaging
 * — and renders the latter two in self-managed sections. Any of them can be
 * pinned, so all three must be indexed here or the Pinned section can't
 * resolve the pin to a row. A pinned session is also filtered out of its own
 * section, so failing to index it doesn't merely misplace the row: it removes
 * the session from the sidebar entirely.
 *
 * Each session is keyed under both its live id and its lineage root, so a pin
 * stored before an auto-compression still resolves to the live continuation
 * tip. Recents are indexed last and win a direct id collision.
 */
export function buildSessionByAnyId(
  visibleSessions: SessionInfo[],
  cronSessions: SessionInfo[],
  messagingSessions: SessionInfo[]
): Map<string, SessionInfo> {
  const map = new Map<string, SessionInfo>()

  for (const session of [...cronSessions, ...messagingSessions, ...visibleSessions]) {
    map.set(session.id, session)

    if (session._lineage_root_id && !map.has(session._lineage_root_id)) {
      map.set(session._lineage_root_id, session)
    }
  }

  return map
}

// Classic actions take a bare id. A supplemental row must not make that
// id actionable for a different connection/profile, in either input order.
function ambiguousPinIds(rows: readonly SessionInfo[]) {
  const owners = new Map<string, string>()
  const conflicts = new Set<string>()
  const supplemental = new Set<string>()

  for (const row of rows) {
    for (const id of [row.id, sessionPinId(row), ...(row._lineage_ids ?? [])]) {
      const owner = sessionOwnerKey(row, id)
      if (owners.has(id) && owners.get(id) !== owner) {
        conflicts.add(id)
      }
      owners.set(id, owner)
      if (normalizeSessionSource(row.source) === 'oneshot') {
        supplemental.add(id)
      }
    }
  }

  return new Set([...conflicts].filter(id => supplemental.has(id)))
}

/**
 * Resolve the Pinned section's rows: the locally stored pin ids first (in the
 * user's hand-picked order), then any row the SERVER flags `pinned` that the
 * local set doesn't know about yet.
 *
 * The local set (`$pinnedSessionIds` in localStorage) is a UI-ordering hint,
 * not the source of truth — `sessions.pinned` in the backend's state.db is.
 * When the two disagree (cold localStorage after a reload, a pin made from
 * another client, a persist that never landed), every other sidebar list
 * filters the session out as "pinned" while the Pinned section — resolving
 * only local ids — renders empty, so the conversation vanishes from the
 * sidebar entirely (#85969). Falling back to the row flag keeps the invariant:
 * a session the backend says is pinned is always reachable from the Pinned
 * section, whatever the local cache holds. For a row the pin set's own gateway
 * owns, session-pin-sync then adopts the pin into the local set on its next
 * reconcile, restoring ordering control; another gateway's row (kept or still
 * painted after a pick) is never adopted and stays a server-only pin.
 *
 * `unconfirmedPinWrites` is that same module's fence, and the fallback has to
 * respect it. Unpinning drops the id from the local set immediately, but the
 * loaded row keeps saying `pinned: true` until a page issued after the PATCH
 * lands — so an unfenced fallback reads the user's own unpin as a foreign pin
 * and parks the session at the bottom of Pinned for a refresh cycle before it
 * finally moves to Sessions.
 */
export function resolvePinnedSessions(
  pinnedSessionIds: readonly string[],
  sessionByAnyId: Map<string, SessionInfo>,
  allSessions: readonly SessionInfo[],
  unconfirmedPinWrites: ReadonlySet<string>
): SessionInfo[] {
  const seen = new Set<string>()
  const out: SessionInfo[] = []

  const ownerKey = (session: SessionInfo) => sessionOwnerKey(session, sessionPinId(session))
  const conflicts = ambiguousPinIds(allSessions)
  const ambiguous = (session: SessionInfo) => conflicts.has(session.id) || conflicts.has(sessionPinId(session))

  for (const pinId of pinnedSessionIds) {
    const session = sessionByAnyId.get(pinId)
    if (!session || ambiguous(session) || seen.has(ownerKey(session))) {
      continue
    }
    if (normalizeSessionSource(session.source) === 'oneshot' && session.pinned !== true && !unconfirmedPinWrites.has(pinId)) {
      continue
    }
    seen.add(ownerKey(session))
    out.push(session)
  }

  for (const session of allSessions) {
    if (session.pinned !== true || ambiguous(session) || seen.has(ownerKey(session))) {
      continue
    }

    // A pin write of ours the row predates — under either identity, since the
    // fence is keyed on the durable id and the row may surface as its tip.
    if (
      unconfirmedPinWrites.has(session.id) ||
      (session._lineage_root_id != null && unconfirmedPinWrites.has(session._lineage_root_id))
    ) {
      continue
    }

    seen.add(ownerKey(session))
    out.push(session)
  }

  return out
}
