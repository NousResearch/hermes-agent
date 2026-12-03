import { isUnpinnedInProfile, pinBelongsToProfile } from '@/store/layout'
import { sessionPinId } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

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
 * sidebar entirely (#85969). Falling back to the row flag keeps the
 * invariant: a session the backend says is pinned is always reachable from
 * the Pinned section, whatever the local cache holds. For a row the pin set's
 * own gateway owns, session-pin-sync then adopts the pin into the local set on
 * its next reconcile, restoring ordering control; another gateway's row (kept
 * or still painted after a pick) is never adopted and stays a server-only pin.
 *
 * PER-PROFILE SCOPING: a pin belongs to the profile that owns the
 * conversation — `sessions.pinned` lives in that profile's state.db — so a
 * local pin id only applies to a row of the SAME profile. Without that, an id
 * pinned in profile A resolves against profile B's row (session ids are only
 * unique inside a profile) and profile B's sidebar lists a chat the user
 * never pinned there.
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
  unconfirmedPinWrites: ReadonlySet<string>,
  belongsToProfile: (pinId: string, profile: string | null | undefined) => boolean = pinBelongsToProfile,
  isUnpinned: (pinId: string, profile: string | null | undefined) => boolean = isUnpinnedInProfile
): SessionInfo[] {
  const seen = new Set<string>()
  const out: SessionInfo[] = []

  for (const pinId of pinnedSessionIds) {
    const session = sessionByAnyId.get(pinId)

    // A pin belongs to ONE profile: the one whose state.db holds its flag.
    // Skipping the foreign rows is what keeps profile A's pinned chats out of
    // profile B's Pinned section.
    if (session && !belongsToProfile(pinId, session.profile)) {
      continue
    }

    if (session && !seen.has(session.id)) {
      seen.add(session.id)
      out.push(session)
    }
  }

  for (const session of allSessions) {
    if (session.pinned !== true || seen.has(session.id)) {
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

    // The user unpinned this conversation here and the durable write has not
    // landed yet — the row still says pinned. Listing it now is the "the chat
    // comes back pinned" bug, so the tombstone hides it until the server
    // confirms the row is unpinned.
    if (isUnpinned(sessionPinId(session), session.profile)) {
      continue
    }

    seen.add(session.id)
    out.push(session)
  }

  return out
}
