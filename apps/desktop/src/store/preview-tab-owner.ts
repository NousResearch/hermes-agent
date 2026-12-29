import type { PreviewTab } from './preview'
import { currentSessionId } from './preview-ownership'
import { normalizeProfileKey } from './profile'
import { renameLocalOwnerRoute } from './profile-owner-rename'
import { $connection, $sessions, getSessionOwnerHint, sessionMatchesStoredId } from './session'

/** The owner a preview tab records when opened: its connection and, from the
 *  same source, its profile. Together they are the tab's exact owner route,
 *  which a report reads its evidence through. Keys are present only when set. */
export type PreviewTabOwnerStamp = Pick<PreviewTab, 'connectionId' | 'ownerProfile'>

/** The connection a session's row (else its single owner hint) names, with the
 *  profile from that same source. */
export function sessionConnectionOwner(
  sessionId: null | string | undefined
): undefined | { connectionId: string; profile: string } {
  const sid = sessionId ? currentSessionId(sessionId) : null

  if (!sid) {
    return undefined
  }

  const row = $sessions.get().find(session => sessionMatchesStoredId(session, sid))
  const rowConnection = row?.connection_id?.trim()

  if (rowConnection) {
    return { connectionId: rowConnection, profile: normalizeProfileKey(row?.profile) }
  }

  const hint = getSessionOwnerHint(sid)
  const hintConnection = hint?.connectionId?.trim()

  return hintConnection
    ? { connectionId: hintConnection, profile: normalizeProfileKey(hint?.targetProfile ?? hint?.profile) }
    : undefined
}

function stamp(connectionId: string | undefined, ownerProfile: string | undefined): PreviewTabOwnerStamp {
  return connectionId ? { connectionId, ...(ownerProfile ? { ownerProfile } : {}) } : {}
}

export interface OpenPreviewOwnerInput {
  activeRuntimeId: null | string
  existing: PreviewTabOwnerStamp | undefined
  explicitConnectionId: null | string | undefined
  explicitProfile: null | string | undefined
  focusedOwner: null | string
  owner: null | string
  runtimeId: null | string
  /** The profile on screen (the rail bucket a new tab is written to). */
  viewedProfile: string
}

/** The stamp of a new or re-fronted tab: the caller's explicit owner (its
 *  profile, else the viewed one), the owner session's row, else (in front) the
 *  existing stamp or the viewed connection and profile; offscreen, the existing
 *  stamp. The connection rules are unchanged; the profile rides with them. */
export function resolveOpenPreviewOwner(input: OpenPreviewOwnerInput): PreviewTabOwnerStamp {
  const { activeRuntimeId, existing, focusedOwner, owner, runtimeId, viewedProfile } = input
  const explicit = input.explicitConnectionId?.trim()

  if (explicit) {
    return stamp(explicit, input.explicitProfile?.trim() ? normalizeProfileKey(input.explicitProfile) : viewedProfile)
  }

  const ownerRoute = sessionConnectionOwner(owner)

  if (ownerRoute) {
    return stamp(ownerRoute.connectionId, ownerRoute.profile)
  }

  const isForeground = owner !== null ? owner === focusedOwner : !runtimeId || runtimeId === activeRuntimeId

  if (isForeground && !existing?.connectionId) {
    return stamp($connection.get()?.connectionId?.trim() || undefined, viewedProfile)
  }

  return stamp(existing?.connectionId, existing?.ownerProfile)
}

function renamedOwnerProfile(tab: PreviewTab, from: string, to: string): string | undefined {
  return tab.connectionId && tab.ownerProfile
    ? renameLocalOwnerRoute({ connectionId: tab.connectionId, profile: tab.ownerProfile }, from, to)?.profile
    : tab.ownerProfile
}

/** A local owner stamped with a renamed profile is the same chat under the new
 *  name, in whichever bucket its tab lives. Rewrites `buckets` in place and
 *  returns the keys it changed. */
export function restampRenamedOwners(buckets: Map<string, PreviewTab[]>, from: string, to: string): Set<string> {
  const changed = new Set<string>()

  for (const [key, tabs] of buckets) {
    const next = tabs.map(tab => {
      const ownerProfile = renamedOwnerProfile(tab, from, to)

      return ownerProfile === tab.ownerProfile ? tab : { ...tab, ownerProfile }
    })

    if (next.some((tab, index) => tab !== tabs[index])) {
      buckets.set(key, next)
      changed.add(key)
    }
  }

  return changed
}
