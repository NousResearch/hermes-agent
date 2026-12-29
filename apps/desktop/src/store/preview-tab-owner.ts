import type { PreviewTab } from './preview'
import { currentSessionId } from './preview-ownership'
import { normalizeProfileKey } from './profile'
import { renameLocalOwnerRoute } from './profile-owner-rename'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId,
  $sessions,
  getSessionOwnerHint,
  sessionMatchesStoredId
} from './session'
import { $focusedSessionIsTile } from './session-focus'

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

type OwnerRoute = { connectionId: string; profile: string }

const routeKey = (route: OwnerRoute) => JSON.stringify([route.connectionId, route.profile])

/** The owner route a session's records name without doubt: every row of that
 *  stored id that names a connection agrees on one connection and profile, else
 *  its single owner hint. Rows of one id on two backends name no owner. */
function unambiguousOwnerRoute(sid: string): OwnerRoute | undefined {
  const routes = new Map<string, OwnerRoute>()

  for (const row of $sessions.get()) {
    const connectionId = row.connection_id?.trim()

    if (connectionId && sessionMatchesStoredId(row, sid)) {
      const route = { connectionId, profile: normalizeProfileKey(row.profile) }

      routes.set(routeKey(route), route)
    }
  }

  if (routes.size > 0) {
    return routes.size === 1 ? [...routes.values()][0] : undefined
  }

  const hint = getSessionOwnerHint(sid)
  const connectionId = hint?.connectionId?.trim()

  return connectionId ? { connectionId, profile: normalizeProfileKey(hint?.targetProfile ?? hint?.profile) } : undefined
}

/** Whether `owner` is the primary chat on screen, bound to a runtime and not
 *  behind a focused tile: only then does the viewed profile name its owner. */
function ownerIsPrimaryOnScreen(owner: string): boolean {
  return (
    owner === currentSessionId($selectedStoredSessionId.get()) &&
    Boolean($activeSessionId.get()) &&
    !$focusedSessionIsTile.get()
  )
}

export interface OpenPreviewOwnerInput {
  activeRuntimeId: null | string
  existing: (PreviewTabOwnerStamp & Pick<PreviewTab, 'sessionId'>) | undefined
  explicitConnectionId: null | string | undefined
  explicitProfile: null | string | undefined
  focusedOwner: null | string
  owner: null | string
  runtimeId: null | string
  /** The profile on screen (the rail bucket a new tab is written to). */
  viewedProfile: string
}

/** The connection a new or re-fronted tab is stamped with (rules unchanged):
 *  the caller's explicit owner, the owner session's row, else in front the
 *  existing stamp or the viewed connection, else the existing stamp. */
function openPreviewConnection(input: OpenPreviewOwnerInput): string | undefined {
  const { activeRuntimeId, existing, focusedOwner, owner, runtimeId } = input
  const explicit = input.explicitConnectionId?.trim()

  if (explicit) {
    return explicit
  }

  const ownerConnection = sessionConnectionOwner(owner)?.connectionId

  if (ownerConnection) {
    return ownerConnection
  }

  const isForeground = owner !== null ? owner === focusedOwner : !runtimeId || runtimeId === activeRuntimeId

  return existing?.connectionId ?? (isForeground ? $connection.get()?.connectionId?.trim() || undefined : undefined)
}

/** The owner route openPreview can vouch for, or undefined: the caller's
 *  explicit owner (its profile, else the viewed one, per openPreview's
 *  contract), the owner's unambiguous session records, the primary chat on
 *  screen (the viewed connection and profile), else a stamp the tab already
 *  holds for this same owner. Never a guess from the viewed profile for a tile,
 *  a loading chat or an offscreen agent. */
function reliableOwnerRoute(input: OpenPreviewOwnerInput): OwnerRoute | undefined {
  const { existing, owner, viewedProfile } = input
  const explicit = input.explicitConnectionId?.trim()

  if (explicit) {
    return {
      connectionId: explicit,
      profile: input.explicitProfile?.trim() ? normalizeProfileKey(input.explicitProfile) : viewedProfile
    }
  }

  const sid = owner ? currentSessionId(owner) : null
  const recorded = sid ? unambiguousOwnerRoute(sid) : undefined

  if (recorded) {
    return recorded
  }

  const viewed = $connection.get()?.connectionId?.trim()

  if (sid && viewed && ownerIsPrimaryOnScreen(sid)) {
    return { connectionId: viewed, profile: viewedProfile }
  }

  return existing?.connectionId && existing.ownerProfile && existing.sessionId === owner
    ? { connectionId: existing.connectionId, profile: existing.ownerProfile }
    : undefined
}

/** The stamp of a new or re-fronted tab. `ownerProfile` is recorded only with
 *  a route openPreview can vouch for on the very connection stamped, so a tab
 *  without one reads no evidence rather than another backend's. */
export function resolveOpenPreviewOwner(input: OpenPreviewOwnerInput): PreviewTabOwnerStamp {
  const connectionId = openPreviewConnection(input)

  if (!connectionId) {
    return {}
  }

  const route = reliableOwnerRoute(input)

  return route?.connectionId === connectionId ? { connectionId, ownerProfile: route.profile } : { connectionId }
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
