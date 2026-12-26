import { NO_PROJECT_ID } from '@/app/chat/sidebar/projects/workspace-groups'
import { $defaultProfileRoute, clearProfilePick, profilePickedInWindow } from '@/store/default-profile'
import { notifyError } from '@/store/notifications'
import {
  $newChatProfile,
  $newChatRoute,
  type AgentProfileRoute,
  captureNewChatSource,
  ensureGatewayAgent,
  ensureGatewayProfile,
  invalidateNewChatIntent,
  normalizeProfileKey,
  pinLegacyNewChatProfile
} from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import {
  $selectedStoredSessionId,
  $sessions,
  getSessionOwnerHint,
  sessionMatchesStoredId
} from '@/store/session'
import {
  isPeerInstanceWindow,
  isProfilePinnedWindow,
  windowConnectionOverride,
  windowProfileOverride
} from '@/store/windows'

/** True when the currently selected stored chat belongs to a different
 *  profile than the window's pinned pick. Unknown ownership (row not loaded
 *  yet, no owner hint) returns false: the pick stands, as before, and the
 *  next selection may resolve it. */
const selectedSessionDiffersFromPinnedProfile = (): boolean => {
  const selected = $selectedStoredSessionId.get() ?? null
  const pinned = $newChatProfile.get()

  if (!selected || !pinned) {
    return false
  }

  const row = $sessions.get().find(s => sessionMatchesStoredId(s, selected))
  const profile = row?.profile ?? getSessionOwnerHint(selected)?.profile

  return Boolean(profile) && normalizeProfileKey(profile) !== normalizeProfileKey(pinned)
}

/** Only generic New Session actions consult this preference. Explicit profile,
 * agent, project and existing-session actions keep their captured owner, and
 * once this window has picked an owner (switcher, an agent's New chat,
 * `/profile`) generic New Session follows that pick instead. */
export function defaultNewSessionTarget(): { profile: string; route: AgentProfileRoute | null } | null {
  const project = $projectScope.get()

  if (project !== ALL_PROJECTS && project !== NO_PROJECT_ID) {
    return null
  }

  // The window's own pick outranks both the saved default and a profile
  // window's launch profile: the user chose where this window works now.
  // A pick is a "work in this agent now" choice, though: opening a stored
  // chat from a different profile means the user has moved back to that
  // agent's view, so a stale pick must not hijack the next generic New
  // Session. Fall through to the saved default instead.
  if (profilePickedInWindow() && !selectedSessionDiffersFromPinnedProfile()) {
    return null
  }

  // An ordinary New Window inherits its opener only for boot. Reusing that
  // seed here would undo a later device/profile selection. Only an explicit
  // "Open profile in new window" makes the peer's launch route a default.
  const profile = !isPeerInstanceWindow() || isProfilePinnedWindow() ? windowProfileOverride() : null
  const saved = profile ? { connectionId: windowConnectionOverride(), profile } : $defaultProfileRoute.get()

  if (!saved) {
    return null
  }

  // A captured target can explicitly choose the legacy profile door (null
  // route), distinct from no default and from the override-bypassing `local`.
  return {
    profile: saved.profile,
    route: saved.connectionId === null ? null : { connectionId: saved.connectionId, profile: saved.profile }
  }
}

export function prepareDefaultNewSession(): void {
  invalidateNewChatIntent()
  const target = defaultNewSessionTarget()

  if (target) {
    // The default wins this new session: a pick still dialing no longer counts.
    clearProfilePick()
    prepareNewSessionFor(target)
  }
}

/** Pin the next new chat to `target` exactly (a null route is the legacy
 *  profile-only door, never the active remote) and bring its backend forward;
 *  `onOpened` runs once that backend opened. */
export function prepareNewSessionFor(
  target: { profile: string; route: AgentProfileRoute | null },
  onOpened?: () => void
): void {
  if (target.route) {
    $newChatProfile.set(target.profile)
    $newChatRoute.set(target.route)
    captureNewChatSource(target.route.connectionId)
  } else {
    pinLegacyNewChatProfile(target.profile)
  }

  const activation = target.route
    ? ensureGatewayAgent(target.route.connectionId, target.profile)
    : ensureGatewayProfile(target.profile, { forceLegacyRoute: true })

  void activation.then(onOpened).catch(error => {
    notifyError(error, `Failed to open profile "${target.profile}"`)
  })
}
