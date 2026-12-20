import { isAgentToolsOnlyConnection } from '@hermes/shared'

import { NO_PROJECT_ID } from '@/app/chat/sidebar/projects/workspace-groups'
import { $connectionsRegistry } from '@/store/connection-registry-state'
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
  pinLegacyNewChatProfile
} from '@/store/profile'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import {
  isPeerInstanceWindow,
  isProfilePinnedWindow,
  windowConnectionOverride,
  windowProfileOverride
} from '@/store/windows'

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
  if (profilePickedInWindow()) {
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

  // Recheck the cached startup preference at use time: the row may have
  // become tool-only (or been removed) since the default was loaded.
  if (saved.connectionId !== null) {
    const registry = $connectionsRegistry.get()

    if (registry) {
      const connection = registry.connections.find(item => item.id === saved.connectionId)

      if (!connection || isAgentToolsOnlyConnection(connection)) {
        return null
      }
    }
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
