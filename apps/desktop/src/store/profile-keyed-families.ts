import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { dropBrowserProfilePrefs } from '@/lib/browser-profile-prefs'

import { announceAgentChange } from './agent-change'
import { clearRecentPages, recentPagesOwner } from './browser-recents'
import { dropQueuedLaunchPicksForProfile } from './composer-queued-pick'
import { dropComposerReasoningForProfile } from './composer-reasoning-effort'
import { composerSpeed } from './composer-speed'
import { activeGatewayConnectionId } from './gateway'
import { dropGoneDrafts } from './gone-drafts'
import { dropPreviewTabsForProfile } from './preview'
import { normalizeProfileKey } from './profile'
import { dropResumeLastSessionForProfile } from './resume-last-session'

/** The other profile-keyed families a deleted profile leaves behind: a later same-named profile must
 *  not inherit its browser tabs, browser prefs, saved Library items, launch, effort and speed picks, cached resume
 *  preference or waiting unsent text. */
export function dropProfileKeyedFamilies(
  name: string,
  route?: { connectionId?: string; profile?: string; targetProfile?: string }
): void {
  const connection = String(route?.connectionId ?? '').trim()
  const target = normalizeProfileKey(route?.targetProfile || route?.profile || name)

  // F4: the cookie jar lives in LOCAL userData — clear it only for a LOCAL delete, never a remote one.
  dropPreviewTabsForProfile(name, (connection || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID)
  clearRecentPages(recentPagesOwner(target, route ? connection || LOCAL_CONNECTION_ID : null))
  announceAgentChange(route ? connection : null, target, null)
  dropBrowserProfilePrefs(name, connection || undefined)
  dropQueuedLaunchPicksForProfile(name, route ? (route.connectionId ?? '') : undefined)
  dropComposerReasoningForProfile(name, route ? (route.connectionId ?? '') : undefined)
  composerSpeed.drop(name, route ? (route.connectionId ?? '') : undefined)
  dropResumeLastSessionForProfile(target, route ? (route.connectionId ?? '') : undefined)
  // A route-less delete ran on the active machine.
  const machine = (route ? connection : activeGatewayConnectionId()) || LOCAL_CONNECTION_ID
  dropGoneDrafts({ connectionId: machine, profile: target, targetProfile: target })
}
