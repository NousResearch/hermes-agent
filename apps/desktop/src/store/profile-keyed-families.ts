import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { dropBrowserProfilePrefs } from '@/lib/browser-profile-prefs'

import { dropQueuedLaunchPicksForProfile } from './composer-queued-pick'
import { dropPreviewTabsForProfile } from './preview'
import { dropReadAloudForProfile } from './read-aloud'

/** The other profile-keyed families a deleted profile leaves behind: a later same-named profile must
 *  not inherit its browser tabs, browser prefs, queued launch picks or read-aloud switch. */
export function dropProfileKeyedFamilies(name: string, route?: { connectionId?: string }): void {
  const connection = String(route?.connectionId ?? '').trim()

  // F4: the cookie jar lives in LOCAL userData — clear it only for a LOCAL delete, never a remote one.
  dropPreviewTabsForProfile(name, (connection || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID)
  dropBrowserProfilePrefs(name, connection || undefined)
  dropQueuedLaunchPicksForProfile(name, route ? (route.connectionId ?? '') : undefined)
  dropReadAloudForProfile(name, route ? (route.connectionId ?? '') : undefined)
}
