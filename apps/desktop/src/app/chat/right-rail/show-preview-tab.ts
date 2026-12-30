import { NEW_CHAT_ROUTE } from '@/app/routes'
import { revealTreePane } from '@/components/pane-shell/tree/store'
import { selectRightRailTab } from '@/store/layout'
import {
  $dockedVisiblePreviewTabs,
  $previewReveal,
  previewTabInAnyProfile,
  previewTabOwnerProfile,
  rememberActiveTab
} from '@/store/preview'
import { noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { currentSessionId } from '@/store/preview-ownership'
import { newSessionInAgent } from '@/store/profile'
import {
  $connection,
  ownerLookupSessionRows,
  requestSessionResume,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from '@/store/session'

import { openSession, type OpenSessionNavigate } from '../../open-session'

/** How long the chat of the tab may take to open before the click is forgotten. */
const OPEN_MS = 15_000

/** Bring an open preview tab to the front from anywhere in the app, its chat first. */
export function showPreviewTab(tabId: string, navigate: OpenSessionNavigate): void {
  const tab = previewTabInAnyProfile(tabId)

  if (!tab) {
    return
  }

  const reveal = () => {
    if (!$dockedVisiblePreviewTabs.get().some(item => item.id === tabId)) {
      return false
    }

    noteExplicitPreviewOpen(tab.id)
    selectRightRailTab(tab.id)
    revealTreePane(`${PREVIEW_TILE_PREFIX}:${tabId}`)
    $previewReveal.set({ id: tab.id, seq: ($previewReveal.get()?.seq ?? 0) + 1 })

    return true
  }

  const inView = $dockedVisiblePreviewTabs.get().some(item => item.id === tabId)
  const sessionId = currentSessionId(tab.sessionId)

  if (sessionId && !(tab.pinned && inView)) {
    const ownerRoute = sessionOwnerRouteFromRow(
      ownerLookupSessionRows().find(row => sessionMatchesStoredId(row, sessionId))
    )

    rememberActiveTab(sessionId, tab.id)
    requestSessionResume(sessionId, ownerRoute)
    openSession(sessionId, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })
  } else if (inView) {
    // Its new chat, or a pin's: already there, at most under a full page.
    navigate(NEW_CHAT_ROUTE)
  } else {
    newSessionInAgent({
      connectionId: tab.connectionId ?? $connection.get()?.connectionId?.trim() ?? 'local',
      profile: previewTabOwnerProfile(tabId)
    })
  }

  if (!reveal()) {
    const stop = $dockedVisiblePreviewTabs.listen(() => queueMicrotask(() => reveal() && stop()))
    window.setTimeout(stop, OPEN_MS)
  }
}
