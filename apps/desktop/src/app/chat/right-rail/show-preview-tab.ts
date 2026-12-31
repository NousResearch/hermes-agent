import { $routeOverlayOpen, $workspaceIsPage, NEW_CHAT_ROUTE, sessionRoute } from '@/app/routes'
import { revealTreePane } from '@/components/pane-shell/tree/store'
import { sessionRouteOwnerForWindow } from '@/lib/browser-session-url'
import { selectRightRailTab } from '@/store/layout'
import {
  $dockedVisiblePreviewTabs,
  $previewReveal,
  previewTabInAnyProfile,
  previewTabOwnerProfile,
  rememberActiveTab
} from '@/store/preview'
import { noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { $pendingRuntimeByTab, currentSessionId } from '@/store/preview-ownership'
import { newSessionInAgent } from '@/store/profile'
import {
  $connection,
  $selectedStoredSessionId,
  ownerLookupSessionRows,
  requestSessionResume,
  sessionMatchesStoredId,
  sessionOwnerRouteFromRow
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'

import { openSession, type OpenSessionNavigate } from '../../open-session'

/** How long the chat of the tab may take to open before the click is forgotten. */
const OPEN_MS = 15_000

const ownerOf = (sessionId: string) =>
  sessionOwnerRouteFromRow(ownerLookupSessionRows().find(row => sessionMatchesStoredId(row, sessionId)))

/** Back from Settings or another full page to the chat under it: opening a chat that is on screen
 *  already only fronts it, and the page would stay. */
function leaveFullPage(navigate: OpenSessionNavigate): void {
  const selected = $selectedStoredSessionId.get()

  if ($workspaceIsPage.get() || $routeOverlayOpen.get()) {
    navigate(selected ? sessionRoute(selected, sessionRouteOwnerForWindow(ownerOf(selected))) : NEW_CHAT_ROUTE)
  }
}

/** The tab's chat has no saved id yet, so nothing can open it: show the page once it has one, unless
 *  the user went somewhere else by then. */
function showOnceSaved(tabId: string, navigate: OpenSessionNavigate): void {
  const place = () => `${window.location.hash} ${$focusedStoredSessionId.get()}`
  const from = place()

  const stop = $pendingRuntimeByTab.listen(pending => {
    if (!pending.has(tabId)) {
      stop()
      window.clearTimeout(timer)

      if (place() === from) {
        showPreviewTab(tabId, navigate)
      }
    }
  })

  const timer = window.setTimeout(stop, OPEN_MS)
}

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

  if (tab.pinned && inView) {
    // Beside the chat on screen already.
    leaveFullPage(navigate)
  } else if (sessionId) {
    const ownerRoute = ownerOf(sessionId)

    leaveFullPage(navigate)
    rememberActiveTab(sessionId, tab.id)
    requestSessionResume(sessionId, ownerRoute)
    openSession(sessionId, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })
  } else if (inView) {
    // Its new chat: already there, at most under a full page.
    navigate(NEW_CHAT_ROUTE)
  } else if ($pendingRuntimeByTab.get().has(tabId)) {
    showOnceSaved(tabId, navigate)

    return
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
