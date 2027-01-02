import { $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'
import { holdTabOpeners } from '@/components/pane-shell/tree/tab-opener'
import { hostPathLabel } from '@/lib/external-link'
import { noteUserOpen, userTouchedLast } from '@/lib/preview-touch'

import { selectRightRailTab } from './layout'
import {
  $offscreenPreviewOpen,
  $previewReveal,
  $previewTabs,
  mintBrowserTabId,
  type PreviewTab,
  rememberActiveTab,
  updateTabs
} from './preview'
import { moveAgentTab } from './preview-agent-tab'
import { noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX } from './preview-explicit'
import {
  $pendingRuntimeByTab,
  $primarySelectionIsListed,
  $rotatedSessionIds,
  currentSessionId,
  drawerShowsTabAcrossChats,
  pageTabOpener,
  setPendingRuntime
} from './preview-ownership'
import { $activeSessionId } from './session'
import { $focusedStoredSessionId, $visibleChatSessions } from './session-focus'
import { isBrowserWindow } from './windows'

/**
 * May what the page in tab `tabId` opens come to the front? Only when its own chat is on screen: a pin
 * shows the page in every chat, but a chat working in the background still must not take over. In a
 * split, the chat not being worked in may only replace its own page.
 */
export function pageIsInFront(tabId: string | undefined): boolean {
  if (isBrowserWindow()) {
    return true
  }

  const tab = $previewTabs.get().find(item => item.id === tabId)

  if (!tab) {
    return false
  }

  const visible = $visibleChatSessions.get()

  const chatOnScreen = drawerShowsTabAcrossChats(
    { ...tab, pinned: false },
    {
      activeRuntime: $activeSessionId.get(),
      pending: $pendingRuntimeByTab.get(),
      primarySelectionIsListed: $primarySelectionIsListed.get(),
      primaryVisible: visible.primaryVisible,
      rotated: $rotatedSessionIds.get(),
      visibleSessionIds: visible.sessionIds
    }
  )

  const chatFocused = currentSessionId(tab.sessionId) === currentSessionId($focusedStoredSessionId.get())

  return chatOnScreen && (chatFocused || isPaneVisible(`${PREVIEW_TILE_PREFIX}:${tab.id}`))
}

/**
 * A page in Browser tab `openerId` opened a new tab: put it right after that one with the same owner,
 * so it lands in the same chat with the same sign-ins, and in front only if that page is. False when
 * this window has no place for it: a popped-out Browser shows one page, and a page of another profile
 * is not in this list.
 */
export function openTabFromPage(openerId: string | undefined, url: string): boolean {
  const tabs = $previewTabs.get()
  const at = tabs.findIndex(tab => tab.id === openerId)

  if (at === -1 || isBrowserWindow()) {
    return false
  }

  const {
    connectionId,
    id: opener,
    openedInRoom,
    pinned,
    room,
    sessionId,
    target: { machine }
  } = tabs[at]
  const id = mintBrowserTabId()
  const offscreen = !pageIsInFront(opener)

  const tab: PreviewTab = {
    ...(connectionId && { connectionId }),
    ...(room && { room }),
    // Empty as well: that is a room which takes no comments.
    ...(openedInRoom !== undefined && { openedInRoom }),
    id,
    pinned,
    sessionId,
    target: { kind: 'url', label: hostPathLabel(url), ...(machine && { machine }), source: url, url }
  }

  pageTabOpener.set(id, opener)
  // The user's own click makes the new page one they visited; the agent's click does not.
  if (userTouchedLast(opener)) {
    noteUserOpen(url)
  } else {
    moveAgentTab(opener, id)
  }

  holdTabOpeners(
    () => {
      updateTabs(offscreen, () => {
        setPendingRuntime(id, $pendingRuntimeByTab.get().get(opener) ?? null)
        $previewTabs.set(tabs.toSpliced(at + 1, 0, tab))
      })

      if (offscreen) {
        rememberActiveTab(sessionId ?? null, id)
        $offscreenPreviewOpen.set({ id })

        return
      }

      noteExplicitPreviewOpen(id)
      selectRightRailTab(id)
      $previewReveal.set({ id, seq: ($previewReveal.get()?.seq ?? 0) + 1 })
    },
    () => $layoutTree.get()
  )

  return true
}
