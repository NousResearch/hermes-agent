import { $layoutTree } from '@/components/pane-shell/tree/store'
import { holdTabOpeners } from '@/components/pane-shell/tree/tab-opener'
import { hostPathLabel } from '@/lib/external-link'

import { selectRightRailTab } from './layout'
import {
  $offscreenPreviewOpen,
  $previewReveal,
  $previewTabs,
  $visiblePreviewTabs,
  mintBrowserTabId,
  type PreviewTab,
  rememberActiveTab,
  updateTabs
} from './preview'
import { noteExplicitPreviewOpen } from './preview-explicit'
import { $pendingRuntimeByTab, setPendingRuntime } from './preview-ownership'
import { isBrowserWindow } from './windows'

/**
 * A page in Browser tab `openerId` opened a new tab: put it right after that one with the same owner,
 * so it lands in the same chat with the same sign-ins, whichever chat is focused. False when this
 * window has no place for it: a popped-out Browser shows one page, and a page of another profile is
 * not in this list.
 */
export function openTabFromPage(openerId: string | undefined, url: string): boolean {
  const tabs = $previewTabs.get()
  const at = tabs.findIndex(tab => tab.id === openerId)

  if (at === -1 || isBrowserWindow()) {
    return false
  }

  const { connectionId, id: opener, pinned, room, sessionId } = tabs[at]
  const id = mintBrowserTabId()
  const offscreen = !$visiblePreviewTabs.get().some(tab => tab.id === opener)

  const tab: PreviewTab = {
    ...(connectionId && { connectionId }),
    ...(room && { room }),
    id,
    pinned,
    sessionId,
    target: { kind: 'url', label: hostPathLabel(url), source: url, url }
  }

  holdTabOpeners(() => {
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
  }, () => $layoutTree.get())

  return true
}
