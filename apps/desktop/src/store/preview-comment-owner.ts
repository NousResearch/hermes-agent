/**
 * Whose conversation a Browser tab's comments are for, once the tab is in a
 * window of its own and nothing on screen says so any more.
 */

import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import type { PreviewCommentOwner } from '@/lib/preview-annotate/handoff'

import { freshDraftScope } from './composer'
import type { PreviewTab } from './preview'
import { $pendingRuntimeByTab, currentSessionId } from './preview-ownership'
import { $activeSessionId, $selectedStoredSessionId } from './session'
import { $frontContentPane } from './session-focus'
import { $groupChatInFront } from './workspace-focus'

/** The group room the user is in, by its composer's key: empty for a room that
 *  takes no comments. A tab opened there is filed under the private chat behind
 *  the room, which is not whom it is for. */
export function roomInFront(): string | undefined {
  if (!$groupChatInFront.get()) {
    return undefined
  }

  const rooms = queryAllVisible<HTMLElement>('[data-preview-annotate-destination="group"]')

  return (
    rooms.find(room => room.dataset.previewAnnotatePane === $frontContentPane.get())?.dataset
      .previewAnnotateComposerKey ?? ''
  )
}

/** The same for a tab being opened, or handed a new page: only the user's own
 *  open says where the user is. */
export const roomOfOpen = (byUser: boolean, existing: PreviewTab | undefined): string | undefined =>
  byUser ? roomInFront() : existing?.openedInRoom

/** 'active' for a tab every chat shares; null when nothing says whose it is. */
export function previewCommentOwner(tab: PreviewTab): PreviewCommentOwner {
  if (tab.room) {
    return { room: `id:${(JSON.parse(tab.room) as string[])[0]}` }
  }

  if (tab.pinned) {
    return 'active'
  }

  if (tab.openedInRoom === '') {
    return null
  }

  const runtime = $pendingRuntimeByTab.get().get(tab.id)

  // Opened by a background chat that has no saved id yet.
  if (!tab.sessionId && runtime && runtime !== $activeSessionId.get()) {
    return null
  }

  const conversationId = currentSessionId(tab.sessionId ?? $selectedStoredSessionId.get()) ?? freshDraftScope()

  return { conversationId, room: tab.openedInRoom }
}
