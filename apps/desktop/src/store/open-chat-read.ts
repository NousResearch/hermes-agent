/**
 * Keeps the chat in front of the user read on its gateway, so their other devices agree (#171466).
 *
 * Opening a chat stamps the shared watermark once (`clearUnreadOnOpen`). A reply that lands while the
 * chat is on screen moves past that stamp, and only this window knows it was seen. Focus alone does not
 * say so: the chat stays the focused one while a preview or a page covers its transcript.
 */
import { computed } from 'nanostores'

import { $routeOverlayOpen, $workspaceIsPage, routeSessionId, routeSessionOwnerFromHash } from '@/app/routes'
import { isPaneVisible } from '@/components/pane-shell/tree/store'

import { mainChatShowing, visibleChatStores } from './presence-view'
import {
  $cronSessions,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  sessionMatchesStoredId
} from './session'
import { $focusedStoredSessionId, TILE_PANE_PREFIX } from './session-focus'
import { $resumeVisit } from './session-resume-visit'
import { $workingSessionIds } from './session-states'
import { $botChatUnreadOwners, botChatUnreadOwnerById, isFocusedChat, isOwnedByOpenedChat } from './session-unread'
import {
  $listedRows,
  clearUnreadOnOpen,
  holdOpenReads,
  keepOpenChatRead,
  stampHiddenChatRead
} from './session-unread-remote'
import { isBrowserWindow, isHudWindow, isSecondaryWindow } from './windows'

/** Chats opened while something covered them or the window was away: read once their transcript shows. */
const opened = new Set<string>()

/** Whether the transcript is on screen in this window. HUD draws its chat without the pane tree. */
function transcriptShowing(id: null | string): boolean {
  if (!id || $routeOverlayOpen.get()) {
    return false
  }

  return (
    isHudWindow() ||
    isPaneVisible(`${TILE_PANE_PREFIX}${id}`) ||
    (id === $selectedStoredSessionId.get() && !$workspaceIsPage.get() && mainChatShowing())
  )
}

/** The owner main opened *id* for, as use-route-resume picks it: the request that opened it, else the
 *  address. A request outlives its visit, so after Back it can still name another agent's same-id chat. */
function openedRoute(id: string) {
  const request = $sessionResumeRequest.get()
  const current = request?.sessionId === id && request.sequence > $resumeVisit.get().expiredSequence
  const routed = routeSessionId(window.location.hash.replace(/^#/, '')) === id

  return (current ? request.ownerRoute : undefined) ?? (routed ? routeSessionOwnerFromHash() : undefined)
}

/** A hidden Bot Chat is not in any loaded list, so `clearUnreadOnOpen` cannot resolve its row: the
 *  roster's owner entry carries the shared read state instead (#171466). */
function stampHiddenBotChatRead(id: null | string): void {
  const chat = id ? botChatUnreadOwnerById(id) : undefined

  if (chat) {
    void stampHiddenChatRead({
      connectionId: chat.connectionId,
      profile: chat.profile,
      id: chat.id,
      unread: chat.unread,
      lastReadAt: chat.lastReadAt
    })
  }
}

/** Only a window in front of the user reads for the other devices: a reply that lands while they are
 *  away from this one stays unread on their phone. */
function readChatsInView(): void {
  if (document.visibilityState !== 'visible' || !document.hasFocus()) {
    return
  }

  const focused = $focusedStoredSessionId.get()

  for (const id of [...opened]) {
    const showing = transcriptShowing(id)

    // Left before it was ever shown: never read here.
    if (showing || (id !== focused && id !== $selectedStoredSessionId.get())) {
      opened.delete(id)
    }

    if (showing) {
      void clearUnreadOnOpen(id, row => isOwnedByOpenedChat(row, id, openedRoute(id)))
      stampHiddenBotChatRead(id)
    }
  }

  for (const id of new Set([focused, $selectedStoredSessionId.get()])) {
    if (transcriptShowing(id)) {
      stampHiddenBotChatRead(id)
    }
  }

  if (!transcriptShowing(focused)) {
    return
  }

  keepOpenChatRead(
    row =>
      isFocusedChat(row) &&
      // A running turn stores a message per step: one write when it ends covers them.
      !$workingSessionIds.get().some(working => sessionMatchesStoredId(row, working))
  )
}

function openChat(id: null | string): void {
  if (id) {
    opened.add(id)
    readChatsInView()
  }
}

/** Call once per window. One window writes, as with the persisted unread records (session-unread.ts). */
export function watchOpenChatRead(): void {
  if (isSecondaryWindow() || isBrowserWindow()) {
    return
  }

  for (const rows of [$sessions, $cronSessions, $messagingSessions]) {
    rows.listen(readChatsInView)
  }

  $listedRows.listen(readChatsInView)
  $botChatUnreadOwners.listen(readChatsInView)
  $workingSessionIds.listen(readChatsInView)
  window.addEventListener('focus', readChatsInView)
  document.addEventListener('visibilitychange', readChatsInView)
  // The layout changes with every drag; only a transcript coming into view matters.
  computed(
    [$focusedStoredSessionId, $selectedStoredSessionId, $workspaceIsPage, $routeOverlayOpen, ...visibleChatStores()],
    (focused, selected) => `${transcriptShowing(focused)}:${transcriptShowing(selected)}`
  ).listen(readChatsInView)
  // Fronting a tab opens its chat as selecting one does.
  $focusedStoredSessionId.listen(openChat)
  holdOpenReads(openChat)
}
