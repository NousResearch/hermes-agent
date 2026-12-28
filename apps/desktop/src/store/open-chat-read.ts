/**
 * Keeps the chat in front of the user read on its gateway, so their other devices agree (#171466).
 *
 * Opening a chat stamps the shared watermark once (`clearUnreadOnOpen`). A reply that lands while the
 * chat is on screen moves past that stamp, and only this window knows it was seen.
 */
import { $cronSessions, $messagingSessions, $sessions, sessionMatchesStoredId } from './session'
import { $focusedStoredSessionId } from './session-focus'
import { $workingSessionIds } from './session-states'
import { isFocusedChat } from './session-unread'
import { $listedRows, clearUnreadOnOpen, keepOpenChatRead } from './session-unread-remote'
import { isBrowserWindow, isSecondaryWindow } from './windows'

/** Only a window in front of the user reads for the other devices: a reply that lands while they are
 *  away from this one stays unread on their phone. */
function keepFocusedChatRead(): void {
  if (!$focusedStoredSessionId.get() || document.visibilityState !== 'visible' || !document.hasFocus()) {
    return
  }

  keepOpenChatRead(
    row =>
      isFocusedChat(row) &&
      // A running turn stores a message per step: one write when it ends covers them.
      !$workingSessionIds.get().some(working => sessionMatchesStoredId(row, working))
  )
}

/** Call once per window. One window writes, as with the persisted unread records (session-unread.ts). */
export function watchOpenChatRead(): void {
  if (isSecondaryWindow() || isBrowserWindow()) {
    return
  }

  for (const rows of [$sessions, $cronSessions, $messagingSessions]) {
    rows.listen(keepFocusedChatRead)
  }

  $listedRows.listen(keepFocusedChatRead)
  $workingSessionIds.listen(keepFocusedChatRead)
  window.addEventListener('focus', keepFocusedChatRead)
  document.addEventListener('visibilitychange', keepFocusedChatRead)
  // Fronting a tab opens its chat as selecting one does.
  $focusedStoredSessionId.listen(id => id && void clearUnreadOnOpen(id))
}
