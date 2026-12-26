import {
  $selectedStoredSessionId,
  $sessions,
  commitWorkspaceCwdForSelectedSession,
  sessionMatchesStoredId
} from '@/store/session'

/** Follow a Move-to-project re-home in the live workspace — but only when the
 *  moved chat is the one on screen. The move handlers patch the `$sessions`
 *  row, which regroups the sidebar, but the status bar and composer read the
 *  live `$currentCwd`; without this the bottom of the screen keeps showing
 *  the pre-move folder until the chat is reopened. Background chats must not
 *  rehome the foreground workspace. */
export const followMovedSessionCwd = (sessionId: string, cwd: string): void => {
  const selected = $selectedStoredSessionId.get() ?? null

  if (!selected || !cwd.trim()) {
    return
  }

  const row = $sessions.get().find(s => sessionMatchesStoredId(s, selected))

  if (!row || !(row.id === sessionId || sessionMatchesStoredId(row, sessionId))) {
    return
  }

  commitWorkspaceCwdForSelectedSession(cwd.trim())
}
