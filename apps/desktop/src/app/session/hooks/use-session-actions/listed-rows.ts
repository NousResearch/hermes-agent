/** Finding, dropping and restoring a chat's row in the three sidebar lists. */
import { isMessagingSource, normalizeSessionSource } from '@/lib/session-source'
import { restoreCoveredRow } from '@/store/covered-session-rows'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  sessionMatchesStoredId,
  setCronSessions,
  setMessagingSessions,
  setSessions,
  setUnlistedSessionOwnerRows
} from '@/store/session'
import { isOtherCopy } from '@/store/session-copy'
import type { SessionInfo } from '@/types/hermes'

export type ListedSessionSlice = 'cron' | 'messaging' | 'sessions'

/** Rows of the chat `storedSessionId`; with `copy`, not those of another machine's chat with that id. */
export const isRowOfChat = (storedSessionId: string, copy?: SessionInfo) => (row: SessionInfo) =>
  sessionMatchesStoredId(row, storedSessionId) && !(copy && isOtherCopy(row, copy))

export function findListedSession(
  storedSessionId: string,
  copy?: SessionInfo
): { session: SessionInfo; slice: ListedSessionSlice } | undefined {
  const match = isRowOfChat(storedSessionId, copy)
  const fromMessaging = $messagingSessions.get().find(match)

  if (fromMessaging) {
    return { session: fromMessaging, slice: 'messaging' }
  }

  const fromCron = $cronSessions.get().find(match)

  if (fromCron) {
    return { session: fromCron, slice: 'cron' }
  }

  const fromSessions = $sessions.get().find(match)

  if (fromSessions) {
    return { session: fromSessions, slice: 'sessions' }
  }

  return undefined
}

export function dropListedSession(storedSessionId: string, copy?: SessionInfo): void {
  const dropped = isRowOfChat(storedSessionId, copy)
  const keep = (session: SessionInfo) => !dropped(session)

  setSessions(prev => prev.filter(keep))
  setMessagingSessions(prev => prev.filter(keep))
  setCronSessions(prev => prev.filter(keep))
  setUnlistedSessionOwnerRows(prev => prev.filter(keep))
}

export function listedSliceTarget(session: SessionInfo): ListedSessionSlice {
  return isMessagingSource(session.source)
    ? 'messaging'
    : normalizeSessionSource(session.source) === 'cron'
      ? 'cron'
      : 'sessions'
}

export function restoreListedSession(session: SessionInfo, slice?: ListedSessionSlice): void {
  const target: ListedSessionSlice = slice ?? listedSliceTarget(session)

  const replaced = isRowOfChat(session.id, session)
  const prepend = (prev: SessionInfo[]) => [session, ...prev.filter(existing => !replaced(existing))]

  restoreCoveredRow(target === 'sessions' ? 'recents' : target, session)

  if (target === 'messaging') {
    setMessagingSessions(prepend)

    return
  }

  if (target === 'cron') {
    setCronSessions(prepend)

    return
  }

  setSessions(prepend)
}
