import { useStoreSelector } from '@/lib/use-session-slice'
import { $sessions, sessionMatchesStoredId } from '@/store/session'

/**
 * The focused session's stored row scalars: its cold/fallback start time and
 * cwd, and the gateway it runs on (a Connections-tagged row names its gateway;
 * an untagged one is the window's primary, which decides whether the OS file
 * manager on this computer can show its workspace at all). Each is selected on
 * its own, so a session-list write (title updates, poll refreshes, archives)
 * re-renders the statusbar only when one of these answers flips.
 */
/**
 * Whether a focused row runs on another gateway than the one in front, whose
 * filesystem the folder picker browses and whose projects the menu lists. A row
 * tagged with the front gateway's own id is that gateway's: a Webapp tab tags
 * every listed row `local`, the id of the gateway serving it.
 */
export function rowOnOtherGateway(rowConnectionId: string, frontConnectionId: null | string | undefined): boolean {
  return Boolean(rowConnectionId) && rowConnectionId !== (frontConnectionId?.trim() || '')
}

export function useFocusedSessionRow(focusedStoredSessionId: null | string) {
  const row = (sessions: ReturnType<typeof $sessions.get>) =>
    focusedStoredSessionId ? sessions.find(s => sessionMatchesStoredId(s, focusedStoredSessionId)) : undefined

  return {
    focusedRowConnectionId: useStoreSelector($sessions, sessions => row(sessions)?.connection_id?.trim() || ''),
    focusedRowCwd: useStoreSelector($sessions, sessions => row(sessions)?.cwd?.trim() || ''),
    focusedRowStartedAt: useStoreSelector($sessions, sessions => row(sessions)?.started_at ?? null)
  }
}
