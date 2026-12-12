import type { ComponentProps } from 'react'

import type { SessionInfo } from '@/hermes'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $focusedStoredSessionId } from '@/store/session-focus'

import { SimplifiedSessionList } from './simplified-session-list'

/** Stands for "a chat outside this list is focused": no row's id, and not the draft's null. */
const FOCUSED_ELSEWHERE = '\u0000focused-elsewhere'

type FocusedSessionListProps = Omit<ComponentProps<typeof SimplifiedSessionList>, 'activeSessionId'>

function holds(rows: readonly SessionInfo[] | undefined, id: string): boolean {
  return Boolean(rows?.some(row => row.id === id))
}

/** A session list that reads the focused chat itself, narrowed to its own rows: a click re-renders
 *  the list it left and the list it lands in, never every agent's list in the sidebar. */
export function FocusedSessionList(props: FocusedSessionListProps) {
  const activeSessionId = useStoreSelector($focusedStoredSessionId, id =>
    id === null || holds(props.sessions, id) || (props.searching && holds(props.contextSessions, id))
      ? id
      : FOCUSED_ELSEWHERE
  )

  return <SimplifiedSessionList {...props} activeSessionId={activeSessionId} />
}
