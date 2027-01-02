import { type ComponentProps, useMemo } from 'react'

import type { SessionInfo } from '@/hermes'
import { useStoresSelector } from '@/lib/use-session-slice'
import { sessionMatchesStoredId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $groupChatInFront } from '@/store/workspace-focus'

import { groupPortalBranches } from './portal/portal-branch-groups'
import { FOCUSED_ELSEWHERE, SimplifiedSessionList } from './simplified-session-list'

type FocusedSessionListProps = Omit<ComponentProps<typeof SimplifiedSessionList>, 'activeSessionId'>

function holds(rows: readonly SessionInfo[] | undefined, id: string): boolean {
  return Boolean(rows?.some(row => sessionMatchesStoredId(row, id)))
}

/** A session list that reads the focused chat itself, narrowed to its own rows: a click re-renders
 *  the list it left and the list it lands in, never every agent's list in the sidebar. */
export function FocusedSessionList(props: FocusedSessionListProps) {
  // While searching, a list also shows the parents it pulled in for a matching branch; only those
  // count, not the whole context pool every list is handed.
  const contextParents = useMemo(
    () =>
      props.searching && props.contextSessions?.length
        ? groupPortalBranches(props.sessions, { contextSessions: props.contextSessions, searching: true })
            .filter(cluster => cluster.searchContextParent)
            .map(cluster => cluster.parent)
        : undefined,
    [props.contextSessions, props.searching, props.sessions]
  )

  // Focus stays on the chat worked in before a group chat, but the group chat is what is on screen.
  const activeSessionId = useStoresSelector([$focusedStoredSessionId, $groupChatInFront], () => {
    const id = $focusedStoredSessionId.get()
    const listed = id === null || holds(props.sessions, id) || holds(contextParents, id)

    return listed && !$groupChatInFront.get() ? id : FOCUSED_ELSEWHERE
  })

  return <SimplifiedSessionList {...props} activeSessionId={activeSessionId} />
}
