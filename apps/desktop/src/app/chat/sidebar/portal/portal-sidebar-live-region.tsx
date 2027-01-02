import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import type { SessionInfo } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { $interfaceMode, type InterfaceMode } from '@/store/interface-mode'
import { sessionApprovalStackSize } from '@/store/prompts'
import { sessionMatchesStoredId } from '@/store/session'
import { $sessionDotStateById, type SessionDotState } from '@/store/session-dot-state'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'

type RowCopy = Translations['sidebar']['row']

/** HADESK-284 § 6: announce ONLY state changes — reply ready (with count), all tasks done,
 *  and needs input. Never letters, ticks, or count decrements in between. */
export function resolveSidebarAnnouncement(
  prev: SessionDotState | undefined,
  next: SessionDotState,
  title: string,
  activeSubagents: number,
  mode: InterfaceMode,
  r: RowCopy
): string | null {
  if (!prev || prev === next) {
    return null
  }

  if ((prev === 'working' || prev === 'stalled') && next === 'delegating' && activeSubagents > 0) {
    const stateText =
      mode === 'simple' ? r.srDelegatingSimple(activeSubagents) : r.srDelegatingAdvanced(activeSubagents)

    return `${title}: ${stateText}`
  }

  if (prev === 'delegating' && (next === 'unread' || next === 'idle')) {
    const stateText = mode === 'simple' ? r.srAllTasksDoneSimple : r.srAllTasksDoneAdvanced

    return `${title}: ${stateText}`
  }

  if (next === 'needs-input') {
    return `${title}: ${r.needsInput}`
  }

  return null
}

/** An open chat's approval stack has its own live region that speaks a card's arrival with who asks
 *  and for what. Announcing the same arrival here too would make a screen reader say it twice. */
function approvalSpokenOnScreen(session: SessionInfo): boolean {
  return queryAllVisible<HTMLElement>('[data-approval-stack][data-stored-session-id]').some(
    stack =>
      sessionMatchesStoredId(session, stack.dataset.storedSessionId ?? '') &&
      !stack.closest('[inert],[aria-hidden="true"]') &&
      sessionApprovalStackSize(stack.dataset.sessionId ?? null).get() > 0
  )
}

interface Announcement {
  seq: number
  /** Chats that now need input, read first. */
  urgent: readonly string[]
  rest: readonly string[]
}

/** One polite live region for the whole sidebar (HADESK-284 § 6). Each announcement mounts a fresh
 *  node, so a chat that asks for input again with the same words is announced again. Chats that
 *  change before the region renders again share one announcement, so none replaces another. */
export function PortalSidebarLiveRegion({ sessions }: { sessions: readonly SessionInfo[] }) {
  const { t } = useI18n()
  const [announcement, setAnnouncement] = useState<Announcement | null>(null)
  const renderedSeq = useRef(0)

  useLayoutEffect(() => {
    renderedSeq.current = announcement?.seq ?? 0
  }, [announcement])

  useEffect(() => {
    const initialDots = $sessionDotStateById.get()
    let previous = new Map<string, SessionDotState>()

    for (const session of sessions) {
      previous.set(session.id, initialDots[session.id] ?? 'idle')
    }

    return $sessionDotStateById.listen(dots => {
      const summaries = $sessionSubagentSummaryById.get()
      const mode = $interfaceMode.get()
      const nextMap = new Map<string, SessionDotState>()
      const urgent: string[] = []
      const rest: string[] = []

      for (const session of sessions) {
        const currentState = dots[session.id] ?? 'idle'
        nextMap.set(session.id, currentState)

        const candidate = resolveSidebarAnnouncement(
          previous.get(session.id),
          currentState,
          sessionTitle(session),
          summaries[session.id]?.activeCount ?? 0,
          mode,
          t.sidebar.row
        )

        if (candidate && !(currentState === 'needs-input' && approvalSpokenOnScreen(session))) {
          ;(currentState === 'needs-input' ? urgent : rest).push(candidate)
        }
      }

      previous = nextMap

      if (urgent.length + rest.length === 0) {
        return
      }

      setAnnouncement(current =>
        current && current.seq > renderedSeq.current
          ? { seq: current.seq, urgent: [...current.urgent, ...urgent], rest: [...current.rest, ...rest] }
          : { seq: (current?.seq ?? 0) + 1, urgent, rest }
      )
    })
  }, [sessions, t.sidebar.row])

  return (
    <div aria-atomic="true" aria-live="polite" className="sr-only" data-slot="sidebar-live-region">
      {announcement && (
        <div key={announcement.seq}>
          {[...announcement.urgent, ...announcement.rest].map((text, index) => (
            <p key={index}>{text}</p>
          ))}
        </div>
      )}
    </div>
  )
}
