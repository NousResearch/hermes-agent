import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect, useMemo, useRef, useState } from 'react'

import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import type { ClientSessionState } from '@/app/types'
import { DelegateCard } from '@/components/assistant-ui/tool/delegate'
import { useI18n } from '@/i18n'
import type { ChatMessage, ChatMessagePart } from '@/lib/chat-messages'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $shownDelegation } from '@/store/shown-delegation'

type DelegateCall = Extract<ChatMessagePart, { type: 'tool-call' }>

/** Calls listed before "Show all": a long chat may hold dozens, and its routines and files sit below. */
const LISTED = 5
const NO_CALLS: readonly DelegateCall[] = []

/** The live chat behind the focused pane, which may be a split pane rather than the window's main chat. */
function runtimeOf(focusedId: null | string): null | string {
  if (!focusedId || focusedId === $selectedStoredSessionId.get()) {
    return $activeSessionId.get()
  }

  const states = $sessionStates.get()

  return Object.keys(states).find(id => states[id]?.storedSessionId === focusedId) ?? null
}

/** Reads one chat's delegations, newest first. Messages change with every streamed word; the same list
 *  comes back until a delegation itself changes. */
function callReader(runtimeId: null | string) {
  let messages: readonly ChatMessage[] | undefined
  let calls = NO_CALLS

  return (states: Record<string, ClientSessionState>): readonly DelegateCall[] => {
    const current = runtimeId ? states[runtimeId]?.messages : undefined

    if (current === messages) {
      return calls
    }

    messages = current

    const next = (current ?? [])
      .flatMap(message => message.parts)
      .filter((part): part is DelegateCall => part.type === 'tool-call' && part.toolName === 'delegate_task')
      .toReversed()

    const same =
      next.length === calls.length &&
      next.every((call, index) => {
        const known = calls[index]

        return call.toolCallId === known?.toolCallId && call.args === known.args && call.result === known.result
      })

    calls = same ? calls : next

    return calls
  }
}

/** The subagents of the chat in front: each delegation with its live lines, newest first. */
export function OverviewSubagents({ focusedId }: { focusedId: null | string }) {
  const { t } = useI18n()
  const runtimeId = useStoresSelector([$sessionStates, $activeSessionId, $selectedStoredSessionId], () =>
    runtimeOf(focusedId)
  )
  const read = useMemo(() => callReader(runtimeId), [runtimeId])
  const calls = useStoreSelector($sessionStates, read)
  const shown = useStore($shownDelegation)
  const [all, setAll] = useState(false)
  const shownRef = useRef<HTMLDivElement>(null)

  const view = useMemo(
    (): SessionView => ({ ...PRIMARY_SESSION_VIEW, $runtimeId: atom(runtimeId), $storedId: atom(focusedId) }),
    [focusedId, runtimeId]
  )

  useEffect(() => {
    if (shown) {
      shownRef.current?.scrollIntoView({ block: 'nearest' })
    }
  }, [shown])

  if (calls.length === 0) {
    return null
  }

  const listed = all ? calls : calls.filter((call, index) => index < LISTED || call.toolCallId === shown?.toolCallId)

  return (
    <SessionViewProvider value={view}>
      <section className="portal-overview-section" data-section="subagents">
        {listed.map(call => (
          <div
            className="portal-overview-delegation"
            key={call.toolCallId}
            ref={call.toolCallId === shown?.toolCallId ? shownRef : undefined}
          >
            <DelegateCard
              args={call.args}
              defaultOpen={call === calls[0]}
              result={call.result}
              toolCallId={call.toolCallId}
            />
          </div>
        ))}
        {listed.length < calls.length && (
          <button className="portal-overview-heading-link" onClick={() => setAll(true)} type="button">
            {t.assistant.tool.showAllOutput}
          </button>
        )}
      </section>
    </SessionViewProvider>
  )
}
