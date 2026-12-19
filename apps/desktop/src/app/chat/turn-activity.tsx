import { useStore } from '@nanostores/react'
import { atom, type WritableAtom } from 'nanostores'
import { createContext, type PropsWithChildren, useContext, useState } from 'react'

import { SCAFFOLD_META_CLASS } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { fmtAge } from '@/lib/activity-age'

import { useSessionView } from './session-view'

interface TurnActivity {
  sessionId: string
  turn: number | null
  startedAt?: number
  updatedAt?: number
  currentTool?: string
}

// One snapshot per mounted chat, never a global "most recent" worker. The
// composer already reads the owner roster; only the visible timers subscribe.
export const TurnActivityContext = createContext<WritableAtom<TurnActivity | null> | null>(null)
const empty = atom(null)

export function TurnActivityProvider({ children }: PropsWithChildren) {
  const [activity] = useState(() => atom<TurnActivity | null>(null))

  return <TurnActivityContext.Provider value={activity}>{children}</TurnActivityContext.Provider>
}

export function useTurnActivity() {
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const turn = useStore(view.$turnStartedAt)
  const busy = useStore(view.$busy)
  const activity = useStore(useContext(TurnActivityContext) ?? empty)

  return busy && activity?.sessionId === sessionId && activity.turn === turn ? activity : null
}

/** Render with the row's existing tick, not another clock or live announcement. */
export function ActivityAge({ updatedAt }: { updatedAt?: number }) {
  const { t } = useI18n()

  return updatedAt ? (
    <span aria-live="off" className={SCAFFOLD_META_CLASS}>
      {t.agents.updatedAgo(fmtAge(updatedAt, Date.now(), t.agents))}
    </span>
  ) : null
}
