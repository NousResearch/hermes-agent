import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $localAgent,
  $localAgentAsking,
  $localAgentUnread,
  awaitLocalAgent,
  followLocalAgent,
  localAgentBridge,
  type LocalAgentJob,
  type LocalAgentState
} from '@/store/local-agent'

export function useLocalAgent(): LocalAgentState | null {
  useEffect(followLocalAgent, [])

  return useStore($localAgent)
}

/** Whether this app can add an agent here. True while the first answer is on its way. */
export function useLocalAgentOffered(): boolean {
  useEffect(followLocalAgent, [])
  const unread = useStore($localAgentUnread)
  const unavailable = useStoreSelector($localAgent, state => state?.status === 'unavailable')

  return Boolean(localAgentBridge()) && !unread && !unavailable
}

/** Starts work and hears of its success only while the caller stays mounted, unless `detached`. */
export function useLocalAgentJob(
  onDone?: (job: LocalAgentJob) => void,
  detached = false
): (job: LocalAgentJob) => void {
  const [jobs] = useState(() => new Set<() => void>())

  useEffect(() => {
    return () => {
      jobs.forEach(stop => stop())
      jobs.clear()
    }
  }, [jobs])

  return job => {
    jobs.forEach(stop => stop())
    jobs.clear()
    const stop = awaitLocalAgent(job, () => onDone?.(job))

    if (!detached) {
      jobs.add(stop)
    }
  }
}

/** Whether the card is asking to confirm removal. A `detached` card's question outlives it. */
export function useLocalAgentAsking(detached: boolean): [boolean, (asking: boolean) => void] {
  const [own, setOwn] = useState(false)
  const kept = useStore($localAgentAsking)

  return detached ? [kept, asking => $localAgentAsking.set(asking)] : [own, setOwn]
}
