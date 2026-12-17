import type { SessionMemorySnapshotResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { startSimplifiedAgentSession } from '@/app/chat/sidebar/simplified-new-session-model'
import { useContextInvalidationGeneration } from '@/app/shell/hooks/use-context-breakdown'
import { $focusedAgentOwner, type FocusedAgentOwner } from '@/store/focused-agent'
import { newSessionInAgent, newSessionInProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedRuntimeId } from '@/store/session-states'
import { $portalShell } from '@/store/shell-variant'

interface MemorySnapshotOptions {
  busy: boolean
  /** The chat's compaction count as this window knows it: a rise rebuilt its prompt (and the
   *  memory block in it), so the receipt refetches like the context breakdown does. */
  compressions?: number
  enabled: boolean
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
  sessionId: null | string
}

/** `unsupported` = the gateway predates `session.memory_snapshot`: the panel hides the section
 *  instead of claiming anything about this chat's memory. */
export type MemorySnapshotStatus = 'error' | 'idle' | 'loading' | 'ready' | 'unsupported'

export interface MemorySnapshotState {
  /** The agent owning the chat the receipt describes: the one its fresh chat goes to. */
  owner?: FocusedAgentOwner | null
  /** Re-reads the receipt for the same chat (the popover opening): memory on disk can change while
   *  the chat sits idle. The previous answer stays up until the new one lands; no-op while a read
   *  is already pending, the gateway lacks the method, or a turn is running (its end refetches). */
  refresh?: () => void
  /** The chat the snapshot describes, so an action can check it still matches the focused chat. */
  sessionId: null | string
  snapshot: SessionMemorySnapshotResult | null
  status: MemorySnapshotStatus
}

const ownerKey = (owner: FocusedAgentOwner | null | undefined): null | string =>
  owner ? `${owner.connectionId}::${owner.profile}` : null

/** The runtime id the statusbar describes right now, read from the stores rather than a render, so a
 *  click landing after focus moved but before the popover re-rendered is judged against live focus. */
function liveFocusedRuntimeId(): null | string {
  const focused = $focusedStoredSessionId.get()

  return !focused || focused === $selectedStoredSessionId.get()
    ? $activeSessionId.get()
    : ($focusedRuntimeId.get() ?? null)
}

/** The receipt's "start a new chat": a new draft owned by the agent whose chat the receipt describes
 *  (the agent whose current memory it compared against), never whichever agent the sidebar row or an
 *  older new-chat pin would pick. It opens an empty draft and touches nothing in the chat the user
 *  leaves, so nothing typed or sent there is resent or lost. Refuses when the live focus is no longer
 *  that chat under that owner (focus moved while the popover was open). */
export function startFreshChatForMemory(target: string, owner: FocusedAgentOwner | null | undefined): boolean {
  if (!target || !owner || target !== liveFocusedRuntimeId() || ownerKey(owner) !== ownerKey($focusedAgentOwner.get())) {
    return false
  }

  if ($portalShell.get()) {
    // The redesigned sidebar's own New-chat command for this agent (scope, open intent, project).
    startSimplifiedAgentSession(owner)
  } else if (owner.connectionId) {
    newSessionInAgent({ connectionId: owner.connectionId, profile: owner.profile })
  } else {
    newSessionInProfile(owner.profile)
  }

  return true
}

function isMethodNotFound(error: unknown): boolean {
  const record = error as { code?: unknown; message?: unknown } | null

  if (record?.code === -32601) {
    return true
  }

  const message = typeof record?.message === 'string' ? record.message.toLowerCase() : ''

  return message.includes('method not found') || message.includes('unknown method')
}

/** The focused chat's memory receipt: which built-in memory (agent notes, user profile) its prompt
 *  loaded, against what a new chat would load now. Content-free counts and fingerprints only.
 *
 *  Refetched when the focused chat or the agent owning it changes, when a turn ends, when its
 *  prompt is rebuilt outside a turn (compression or reclaim: `invalidateContextBreakdown`, or a rise
 *  in `compressions`), and on `refresh` (the popover opening while idle). Held keyed by chat, owner
 *  and that revision: any change hands out nothing until the matching answer lands, and a late
 *  answer for anything else is dropped. */
export function useMemorySnapshot({
  busy,
  compressions,
  enabled,
  requestGateway,
  sessionId
}: MemorySnapshotOptions): MemorySnapshotState {
  const owner = useStore($focusedAgentOwner)
  const focusedOwnerKey = ownerKey(owner)
  const generation = useContextInvalidationGeneration(sessionId)
  // An ambiguous owner fails closed: no receipt, so no action that could open another agent's chat.
  const key =
    enabled && sessionId && focusedOwnerKey ? `${sessionId}\n${focusedOwnerKey}\n${generation}:${compressions ?? 0}` : null

  const [fetched, setFetched] = useState<{
    key: string
    refreshTick: number
    snapshot: SessionMemorySnapshotResult | null
    status: MemorySnapshotStatus
  } | null>(null)

  const [refreshTick, setRefreshTick] = useState(0)

  useEffect(() => {
    if (!key || !sessionId || busy) {
      return
    }

    let cancelled = false

    setFetched(current => (current?.key === key ? current : { key, refreshTick, snapshot: null, status: 'loading' }))

    void requestGateway<SessionMemorySnapshotResult>('session.memory_snapshot', { session_id: sessionId })
      .then(snapshot => {
        if (!cancelled) {
          // A payload without scopes is not a receipt (a different handler answered): show nothing
          // about this chat's memory rather than guess.
          const valid = Array.isArray(snapshot?.scopes) && (snapshot.state === 'known' || snapshot.state === 'unknown')

          setFetched({ key, refreshTick, snapshot: valid ? snapshot : null, status: valid ? 'ready' : 'error' })
        }
      })
      .catch(error => {
        if (!cancelled) {
          setFetched({ key, refreshTick, snapshot: null, status: isMethodNotFound(error) ? 'unsupported' : 'error' })
        }
      })

    return () => {
      cancelled = true
    }
  }, [busy, key, refreshTick, requestGateway, sessionId])

  const current = key && fetched?.key === key ? fetched : null
  const snapshot = current?.snapshot ?? null
  const status: MemorySnapshotStatus = current?.status ?? (key ? 'loading' : 'idle')

  // Read by `refresh` at call time, so its identity stays stable (the popover refreshes on mount).
  const refreshable = useRef(false)

  useLayoutEffect(() => {
    refreshable.current = !busy && current?.refreshTick === refreshTick && (status === 'ready' || status === 'error')
  })

  const refresh = useCallback(() => {
    if (refreshable.current) {
      setRefreshTick(tick => tick + 1)
    }
  }, [])

  return useMemo(() => ({ owner, refresh, sessionId, snapshot, status }), [owner, refresh, sessionId, snapshot, status])
}
