import type { SessionMemorySnapshotResult } from '@hermes/shared'
import { useEffect, useMemo, useState } from 'react'

import { requestFreshSession } from '@/store/profile'
import { requestSimplifiedNewSession } from '@/store/simplified-new-session'

interface MemorySnapshotOptions {
  busy: boolean
  enabled: boolean
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
  sessionId: null | string
}

/** `unsupported` = the gateway predates `session.memory_snapshot`: the panel hides the section
 *  instead of claiming anything about this chat's memory. */
export type MemorySnapshotStatus = 'error' | 'idle' | 'loading' | 'ready' | 'unsupported'

export interface MemorySnapshotState {
  /** The chat the snapshot describes, so an action can check it still matches the focused chat. */
  sessionId: null | string
  snapshot: SessionMemorySnapshotResult | null
  status: MemorySnapshotStatus
}

/** The receipt's "start a new chat": the app's own New-chat command (the redesigned sidebar's row
 *  when mounted, else the plain fresh draft). It opens an empty draft and touches nothing in the
 *  chat the user leaves, so nothing typed or sent there is resent. Refuses when the chat the receipt
 *  describes is no longer the focused one (focus moved while the popover was open). */
export function startFreshChatForMemory(target: string, focused: null | string): boolean {
  if (!target || target !== focused) {
    return false
  }

  if (!requestSimplifiedNewSession()) {
    requestFreshSession()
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
 *  Refetched when the focused chat changes and when a turn ends (a turn can rebuild the prompt at a
 *  compression boundary, and the agent may have written memory). Held keyed by the chat it
 *  describes: switching chats hands out nothing until the new chat's answer lands, and a late
 *  answer for the chat the user left is dropped. */
export function useMemorySnapshot({ busy, enabled, requestGateway, sessionId }: MemorySnapshotOptions): MemorySnapshotState {
  const [fetched, setFetched] = useState<{
    sessionId: string
    snapshot: SessionMemorySnapshotResult | null
    status: MemorySnapshotStatus
  } | null>(null)

  useEffect(() => {
    if (!enabled || !sessionId || busy) {
      return
    }

    let cancelled = false

    setFetched(current => (current?.sessionId === sessionId ? current : { sessionId, snapshot: null, status: 'loading' }))

    void requestGateway<SessionMemorySnapshotResult>('session.memory_snapshot', { session_id: sessionId })
      .then(snapshot => {
        if (!cancelled) {
          // A payload without scopes is not a receipt (a different handler answered): show nothing
          // about this chat's memory rather than guess.
          const valid = Array.isArray(snapshot?.scopes) && (snapshot.state === 'known' || snapshot.state === 'unknown')

          setFetched({ sessionId, snapshot: valid ? snapshot : null, status: valid ? 'ready' : 'error' })
        }
      })
      .catch(error => {
        if (!cancelled) {
          setFetched({ sessionId, snapshot: null, status: isMethodNotFound(error) ? 'unsupported' : 'error' })
        }
      })

    return () => {
      cancelled = true
    }
  }, [busy, enabled, requestGateway, sessionId])

  const current = enabled && sessionId && fetched?.sessionId === sessionId ? fetched : null
  const idle = !enabled || !sessionId
  const snapshot = current?.snapshot ?? null
  const status: MemorySnapshotStatus = current?.status ?? (idle ? 'idle' : 'loading')

  return useMemo(() => ({ sessionId, snapshot, status }), [sessionId, snapshot, status])
}
