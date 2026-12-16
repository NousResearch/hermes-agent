import type { SessionMemorySnapshotResult } from '@hermes/shared'
import { useEffect, useState } from 'react'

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
          setFetched({ sessionId, snapshot: snapshot ?? null, status: snapshot ? 'ready' : 'error' })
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

  if (!enabled || !sessionId || fetched?.sessionId !== sessionId) {
    return { sessionId, snapshot: null, status: enabled && sessionId ? 'loading' : 'idle' }
  }

  return { sessionId, snapshot: fetched.snapshot, status: fetched.status }
}
