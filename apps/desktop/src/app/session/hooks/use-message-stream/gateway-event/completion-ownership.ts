import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'

import type { GatewayEventPayload } from '@/lib/chat-messages'

import type { GatewayEventDeps } from './types'

/** Per (backend, session, replay epoch) sequence cursor; `run` counts observed counter resets. */
export type ToolSequenceRuns = Map<string, { high: number; run: number }>

export interface CompletionOwnership {
  /** Scoped identity of this sequenced `tool.complete`, stored on the occurrence it completes. */
  key?: string
  /** A loaded occurrence already applied this exact completion; drop the copy. */
  owned: boolean
}

const UNOWNED: CompletionOwnership = { owned: false }

/**
 * Identify a sequenced live `tool.complete` so a delayed copy cannot complete a
 * newer pending occurrence that reuses the same tool ID. The backend restarts a
 * session's counter at 1 when the session leaves its replay ring, so only an
 * observed `message.start` at/below the high-water mark opens a new run; an old
 * completion never does.
 */
export function noteCompletionOwnership(
  runs: ToolSequenceRuns,
  event: GatewayEvent,
  payload: GatewayEventPayload | undefined,
  sessionId: null | string,
  states: GatewayEventDeps['sessionStateByRuntimeIdRef']['current']
): CompletionOwnership {
  const seq = event.seq

  if (!sessionId || typeof seq !== 'number' || !Number.isFinite(seq)) {
    return UNOWNED
  }

  const scope = JSON.stringify([
    registryBackendScopeKey(event.connectionId ?? null, event.profile ?? null),
    sessionId,
    event.replay_epoch ?? event.replayEpoch ?? null
  ])

  const cursor = runs.get(scope)

  if (!cursor) {
    runs.set(scope, { high: seq, run: 0 })
  } else if (event.type === 'message.start' && seq <= cursor.high) {
    cursor.run += 1
    cursor.high = seq
  } else {
    cursor.high = Math.max(cursor.high, seq)
  }

  const toolId = payload?.tool_id || payload?.tool_call_id || payload?.id

  if (event.type !== 'tool.complete' || !toolId) {
    return UNOWNED
  }

  const key = JSON.stringify([
    scope,
    runs.get(scope)?.run ?? 0,
    event.authority_epoch ?? null,
    event.execution_generation ?? null,
    event.admission_id ?? null,
    seq,
    toolId
  ])

  const owned = Boolean(
    states
      .get(sessionId)
      ?.messages.some(message =>
        message.parts.some(part => part.type === 'tool-call' && part.toolCompletionKey === key)
      )
  )

  return { key, owned }
}
