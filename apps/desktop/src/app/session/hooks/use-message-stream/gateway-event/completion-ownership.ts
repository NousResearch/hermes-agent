import { type GatewayEvent, registryBackendScopeKey } from '@hermes/shared'

import type { GatewayEventPayload } from '@/lib/chat-messages'

/**
 * Per (backend, session, replay epoch) sequence cursor. `run` counts observed
 * counter resets; `completed` holds the completions this run already admitted.
 */
export type ToolSequenceRuns = Map<string, { completed: Set<string>; high: number; run: number }>

// Bounds one run's ledger; the oldest identity is evicted first.
const COMPLETED_PER_RUN = 1024

/** Advance the scope's cursor; a `message.start` at/below its high-water mark opens a new run. */
function advanceCursor(runs: ToolSequenceRuns, event: GatewayEvent, sessionId: string, seq: number) {
  const scope = JSON.stringify([
    registryBackendScopeKey(event.connectionId ?? null, event.profile ?? null),
    sessionId,
    event.replay_epoch ?? event.replayEpoch ?? null
  ])

  const cursor = runs.get(scope)

  if (!cursor) {
    const opened = { completed: new Set<string>(), high: seq, run: 0 }
    runs.set(scope, opened)

    return opened
  }

  if (event.type === 'message.start' && seq <= cursor.high) {
    cursor.run += 1
    cursor.high = seq
    cursor.completed.clear()
  } else {
    cursor.high = Math.max(cursor.high, seq)
  }

  return cursor
}

/**
 * Whether this sequenced live `tool.complete` was already admitted, so a
 * delayed copy cannot complete a newer pending occurrence that reuses the same
 * tool ID. The ledger lives here, not on the tool part, because a settled turn
 * is rebuilt from history and history carries no live event identity. The
 * backend restarts a session's counter at 1 when the session leaves its replay
 * ring, so only an observed `message.start` at/below the high-water mark opens
 * a new run (retiring the old run's identities, which no later event can
 * produce); an old completion never does.
 */
export function isOwnedCompletion(
  runs: ToolSequenceRuns,
  event: GatewayEvent,
  payload: GatewayEventPayload | undefined,
  sessionId: null | string
): boolean {
  const seq = event.seq

  if (!sessionId || typeof seq !== 'number' || !Number.isFinite(seq)) {
    return false
  }

  const cursor = advanceCursor(runs, event, sessionId, seq)
  const toolId = payload?.tool_id || payload?.tool_call_id || payload?.id

  if (event.type !== 'tool.complete' || !toolId) {
    return false
  }

  const key = JSON.stringify([
    event.authority_epoch ?? null,
    event.execution_generation ?? null,
    event.admission_id ?? null,
    seq,
    toolId
  ])

  if (cursor.completed.has(key)) {
    return true
  }

  cursor.completed.add(key)

  if (cursor.completed.size > COMPLETED_PER_RUN) {
    cursor.completed.delete(cursor.completed.values().next().value ?? key)
  }

  return false
}
