import type { GatewayEvent } from '@hermes/shared'
import { atom, type WritableAtom } from 'nanostores'

export interface ToolArgumentStreamCall {
  aborted: boolean
  argumentsText: string
  callId: null | string
  callIndex: number | null
  callKey: string
  pluginId: string
  final: boolean
  lastSeq: number | null
  offset: number
  running: boolean
  toolName: string
  turnId: string
}

export type ToolArgumentStreamCalls = Readonly<Record<string, ToolArgumentStreamCall>>

const stores = new Map<string, WritableAtom<ToolArgumentStreamCalls>>()
const MAX_CACHED_SESSION_STORES = 64

/** A session-local store keeps unrelated open chats from waking on every argument fragment. */
export function toolArgumentsForSession(sessionId: string): WritableAtom<ToolArgumentStreamCalls> {
  let store = stores.get(sessionId)

  if (!store) {
    store = atom<ToolArgumentStreamCalls>({})
    stores.set(sessionId, store)
  }

  // Retain a bounded cache. Only empty stores can be evicted; active streams
  // continue notifying their mounted transcript component.
  if (stores.size > MAX_CACHED_SESSION_STORES) {
    for (const [key, candidate] of stores) {
      if (key !== sessionId && Object.keys(candidate.get()).length === 0) {
        stores.delete(key)
        if (stores.size <= MAX_CACHED_SESSION_STORES) {
          break
        }
      }
    }
  }

  return store
}

type ToolArgumentsPayload = NonNullable<GatewayEvent<'tool.arguments.delta'>['payload']>

function isUsablePayload(payload: ToolArgumentsPayload | undefined): payload is ToolArgumentsPayload {
  return Boolean(payload && payload.call_key && payload.tool_name && payload.plugin_id)
}

/** A replayed frame (seq at or below the last applied one) must not be applied twice. */
function isReplayedSeq(seq: unknown, current: ToolArgumentStreamCall | undefined): boolean {
  return typeof seq === 'number' && current?.lastSeq !== null && current?.lastSeq !== undefined && seq <= current.lastSeq
}

function nextToolArgumentCall(
  event: GatewayEvent<'tool.arguments.delta'>,
  payload: ToolArgumentsPayload,
  current: ToolArgumentStreamCall | undefined
): ToolArgumentStreamCall {
  const offset = current?.offset ?? 0
  const fragment = typeof payload.fragment === 'string' ? payload.fragment : ''
  const final = Boolean(payload.final)
  const seq = typeof event.seq === 'number' ? event.seq : current?.lastSeq ?? null

  return {
    aborted: Boolean(payload.aborted),
    argumentsText: (current?.argumentsText ?? '') + fragment,
    callId: payload.call_id ?? current?.callId ?? null,
    callIndex: payload.call_index ?? current?.callIndex ?? null,
    callKey: payload.call_key,
    pluginId: payload.plugin_id,
    final,
    lastSeq: seq,
    offset: offset + fragment.length,
    running: !final && !payload.aborted,
    toolName: payload.tool_name,
    turnId: payload.turn_id
  }
}

/** Append one ordered gateway fragment, ignoring replay duplicates and offset gaps. */
export function applyToolArgumentsDelta(
  sessionId: string,
  event: GatewayEvent<'tool.arguments.delta'>
): boolean {
  const payload = event.payload

  if (!sessionId || !isUsablePayload(payload)) {
    return false
  }

  const store = toolArgumentsForSession(sessionId)
  const currentMap = store.get()
  const existing = currentMap[payload.call_key]
  const current = existing?.turnId === payload.turn_id ? existing : undefined

  if (current?.final || isReplayedSeq(event.seq, current) || payload.offset !== (current?.offset ?? 0)) {
    return false
  }

  store.set({ ...currentMap, [payload.call_key]: nextToolArgumentCall(event, payload, current) })

  return true
}

export function clearToolArgumentCall(sessionId: string, callId: string): void {
  if (!sessionId || !callId) {
    return
  }

  const store = stores.get(sessionId)
  if (!store) {
    return
  }

  const current = store.get()
  const next = Object.fromEntries(Object.entries(current).filter(([, call]) => call.callId !== callId))

  if (Object.keys(next).length !== Object.keys(current).length) {
    store.set(next)
  }
}

export function clearToolArgumentsForSession(sessionId: string): void {
  const store = stores.get(sessionId)

  if (store && Object.keys(store.get()).length > 0) {
    store.set({})
  }
}
