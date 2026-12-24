// @vitest-environment jsdom
import { type GatewayEvent } from '@hermes/shared'
import { afterEach, expect, it, vi } from 'vitest'

import { $subagentsBySession, activeSubagentCount, reconcileSubagentSnapshot } from '@/store/subagents'

import { handleToolEvent } from './tools'
import type { GatewayEventContext } from './types'

// A fan-out wider than its running window: two children run, the rest wait for
// a slot. A roster snapshot that lists only admitted children must not make the
// waiting ones vanish from every count, and a cancellation for a waiting child
// must settle it even when the renderer no longer holds its row.
const sid = 'fanout-session'

function deliver(type: string, payload: Record<string, unknown>) {
  return handleToolEvent({
    event: { type, session_id: sid, seq: 1, payload } as GatewayEvent,
    payload,
    sessionId: sid,
    occurredAt: 1,
    isActiveEvent: false,
    deps: {
      flushQueuedDeltas: vi.fn(),
      nativeSubagentSessionsRef: { current: new Set<string>([sid]) },
      sessionInterrupted: () => false,
      updateSessionState: vi.fn(),
      upsertToolCall: vi.fn()
    }
  } as unknown as GatewayEventContext)
}

const child = (index: number) => ({
  delegation_id: 'deleg-1',
  goal: `task ${index}`,
  subagent_id: `sa-${index}`,
  task_count: 4,
  task_index: index
})

afterEach(() => $subagentsBySession.set({}))

it('keeps waiting children through an admitted-only roster and settles a cancelled one', () => {
  for (const index of [0, 1, 2, 3]) {
    deliver('subagent.spawn_requested', { ...child(index), status: 'queued' })
  }

  deliver('subagent.start', { ...child(0), status: 'running' })
  deliver('subagent.start', { ...child(1), status: 'running' })
  reconcileSubagentSnapshot(sid, [
    { ...child(0), status: 'running', started_at: 1 },
    { ...child(1), status: 'running', started_at: 1 }
  ])

  expect(activeSubagentCount($subagentsBySession.get()[sid] ?? [])).toBe(4)

  deliver('subagent.complete', { ...child(2), status: 'cancelled' })
  // A renderer that lost the row (reload, an older roster) still learns how it ended.
  $subagentsBySession.set({ [sid]: ($subagentsBySession.get()[sid] ?? []).filter(item => item.id !== 'sa-3') })
  deliver('subagent.complete', { ...child(3), status: 'cancelled' })

  const byId = Object.fromEntries(($subagentsBySession.get()[sid] ?? []).map(item => [item.id, item.status]))
  expect(byId).toEqual({ 'sa-0': 'running', 'sa-1': 'running', 'sa-2': 'interrupted', 'sa-3': 'interrupted' })

  // Once the call has nothing on the roster, a leftover waiting row is stale.
  deliver('subagent.spawn_requested', { ...child(4), status: 'queued' })
  reconcileSubagentSnapshot(sid, [])
  expect(($subagentsBySession.get()[sid] ?? []).some(item => item.id === 'sa-4')).toBe(false)
})
