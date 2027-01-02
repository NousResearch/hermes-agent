import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $portalProjectSessions } from '@/store/portal-projects'
import { $sessions } from '@/store/session'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { useSidebarTurnActivity } from './use-sidebar-turn-activity'

/** Every rank a pass computes reads a row's own clock through this, so its call count is the pass's scan. */
const ranked = vi.hoisted(() => ({ calls: 0 }))

vi.mock('./portal/agent-chat-order', async original => {
  const mod = await original<Record<string, unknown>>()
  const chatActivity = mod.chatActivity as (row: SessionInfo) => number

  return {
    ...mod,
    chatActivity: (row: SessionInfo) => {
      ranked.calls += 1

      return chatActivity(row)
    }
  }
})

let published: ReadonlyMap<SessionInfo, number> = new Map()

function Probe() {
  published = useSidebarTurnActivity(null)

  return null
}

/** A legacy/project row: no reply clock, only the activity stamp a heartbeat left behind. */
const legacyRow = (overrides: Partial<SessionInfo> = {}) =>
  makeSessionInfo({ id: 'legacy', last_active: 400, started_at: 100, ...overrides })

beforeEach(() => {
  published = new Map()
  ranked.calls = 0
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  act(() => $portalProjectSessions.set({}))
  act(() => $sessions.set([]))
})

it('does not rank a row again when a dot or status tick arrives with nothing running', () => {
  act(() => $sessions.set([legacyRow({ is_running: true }), makeSessionInfo({ id: 'other', last_active: 60, started_at: 50 })]))
  render(<Probe />)
  const ranking = ranked.calls
  expect(ranking).toBeGreaterThan(0)

  // The turn settles: exactly one pass clears the rank it was holding, so the list follows the reply clock again.
  act(() => $sessions.set([legacyRow({ is_running: false }), makeSessionInfo({ id: 'other', last_active: 60, started_at: 50 })]))
  const settled = ranked.calls
  expect(settled).toBeGreaterThan(ranking)
  expect(published.size).toBe(0)

  // A status tick: a runtime this window holds no row for publishes an idle state, so no row list changes.
  act(() => publishSessionState('runtime', { ...createClientSessionState('ghost'), busy: false }))

  expect(ranked.calls).toBe(settled)
})

it('keeps the rank a chat was showing when a remote turn starts on it', () => {
  const neighbour = makeSessionInfo({ id: 'first', last_active: 950, started_at: 900 })
  act(() => $sessions.set([neighbour, legacyRow()]))
  render(<Probe />)
  const legacy = $sessions.get()[1]
  expect(published.get(legacy)).toBeUndefined()

  // The same row starts a turn elsewhere (a runtime with no local signal): both its turn clock and its
  // heartbeat stamp are now past the rank the user was looking at.
  act(() => $sessions.set([neighbour, legacyRow({ is_running: true, last_active: 420, turn_started_at: 410 })]))

  expect(published.get($sessions.get()[1])).toBe(400)
})

it('takes no idle rank for a chat whose other copy is running', () => {
  const home = { ...makeSessionInfo({ id: 'dup', last_active: 400, started_at: 100 }), _lineage_root_id: 'dup' }
  const neighbour = makeSessionInfo({ id: 'other', last_active: 60, started_at: 50 })
  // The same chat shows twice in one pass: one copy idle in the main list, one running in a project panel.
  // No pass has ranked anything yet, so the idle rank can only come from this listing.
  const runningCopy = { ...home, is_running: true, last_active: 900, turn_started_at: 400 }
  act(() => {
    $portalProjectSessions.set({
      p: {
        failed: false,
        loading: false,
        sessionCount: 1,
        sessionIds: [runningCopy.id],
        sessions: [runningCopy],
        shelfSessions: [runningCopy]
      }
    })
    $sessions.set([{ ...home, last_active: 420 }, neighbour])
  })
  render(<Probe />)

  // The chat as a whole is running, so neither copy records the idle activity it shows: both ranks fall back to
  // the chat's start instead of holding 420, which is the stamp this pass would otherwise have remembered.
  expect([...published.values()]).toEqual([100, 100])
})
