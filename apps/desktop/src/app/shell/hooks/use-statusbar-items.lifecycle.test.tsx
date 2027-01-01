import { act, cleanup, render, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { applyStoredUsage } from '@/app/session/hooks/use-session-actions/session-usage'
import { STATUSBAR_WAITING } from '@/app/shell/statusbar-controls'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeSessionId, $busy, $currentUsage, $selectedStoredSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import type { ContextBreakdown, UsageStats } from '@/types/hermes'

import { useStatusbarItems } from './use-statusbar-items'

function usage(tokens: number): UsageStats {
  return {
    calls: 1,
    context_estimated: false,
    context_source: 'measured',
    context_max: 100_000,
    context_percent: tokens / 1_000,
    context_used: tokens,
    input: 100,
    output: 10,
    total: 110
  }
}

function breakdown(tokens: number): ContextBreakdown {
  return {
    ...usage(tokens),
    categories: [],
    context_max: 100_000,
    context_percent: tokens / 1_000,
    context_used: tokens,
    estimated_total: tokens,
    model: 'test-model'
  }
}

function liveUsageTicks() {
  const stream = renderMessageStream('runtime-a', { states: new Map(Object.entries($sessionStates.get())) })

  return (tokens: number, sessionId = 'runtime-a') => {
    stream.handleEvent({ type: 'session.usage', session_id: sessionId, payload: { usage: usage(tokens) } })
    $sessionStates.set(Object.fromEntries(stream.states))
  }
}

function mountStatusbar() {
  const pending: Array<{ resolve: (value: ContextBreakdown) => void; reject: (error: Error) => void }> = []

  function requestGateway<T = unknown>(method: string): Promise<T> {
    if (method !== 'session.context_breakdown') {
      return Promise.resolve({} as T)
    }

    return new Promise<ContextBreakdown>((resolve, reject) => pending.push({ resolve, reject })) as Promise<T>
  }

  const options = {
    agentsOpen: false,
    changeSessionCwd: async () => {},
    chatOpen: true,
    commandCenterOpen: false,
    extraLeftItems: [],
    extraRightItems: [],
    freshDraftReady: false,
    gatewayState: 'open',
    inferenceStatus: null,
    openAgents: vi.fn(),
    openCommandCenterSection: vi.fn(),
    requestGateway,
    statusSnapshot: null,
    toggleCommandCenter: vi.fn()
  }

  const hook = renderHook(() => useStatusbarItems(options))
  const meter = () => hook.result.current.statusbarItems.find(item => item.id === 'context-usage')!

  return { ...hook, meter, pending, requestGateway }
}

describe('statusbar context usage lifecycle', () => {
  const hidden = $statusbarHiddenIds.get()

  beforeEach(() => {
    $statusbarHiddenIds.set([])
    $activeSessionId.set('runtime-a')
    $selectedStoredSessionId.set('stored-a')
    $busy.set(false)
    $sessionStates.set({ 'runtime-a': { ...createClientSessionState('stored-a'), usage: usage(10_000) } })
    $currentUsage.set(usage(10_000))
  })

  afterEach(() => {
    cleanup()
    $statusbarHiddenIds.set(hidden)
    $sessionStates.set({})
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $busy.set(false)
    $currentUsage.set({ calls: 0, input: 0, output: 0, total: 0 })
  })

  it('waits for context on switch instead of showing the prior chat or lifetime usage', async () => {
    const { meter, pending } = mountStatusbar()
    await act(async () => pending[0].resolve(breakdown(20_000)))
    expect(meter().label).toBe('20k/100k')

    // Selection can lead the runtime handoff, and stored totals merge into the old global reading.
    act(() => $selectedStoredSessionId.set('stored-b'))
    expect.soft(meter().label).toBe(STATUSBAR_WAITING)
    act(() => {
      $activeSessionId.set(null)
      applyStoredUsage({ input_tokens: 1_900_000, output_tokens: 100_000 })
    })
    expect.soft(meter().label).toBe(STATUSBAR_WAITING)

    const totals = { calls: 0, input: 1_900_000, output: 100_000, total: 2_000_000 }
    act(() => {
      $sessionStates.set({ 'runtime-b': { ...createClientSessionState('stored-b'), usage: totals } })
      $activeSessionId.set('runtime-b')
      $currentUsage.set(totals)
    })
    expect.soft(meter().label).toBe(STATUSBAR_WAITING)
    expect(meter().detail).toBeUndefined()
    const content = meter().menuContent
    const panel = render(typeof content === 'function' ? content(vi.fn()) : content)
    expect.soft(panel.container.textContent).not.toContain('0 / 0')
    expect.soft(panel.container.textContent).not.toContain('0% Full')

    await act(async () => pending[1].resolve({ ...breakdown(47_000), context_estimated: true }))
    expect(meter().label).toBe('~47k/100k')
    expect($currentUsage.get().total).toBe(2_000_000)
  })

  it('keeps live usage at turn end until a fresh idle breakdown arrives', async () => {
    const { meter, pending } = mountStatusbar()
    const tick = liveUsageTicks()

    await act(async () => pending[0].resolve(breakdown(20_000)))
    expect(meter().label).toBe('20k/100k')

    act(() => {
      $busy.set(true)
      tick(30_000)
    })
    expect(meter().label).toBe('30k/100k')

    act(() => tick(40_000))
    expect(meter().label).toBe('40k/100k')
    expect(pending).toHaveLength(1)
    const content = meter().menuContent
    const panel = render(typeof content === 'function' ? content(vi.fn()) : content)
    expect(panel.container.textContent).toContain('40k')
    expect(panel.container.textContent).toContain('40%')

    act(() => tick(90_000, 'background-runtime'))
    expect(meter().label).toBe('40k/100k')

    act(() => $busy.set(false))
    expect(meter().label).toBe('40k/100k')
    expect(pending).toHaveLength(2)

    await act(async () => pending[1].resolve(breakdown(45_000)))
    expect(meter().label).toBe('45k/100k')
  })

  it('does not restore the pre-turn snapshot when the idle refresh fails', async () => {
    const { meter, pending } = mountStatusbar()
    const tick = liveUsageTicks()
    await act(async () => pending[0].resolve(breakdown(20_000)))
    act(() => {
      $busy.set(true)
      tick(40_000)
    })
    act(() => $busy.set(false))
    await act(async () => pending[1].reject(new Error('disconnected')))
    expect(meter().label).toBe('40k/100k')
  })
})
