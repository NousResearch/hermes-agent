import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { TurnActivityProvider } from '@/app/chat/turn-activity'
import { ResponseLoadingIndicator } from '@/components/assistant-ui/thread/status'
import * as gateway from '@/store/gateway'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

import { ComposerStatusStack } from './index'

vi.stubGlobal(
  'ResizeObserver',
  class {
    disconnect() {}
    observe() {}
    unobserve() {}
  }
)
Element.prototype.animate = vi.fn(() => ({ cancel() {} }) as Animation)
afterEach(() => {
  cleanup()
  $subagentsBySession.set({})
  _resetSessionOwnerHintsForTests()
  vi.restoreAllMocks()
})

it('hydrates the empty owner composer and exposes an extended owner-routed transcript without leaking on session change', async () => {
  const text = '  Full transcript\tline with preserved whitespace  \n\n'.repeat(100)

  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) => {
    if (method === 'subagent.list') {
      return {
        subagents: [
          { subagent_id: 'worker', goal: 'Recovered work', started_at: 1000, status: 'running', last_tool: 'read_file' }
        ],
        delegations: []
      } as never
    }

    if (method === 'subagent.tail') {
      return { subagent_id: 'worker', available: true, text, truncated: true } as never
    }

    return {} as never
  })

  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })

  const view = render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )

  fireEvent.click(await screen.findByRole('button', { name: /1 Subagent/ }))
  await screen.findByText('Recovered work')
  // Legacy snapshots only have last_tool: a completed call is not current work.
  expect(screen.queryByText('Read File')).toBeNull()
  expect(screen.getByText('Running')).toBeTruthy()
  expect(request).toHaveBeenCalledWith('remote-owner', 'research', 'subagent.list', { session_id: 'parent' })
  expect($subagentsBySession.get().parent[0].startedAt).toBe(1000000)
  fireEvent.click(screen.getByRole('button', { name: /Recovered work/ }))
  await waitFor(() => expect(document.querySelector('[data-slot="subagent-transcript"]')?.textContent).toContain(text))
  expect(request).toHaveBeenCalledWith('remote-owner', 'research', 'subagent.tail', {
    session_id: 'parent',
    subagent_id: 'worker'
  })
  view.rerender(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="other" />
    </MemoryRouter>
  )
  expect(document.querySelector('[data-slot="subagent-transcript"]')).toBeNull()
})

it('hydrates only the active parent and drops its activity as soon as the turn ends', async () => {
  const busy = atom(true)
  const view = {
    ...PRIMARY_SESSION_VIEW,
    $busy: busy,
    $runtimeId: atom<string | null>('parent'),
    $turnStartedAt: atom<number | null>(Date.now())
  }
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) => {
    const now = Date.now() / 1000
    return (method === 'subagent.list'
      ? { subagents: [], turn_activity: { started_at: now - 75, last_activity_at: now - 5, current_tool: 'terminal' } }
      : {}) as never
  })

  render(
    <MemoryRouter initialEntries={['/settings']}>
      <SessionViewProvider value={view}>
        <TurnActivityProvider>
          <ResponseLoadingIndicator />
          <ComposerStatusStack queue={null} sessionId="parent" />
        </TurnActivityProvider>
      </SessionViewProvider>
    </MemoryRouter>
  )

  await screen.findByText('Terminal')
  expect(screen.getByText(/updated .* ago/)).toBeTruthy()
  act(() => busy.set(false))
  expect(screen.queryByText('Terminal')).toBeNull()
  expect(screen.queryByText(/updated .* ago/)).toBeNull()
})

it.each(['before', 'during'])('orders the resumed roster after reconnect replay %s the read', async timing => {
  const first = { subagent_id: 'worker', delegation_id: 'original' }
  const resumed = { subagent_id: 'worker', delegation_id: 'resumed', started_at: 30, current_tool: 'terminal' }
  const roster = { subagents: [resumed] }
  let finish!: (ok: boolean) => void
  const replay = new Promise<boolean>(resolve => {
    finish = resolve
  })
  const barrier = vi.spyOn(gateway, 'pendingSessionReplay').mockReturnValue(undefined)
  const request = vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async () => {
    if (timing === 'during' && request.mock.calls.length === 1) {
      barrier.mockReturnValue(replay)
    }
    return roster as never
  })
  if (timing === 'before') {
    barrier.mockReturnValue(replay)
  }
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  render(
    <MemoryRouter>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )
  await act(async () => {})
  expect($subagentsBySession.get().parent).toBeUndefined()
  expect(request).toHaveBeenCalledTimes(timing === 'before' ? 0 : 1)
  await act(async () => {
    upsertSubagent('parent', first, true, 'subagent.start', 10)
    upsertSubagent('parent', { ...first, status: 'completed' }, false, 'subagent.complete', 20)
    barrier.mockReturnValue(undefined)
    finish(true)
  })
  await waitFor(() => {
    expect($subagentsBySession.get().parent[0]).toMatchObject({
      delegationId: 'resumed', currentTool: 'terminal', status: 'running'
    })
  })
  expect(request).toHaveBeenCalledTimes(timing === 'before' ? 1 : 2)
})

it('does not resurrect a child completed while the roster snapshot was in flight', async () => {
  let resolve!: (value: unknown) => void
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) => {
    if (method === 'subagent.list') {
      return (await new Promise<unknown>(r => {
        resolve = r
      })) as never
    }

    return {} as never
  })
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  upsertSubagent('parent', { subagent_id: 'worker', goal: 'Finishing work' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )
  await waitFor(() => expect(resolve).toBeTypeOf('function'))
  act(() => upsertSubagent('parent', { subagent_id: 'worker', status: 'completed' }, false, 'subagent.complete'))
  await act(async () =>
    resolve({ subagents: [{ subagent_id: 'worker', goal: 'Finishing work', status: 'running' }], delegations: [] })
  )
  expect(screen.queryByText('Finishing work')).toBeNull()
  expect($subagentsBySession.get().parent[0].status).toBe('completed')
})
