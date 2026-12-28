import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import * as gateway from '@/store/gateway'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $delegationOutcomesBySession, $subagentsBySession, upsertSubagent } from '@/store/subagents'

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
  $delegationOutcomesBySession.set({})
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
  expect(screen.getByText('Read File')).toBeTruthy()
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

it('records only terminal subagent.list outcomes, under the session that was asked', async () => {
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) =>
    method === 'subagent.list'
      ? ({
          subagents: [],
          delegations: [],
          outcomes: [
            { delegation_id: 'deleg_bg', task_index: 0, status: 'completed' },
            { delegation_id: 'deleg_bg-2', task_index: 1, status: 'timeout' },
            { delegation_id: 'deleg_bg', task_index: 2, status: 'running' },
            { delegation_id: '', task_index: 3, status: 'completed' },
            { delegation_id: 'deleg_bg', status: 'completed' }
          ]
        } as never)
      : ({} as never)
  )
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )

  await waitFor(() =>
    expect($delegationOutcomesBySession.get()).toEqual({
      parent: [
        { delegationId: 'deleg_bg', status: 'completed', taskIndex: 0 },
        { delegationId: 'deleg_bg-2', status: 'failed', taskIndex: 1 }
      ]
    })
  )
})

it('fills missing workers even when a progress event arrives during the read', async () => {
  let resolve!: (value: unknown) => void
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) => {
    if (method === 'subagent.list') {
      return (await new Promise<unknown>(r => {
        resolve = r
      })) as never
    }
    return {} as never
  })
  const rows = Array.from({ length: 10 }, (_, i) => ({
    subagent_id: `worker-${i}`,
    goal: `Worker ${i}`,
    status: 'running',
    tool_count: 1
  }))
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  for (const row of rows.slice(0, 3)) {
    upsertSubagent('parent', row)
  }
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )
  await waitFor(() => expect(resolve).toBeTypeOf('function'))
  act(() => upsertSubagent('parent', { ...rows[0], tool_count: 8 }, false, 'subagent.progress'))
  await act(async () => resolve({ subagents: rows, delegations: [] }))
  expect($subagentsBySession.get().parent).toHaveLength(10)
  expect($subagentsBySession.get().parent[0].toolCount).toBe(8)
  expect(await screen.findByRole('button', { name: /10 Subagents/ })).toBeTruthy()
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

it('drops an in-flight timed snapshot of an earlier delegation that straddles a live continued start', async () => {
  let resolve!: (value: unknown) => void
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(async (_c, _p, method) =>
    method === 'subagent.list'
      ? ((await new Promise<unknown>(r => {
          resolve = r
        })) as never)
      : ({} as never)
  )
  setSessionOwnerHint('parent', { connectionId: 'remote-owner', profile: 'research' })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="parent" />
    </MemoryRouter>
  )
  await waitFor(() => expect(resolve).toBeTypeOf('function'))
  act(() =>
    upsertSubagent('parent', { subagent_id: 'sa-1', delegation_id: 'd2', status: 'running' }, true, 'subagent.start')
  )
  await act(async () =>
    resolve({
      subagents: [{ subagent_id: 'sa-1', delegation_id: 'd1', status: 'running', started_at: 100 }],
      delegations: []
    })
  )
  expect($subagentsBySession.get().parent).toMatchObject([{ id: 'sa-1', delegationId: 'd2', status: 'running' }])
})
