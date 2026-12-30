import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { queryClient } from '@/lib/query-client'

import { KanbanToolsetControl } from './kanban-toolset-control'

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      common: { retry: 'Retry' },
      skills: {
        failedToUpdate: (name: string) => name,
        plugins: {
          halfAgentIn: (profile: string) => 'Agent in ' + profile,
          toolsetOn: () => 'Enabled',
          toolsetOff: () => 'Disabled'
        }
      }
    }
  })
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/lib/slash-completion-cache', () => ({ invalidateSlashCompletions: vi.fn() }))
// The catalog data module imports presentation helpers unrelated to this control.
vi.mock('../toolsets/toolsets-data', async () => {
  const { profileScopeKey } = await import('@/api/client')

  return {
    toolsetsQueryKey: (scope: Parameters<typeof profileScopeKey>[0]) => ['toolsets-list', profileScopeKey(scope)]
  }
})

const owner = { connectionId: 'target', profile: 'worker' }
const label = 'Agent in worker: Kanban'

beforeEach(() => {
  $apiRequestScope.set({ connectionId: 'foreground', profile: 'other' })
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  $apiRequestScope.set({ connectionId: null, profile: null })
  vi.unstubAllGlobals()
})

it('writes only an explicit user toggle to the pinned agent and reads back truth after a timeout', async () => {
  let enabled = false
  const api = vi.fn(async (request: { method?: string; connectionId?: string; profile?: string }) => {
    expect(request.connectionId).toBe('target')
    expect(request.profile).toBe('worker')
    if (request.method === 'PUT') {
      enabled = true
      throw new Error('timeout after commit')
    }
    return [{ name: 'kanban', enabled }]
  })
  vi.stubGlobal('hermesDesktop', { api })
  render(<KanbanToolsetControl profile={owner} scopeLabel="worker" />)
  const control = await screen.findByRole('switch', { name: label })
  await waitFor(() => expect(control.hasAttribute('disabled')).toBe(false))
  expect(api.mock.calls.every(([request]) => request.method !== 'PUT')).toBe(true)
  act(() => $apiRequestScope.set({ connectionId: 'unrelated', profile: 'alternate' }))
  fireEvent.click(control)
  await waitFor(() => expect(control.getAttribute('aria-checked')).toBe('true'))
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({
      method: 'PUT',
      connectionId: 'target',
      profile: 'worker',
      body: { enabled: true }
    })
  )
})

it('does not offer an enable action when the backend does not report the toolset', async () => {
  const api = vi.fn(async () => [])
  vi.stubGlobal('hermesDesktop', { api })
  render(<KanbanToolsetControl profile={owner} scopeLabel="worker" />)
  const control = await screen.findByRole('switch', { name: label })
  await waitFor(() => expect(api).toHaveBeenCalled())
  expect(control.hasAttribute('disabled')).toBe(true)
  fireEvent.click(control)
  expect(api).toHaveBeenCalledTimes(1)
})
